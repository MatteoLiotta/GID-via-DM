#!/usr/bin/env python3
"""Train the paper-aligned generative denoising diffusion model in batches."""

from __future__ import annotations

## Import libraries
import argparse
import json
import random
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import DataLoader

## Import local modules
from checkpoint import *
from dataset import *
from download_dataset import *
from diffusion import *
from model import *
from parameters import *

### We define a function to create a TrainConfig object from the parsed command 
#   line arguments. This function is useful for testing and for separating the configuration logic from the main training loop.
def config_from_args(args: argparse.Namespace) -> TrainConfig:
    noise = NoiseConfig(
        noise_type=args.noise,
        diffusion_steps=args.diffusion_steps,
        gaussian_sigma=args.gaussian_sigma,
        gamma_alpha=args.gamma_alpha,
        poisson_lambda=args.poisson_lambda,
    )
    model = ModelConfig(
        base_channels=args.base_channels,
        channel_multipliers=args.channel_multipliers,
        num_res_blocks=args.num_res_blocks,
        dropout=args.dropout,
        attention_levels=args.attention_levels,
        attention_heads=args.attention_heads,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    config = TrainConfig(
        data_roots=tuple(
            args.data_roots
            or (str(Path(__file__).resolve().parent.parent / "Dataset" / "DIV2K_train_HR"),)
        ),
        checkpoint_dir=args.checkpoint_dir,
        image_size=args.image_size,
        patches_per_image=args.patches_per_image,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_train_steps=args.max_train_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_every_steps=args.save_every_steps,
        log_every_steps=args.log_every_steps,
        mixed_precision=not args.no_mixed_precision,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
        noise=noise,
        model=model,
    )
    config.validate()
    return config


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_scaler(enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def main() -> None:
    
    config = TrainConfig()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = resolve_device(config.device)
    amp_enabled = config.mixed_precision and device.type == "cuda"
    missing_roots = [root for root in config.data_roots if not Path(root).expanduser().exists()]
    if missing_roots and not args.no_auto_download:
        ensure_dataset(Path(__file__).resolve().parent.parent, args.dataset_url)
        missing_roots = [
            root for root in config.data_roots if not Path(root).expanduser().exists()
        ]
    if missing_roots:
        raise FileNotFoundError(f"Training data paths do not exist: {missing_roots}")
    dataset = ImagePatchDataset(
        config.data_roots,
        patch_size=config.image_size,
        patches_per_image=config.patches_per_image,
        augment=True,
    )
    data_generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0,
        drop_last=True,
        generator=data_generator,
    )
    if not len(loader):
        raise RuntimeError("Dataset is smaller than one batch; lower --batch-size.")

    model = build_model(config.model, config.noise.noise_type).to(device)
    diffusion = DiffusionProcess(model, config.noise)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.weight_decay,
    )
    scaler = create_scaler(amp_enabled)
    global_step = 0
    if config.resume:
        saved = read_checkpoint(config.resume, device)
        if saved["model_config"] != config.to_dict()["model"]:
            raise ValueError("Resume checkpoint model configuration does not match CLI configuration.")
        if saved["noise_config"] != config.to_dict()["noise"]:
            raise ValueError("Resume checkpoint noise configuration does not match CLI configuration.")
        model.load_state_dict(saved["model_state"])
        if "optimizer_state" in saved:
            optimizer.load_state_dict(saved["optimizer_state"])
        if "scaler_state" in saved and scaler.is_enabled():
            scaler.load_state_dict(saved["scaler_state"])
        global_step = int(saved.get("global_step", 0))

    checkpoint_dir = Path(config.checkpoint_dir).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = checkpoint_dir / "training_history.jsonl"
    print(
        f"device={device} images={len(dataset.images)} patches/epoch={len(dataset)} "
        f"parameters={count_parameters(model):,} noise={config.noise.noise_type}"
    )

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    loss_total = 0.0
    log_started = time.perf_counter()
    model.train()
    while global_step < config.max_train_steps:
        for clean in loader:
            clean = clean.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                loss = diffusion.training_loss(clean)
                scaled_loss = loss / config.gradient_accumulation_steps
            scaler.scale(scaled_loss).backward()
            micro_step += 1
            loss_total += float(loss.detach())

            if micro_step % config.gradient_accumulation_steps:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % config.log_every_steps == 0:
                elapsed = time.perf_counter() - log_started
                mean_loss = loss_total / (config.log_every_steps * config.gradient_accumulation_steps)
                record = {
                    "step": global_step,
                    "loss": mean_loss,
                    "seconds": elapsed,
                    "samples_per_second": (
                        config.log_every_steps
                        * config.gradient_accumulation_steps
                        * config.batch_size
                        / max(elapsed, 1e-9)
                    ),
                }
                print(json.dumps(record), flush=True)
                with history_path.open("a", encoding="utf-8") as history:
                    history.write(json.dumps(record) + "\n")
                loss_total = 0.0
                log_started = time.perf_counter()

            if global_step % config.save_every_steps == 0:
                saved_path = save_checkpoint(
                    checkpoint_dir / "checkpoint_latest.pt",
                    model,
                    config.model,
                    config.noise,
                    config,
                    global_step,
                    optimizer,
                    scaler,
                )
                print(f"saved={saved_path}", flush=True)

            if global_step >= config.max_train_steps:
                break

    final_path = save_checkpoint(
        checkpoint_dir / "model_final.pt",
        model,
        config.model,
        config.noise,
        config,
        global_step,
    )
    print(f"training_complete step={global_step} model={final_path}")


if __name__ == "__main__":
    main()
