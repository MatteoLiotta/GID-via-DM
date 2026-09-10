#!/usr/bin/env python3
"""Train the paper-aligned grayscale Gaussian diffusion denoiser."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path
from time import time
from typing import Optional

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ImagePatchDatasetGray, split_image_paths
from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule
from src.utils import (
    per_image_mse,
    psnr,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
    structural_similarity,
)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="../../scripts/data/Dataset")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32, help="Paper setting: 32")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=None,
        help="AWGN standard deviation in paper pixel units [0,255]; fresh default: 25",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Defaults to N=20 for sigma=25 and N=40 for sigma=50",
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def resolve_configuration(
    args: argparse.Namespace,
    checkpoint: Optional[dict],
) -> tuple[UNetConfig, LinearGaussianSchedule]:
    if checkpoint is None:
        noise_sigma = 25.0 if args.noise_sigma is None else args.noise_sigma
        return UNetConfig(), LinearGaussianSchedule.from_pixel_sigma(noise_sigma, args.steps)

    saved_config = checkpoint["config"]
    try:
        model_config = UNetConfig(**saved_config["model"])
        schedule = LinearGaussianSchedule.from_config(saved_config["schedule"])
    except (KeyError, TypeError) as error:
        raise ValueError("Resume checkpoint is missing model or schedule configuration") from error
    if args.steps is not None and args.steps != schedule.steps:
        raise ValueError("--steps cannot change when resuming a checkpoint")
    if args.noise_sigma is not None and not math.isclose(
        args.noise_sigma, schedule.pixel_sigma_max, rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ValueError("--noise-sigma cannot change when resuming a checkpoint")
    return model_config, schedule


@torch.no_grad()
def validate(
    diffusion: GaussianDiffusion,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    amp_enabled: bool,
) -> tuple[float, float, float]:
    was_training = diffusion.model.training
    diffusion.model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_items = 0

    try:
        for batch_index, clean in enumerate(loader):
            clean = clean.to(device, non_blocking=True)
            batch = clean.shape[0]
            offset = batch_index * loader.batch_size
            timesteps = (
                torch.arange(offset, offset + batch, device=device) % diffusion.schedule.steps
            ) + 1
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _, prediction, _, _ = diffusion.training_loss(clean, timesteps, generator)
            prediction = prediction.float()
            clean = clean.float()
            total_mse += per_image_mse(prediction, clean).sum().item()
            total_psnr += psnr(prediction, clean).sum().item()
            total_ssim += structural_similarity(
                prediction.clamp(-1.0, 1.0), clean
            ).sum().item()
            total_items += batch
    finally:
        diffusion.model.train(was_training)

    denominator = max(total_items, 1)
    return total_mse / denominator, total_psnr / denominator, total_ssim / denominator


def next_training_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def main() -> None:
    args = build_parser().parse_args()
    if args.iterations < 1 or args.gradient_accumulation < 1:
        raise ValueError("iterations and gradient accumulation must be positive")
    if args.validation_interval < 1 or args.checkpoint_interval < 1 or args.log_interval < 1:
        raise ValueError("validation, checkpoint and log intervals must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if args.amp and not amp_enabled:
        print("warning: --amp requested without CUDA; continuing in float32", flush=True)

    resume_checkpoint = read_checkpoint(args.resume, "cpu") if args.resume else None
    model_config, schedule = resolve_configuration(args, resume_checkpoint)
    model = TimeConditionedUNet(model_config).to(device)
    if args.patch_size % model.spatial_multiple:
        raise ValueError(
            f"--patch-size must be divisible by {model.spatial_multiple}; "
            "the paper setting 128 is valid"
        )
    diffusion = GaussianDiffusion(model, schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    start_step = 0
    if resume_checkpoint is not None:
        start_step = restore_checkpoint(resume_checkpoint, model, optimizer, scaler)
    if start_step >= args.iterations:
        raise ValueError("--iterations must exceed the resumed checkpoint step")

    data_root = Path(args.data)
    train_paths, validation_paths = split_image_paths(
        data_root, validation_fraction=0.15, seed=args.seed
    )
    train_dataset = ImagePatchDatasetGray(
        data_root,
        args.patch_size,
        args.patches_per_image,
        augment=True,
        image_paths=train_paths,
    )
    validation_dataset = ImagePatchDatasetGray(
        data_root,
        args.patch_size,
        1,
        augment=False,
        image_paths=validation_paths,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=False,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        drop_last=False,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    if len(train_loader) == 0:
        raise ValueError("training dataset produced no batches")

    output_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.csv"
    checkpoint_config = {
        "format_version": 2,
        "paper": "arXiv:2302.02398",
        "model": asdict(model_config),
        "schedule": schedule.to_config(),
        "training": {
            "patch_size": args.patch_size,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "gradient_accumulation": args.gradient_accumulation,
        },
    }
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device={device} parameters={parameter_count:,} "
        f"pixel_sigma={schedule.pixel_sigma_max:g} normalized_sigma={schedule.sigma_max:.9f} "
        f"steps={schedule.steps} start_step={start_step}",
        flush=True,
    )

    append_log = start_step > 0 and log_path.exists()
    log_mode = "a" if append_log else "w"
    fieldnames = ["step", "train_loss", "train_psnr", "val_loss", "val_psnr", "val_ssim"]
    iterator = iter(train_loader)
    best_validation_loss = float("inf")
    validations_without_improvement = 0
    stop_early = False
    started = time()

    with log_path.open(log_mode, newline="", buffering=1) as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        if not append_log:
            writer.writeheader()

        model.train()
        for step in range(start_step + 1, args.iterations + 1):
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            for _ in range(args.gradient_accumulation):
                clean, iterator = next_training_batch(iterator, train_loader)
                clean = clean.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    loss, _, _, _ = diffusion.training_loss(clean)
                    scaled_loss = loss / args.gradient_accumulation
                scaler.scale(scaled_loss).backward()
                accumulated_loss += loss.detach().float().item() / args.gradient_accumulation

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            row: dict[str, object] = {
                "step": step,
                "train_loss": accumulated_loss,
                "train_psnr": 10.0 * math.log10(4.0 / max(accumulated_loss, 1e-20)),
                "val_loss": "",
                "val_psnr": "",
                "val_ssim": "",
            }

            if step % args.validation_interval == 0:
                validation_loss, validation_psnr, validation_ssim = validate(
                    diffusion,
                    validation_loader,
                    device,
                    args.seed + 10_000,
                    amp_enabled,
                )
                row.update(
                    val_loss=validation_loss,
                    val_psnr=validation_psnr,
                    val_ssim=validation_ssim,
                )
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    validations_without_improvement = 0
                    save_checkpoint(
                        output_dir / "val_best.pt",
                        model,
                        optimizer,
                        step,
                        checkpoint_config,
                        scaler,
                    )
                else:
                    validations_without_improvement += 1
                print(
                    f"step={step}/{args.iterations} val_loss={validation_loss:.6f} "
                    f"val_psnr={validation_psnr:.3f} val_ssim={validation_ssim:.4f} "
                    f"best={best_validation_loss:.6f}",
                    flush=True,
                )
                if validations_without_improvement >= args.early_stopping_patience:
                    stop_early = True

            writer.writerow(row)
            log_file.flush()
            if step == 1 or step % args.log_interval == 0:
                print(
                    f"step={step}/{args.iterations} train_loss={accumulated_loss:.6f} "
                    f"train_psnr={row['train_psnr']:.3f} elapsed={time() - started:.1f}s",
                    flush=True,
                )
            if step % args.checkpoint_interval == 0:
                save_checkpoint(
                    output_dir / "latest.pt",
                    model,
                    optimizer,
                    step,
                    checkpoint_config,
                    scaler,
                )
            if stop_early:
                print(f"early_stopping step={step}", flush=True)
                break

    final_step = step
    save_checkpoint(
        output_dir / "model_final.pt",
        model,
        optimizer,
        final_step,
        checkpoint_config,
        scaler,
    )
    print(f"saved={output_dir / 'model_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
