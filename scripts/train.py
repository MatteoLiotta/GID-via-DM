#!/usr/bin/env python3
"""Train the grayscale Gaussian denoiser"""

# Sistemare csv
# Salvare qualche imamgine di validation ogni tot
# Controllare il load di un checkpoint per il nuovo parametro scaler

from __future__ import annotations

import argparse
import random
import sys
import csv
from time import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# This command move the execution path from ./src/scripts/train.py to ./src so that the sibling src package can be resolved.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ImagePatchDatasetGray, split_image_paths, ImagePatchDatasetRGB
from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule
from src.utils import save_checkpoint, psnr, structural_similarity, per_image_mse

def resolve_device(name: str) -> torch.device:

    """
    Resolve the device name to a torch.device object. 
    If the name is "auto", it will return "cuda" if available, otherwise "cpu".
    """
    
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    """ 
    Validate the model on a given dataset, used to compute the validation loss and metrics, so to
    eventually monitor and save the current best model (without touching the test set).
    """

    try:
        # Given a dataloader, compute the average loss and metrics on the whole dataset.
        for batch_index, clean in enumerate(loader):
            
            clean = clean.to(device, non_blocking=True)
            batch = clean.shape[0]
            offset = batch_index * loader.batch_size

            timesteps = (
                torch.arange(offset, offset + batch, device=device) % diffusion.schedule.steps
            ) + 1

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                _, prediction, _, _ = diffusion.training_loss(clean, timesteps, generator)

            # Convert predictions and clean images to float for metric calculations
            prediction = prediction.float()
            clean = clean.float()

            # Compute metrics for the current batch and accumulate them
            total_mse += per_image_mse(prediction, clean).sum().item()
            total_psnr += psnr(prediction, clean).sum().item()
            total_ssim += structural_similarity(
                prediction.clamp(-1.0, 1.0), clean
            ).sum().item()

            total_items += batch
    finally:
        # Restore the model's training state after validation
        diffusion.model.train(was_training)

    denominator = max(total_items, 1) # Denominator of the average.
    return total_mse / denominator, total_psnr / denominator, total_ssim / denominator

def build_parser() -> argparse.ArgumentParser:

    """
    Build the argument parser for the training script (for command line arguments)
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Dataset")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sigma-max", type=float, default=0.392)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--val-rate", type=int, default=2000)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--start-step",type=int, default=1)
    parser.add_argument("--RGB", action="store_true")
    return parser


def main() -> None:
    # Takes all inputs from command line
    args = build_parser().parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_root = Path(args.data)

    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if args.amp and not amp_enabled:
        print("warning: --amp requested without CUDA; continuing in float32", flush=True)

    # Create the dataset and dataloader for train and validation
    train_paths, val_paths = split_image_paths(data_root, validation_fraction=0.15, seed=args.seed)

    if args.RGB:
        train_dataset = ImagePatchDatasetRGB(data_root, 
                                             args.patch_size, 
                                             args.patches_per_image, 
                                             augment=True, 
                                             image_paths=train_paths)
        val_dataset = ImagePatchDatasetRGB(data_root, 
                                           args.patch_size, 
                                           1, 
                                           augment=False, 
                                           image_paths=val_paths)
    else:
        train_dataset = ImagePatchDatasetGray(data_root, 
                                            args.patch_size, 
                                            args.patches_per_image, 
                                            augment=True, 
                                            image_paths=train_paths)
        val_dataset = ImagePatchDatasetGray(data_root, 
                                            args.patch_size, 
                                            1, 
                                            augment=False, 
                                            image_paths=val_paths)

    train_loader = DataLoader(train_dataset, 
                              batch_size=args.batch_size, 
                              shuffle=True, 
                              num_workers=args.workers, 
                              drop_last=False, 
                              pin_memory=device.type == "cuda",
                              persistent_workers=args.workers > 0,)
    val_loader = DataLoader(val_dataset, 
                            batch_size=args.batch_size, 
                            shuffle=False, 
                            num_workers=args.workers, 
                            drop_last=False, 
                            pin_memory=device.type == "cuda",
                            persistent_workers=args.workers > 0,)

    # Create the model, diffusion process, and optimizer
    model_config = UNetConfig(image_channels=3 if args.RGB else 1)

    model = TimeConditionedUNet(model_config).to(device)
    schedule = LinearGaussianSchedule(args.steps, args.sigma_max)
    diffusion = GaussianDiffusion(model, schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(enabled=amp_enabled)

    # Resume training
    start_step = args.start_step if args.start_step is not None else 1

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
    
        if "scaler" in checkpoint: # Load the scaler state if it exists in the checkpoint
            scaler.load_state_dict(checkpoint["scaler"])
    
        # Automatically continue from checkpoint unless manually specified
        if args.start_step is None:
            start_step = checkpoint["step"] + 1

            print(
                f"Loaded checkpoint: {args.resume} | starting from step {start_step}",
                flush=True,
            )

    # Set up the output directory and start training
    output_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    iterator = iter(train_loader)
    

    fieldnames = ["step", "train_loss", "train_psnr", "train_ssmi", "val_loss", "val_psnr", "val_ssim"]

    stop_early = False
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    start = time()

    with open("loss.csv", "w", newline="",  buffering=1) as f:
        # Create a CSV writer to log training and validation metrics
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()   

        model.train()

        ## Iterate over the training steps, performing training and validation as specified
        for step in range(start_step, args.iterations + 1):

            try:
                clean = next(iterator) # Get the next batch of clean images from the training data iterator
            except StopIteration:
                iterator = iter(train_loader)
                clean = next(iterator)

            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                                device_type=device.type,
                                dtype=torch.float16,
                                enabled=amp_enabled,
                            ):
                                loss, prediction, _, _ = diffusion.training_loss(clean)

            # Backpropagate the gradients and update the model parameters
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                ## psnr & ssim: Compute the Peak Signal-to-Noise Ratio and Structural Similarity Index
                psnr_value = psnr(prediction.float(), clean.float()).mean().item()
                ssmi_value = structural_similarity(
                    prediction.float().clamp(-1.0, 1.0),
                    clean.float(),
                ).mean().item()

            row: dict[str, object] = {
                "step": step,
                "train_loss": loss.item(),
                "train_psnr": psnr_value,
                "train_ssmi": ssmi_value,
                "val_loss": "",
                "val_psnr": "",
                "val_ssim": "",
            }

            if step == 1 or step % 100 == 0:
                print(f"step={step}/{args.iterations} | Train loss={loss.item():.6f} | PSNR={psnr_value:.6f} | SSMI={ssmi_value:.6f} | Time: {time()-start:.2f}", flush=True)

            if step % args.val_rate == 0:
                validation_loss, validation_psnr, validation_ssim = validate(diffusion, val_loader, device, args.seed + 1, amp_enabled)

                row.update(
                    val_loss=validation_loss,
                    val_psnr=validation_psnr,
                    val_ssim=validation_ssim,
                )

                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    epochs_without_improvement = 0
                    save_checkpoint(output_dir / "val_best.pt", model, optimizer, step, {"model": model_config.__dict__, "steps": args.steps, "sigma_max": args.sigma_max}, scaler)
                else:
                    epochs_without_improvement += 1

                print(
                    f"step={step}/{args.iterations} | "
                    f"Validation loss={validation_loss:.6f} | "
                    f"Validation PSNR={validation_psnr:.6f} | "
                    f"Validation SSIM={validation_ssim:.6f} | "
                    f"Best loss={best_validation_loss:.6f} | "
                    f"Without improvement={epochs_without_improvement}",
                    flush=True,
                )

                if epochs_without_improvement >= args.early_stopping_patience:
                    stop_early = True

            writer.writerow(row)
            f.flush()

            if stop_early:
                print(f"early_stopping step={step}", flush=True)
                break
    
    save_checkpoint(output_dir / "model_final.pt", model, optimizer, args.iterations, {"model": model_config.__dict__, "steps": args.steps, "sigma_max": args.sigma_max}, scaler)
    print(f"saved={output_dir / 'model_final.pt'} device={device}")


if __name__ == "__main__":
    main()
