#!/usr/bin/env python3
"""Train the grayscale Gaussian denoiser."""

from __future__ import annotations

import argparse
import random
import sys
from time import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# This command move the execution path from ./src/scripts/train.py to ./src so that the sibling src package can be resolved.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ImagePatchDatasetGray, split_image_paths
from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule
from src.utils import save_checkpoint

def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def validate(diffusion: GaussianDiffusion, loader: DataLoader[torch.Tensor], device: torch.device) -> tuple[float, float, float]:
    """Calculate mean validation MSE with no gradients and one forward pass."""
    was_training = diffusion.model.training
    diffusion.model.eval()

    total_loss = 0.0
    total_ssim = 0.0
    total_items = 0

    try:
        with torch.no_grad():
            for clean in loader:
                clean = clean.to(device, non_blocking=True)

                loss, _, ssim_value = diffusion.training_loss(clean)

                batch_size = clean.shape[0]

                # Media pesata della MSE
                total_loss += loss.item() * batch_size

                # SSIM è già la media delle immagini del batch
                total_ssim += ssim_value * batch_size

                total_items += batch_size

    finally:
        diffusion.model.train(was_training)

    mean_loss = total_loss / max(total_items, 1)
    mean_ssim = total_ssim / max(total_items, 1)

    # PSNR calcolato dalla MSE media globale
    if mean_loss == 0:
        mean_psnr = float("inf")
    else:
        mean_psnr = 10.0 * torch.log10(
            torch.tensor(4.0 / mean_loss)
        ).item()

    return mean_loss, mean_psnr, mean_ssim

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Dataset")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sigma-max", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--val-rate", type=int, default=2000)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def main() -> None:
    # Takes all inputs from command line
    args = build_parser().parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_root = Path(args.data)

    device = resolve_device(args.device)

    # Create the dataset and dataloader for train and validation
    train_paths, val_paths = split_image_paths(data_root, validation_fraction=0.15, seed=args.seed)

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
                              drop_last=True, 
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, 
                            batch_size=args.batch_size, 
                            shuffle=False, 
                            num_workers=args.workers, 
                            drop_last=False, 
                            pin_memory=device.type == "cuda")

    # Create the model, diffusion process, and optimizer
    model_config = UNetConfig()
    model = TimeConditionedUNet(model_config).to(device)
    schedule = LinearGaussianSchedule(args.steps, args.sigma_max)
    diffusion = GaussianDiffusion(model, schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Set up the output directory and start training
    output_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    iterator = iter(train_loader)
    model.train()
    start = time()

    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    with open("loss.csv", "w") as f:
        f.write("step,loss,psnr,ssmi\n")
        for step in range(1, args.iterations + 1):

            try:
                clean = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                clean = next(iterator)

            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            loss, psnr_value, ssmi_value = diffusion.training_loss(clean)
            loss.backward()
            f.write(f"{step},{loss.item()},{psnr_value},{ssmi_value}\n")

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            if step == 1 or step % 100 == 0:
                f.flush()
                print(f"step={step}/{args.iterations} | Train loss={loss.item():.6f} | PSNR={psnr_value:.6f} | SSMI={ssmi_value:.6f} | Time: {time()-start:.2f}", flush=True)

            if step % args.val_rate == 0:
                validation_loss, validation_psnr, validation_ssim = validate(diffusion, val_loader, device)

                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    epochs_without_improvement = 0
                    save_checkpoint(output_dir / "val_best.pt", model, optimizer, step, {"model": model_config.__dict__, "steps": args.steps, "sigma_max": args.sigma_max})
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
                    print(f"early_stopping iteration={step} best_validation_loss={best_validation_loss:.6f}")
                    return
    
    save_checkpoint(output_dir / "model_final.pt", model, optimizer, args.iterations, {"model": model_config.__dict__, "steps": args.steps, "sigma_max": args.sigma_max})
    print(f"saved={output_dir / 'model_final.pt'} device={device}")


if __name__ == "__main__":
    main()