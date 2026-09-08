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

from src.dataset import ImagePatchDatasetGray
from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule
from src.utils import save_checkpoint

def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Dataset")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sigma-max", type=float, default=0.392)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--save-every", type=int, default=500)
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

    # Create the dataset and dataloader
    dataset = ImagePatchDatasetGray(data_root, args.patch_size, args.patches_per_image, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=device.type == "cuda")

    # Create the model, diffusion process, and optimizer
    model_config = UNetConfig()
    model = TimeConditionedUNet(model_config).to(device)
    schedule = LinearGaussianSchedule(args.steps, args.sigma_max)
    diffusion = GaussianDiffusion(model, schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Set up the output directory and start training
    output_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    iterator = iter(loader)
    model.train()
    start = time()
    with open("loss.csv", "w") as f:
        f.write("step,loss\n")
        for step in range(1, args.iterations + 1):

            try:
                clean = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                clean = next(iterator)

            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            loss = diffusion.training_loss(clean)
            loss.backward()
            f.write(f"{step},{loss.item()}\n")

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            if step == 1 or step % 100 == 0:
                f.flush()
                print(f"step={step}/{args.iterations} | Train loss={loss.item():.6f} | Time: {time()-start:.2f}", flush=True)
            if step % args.save_every == 0:
                save_checkpoint(output_dir / "checkpoint_latest.pt", model, optimizer, step, {"model": model_config.__dict__, "steps": args.steps, "sigma_max": args.sigma_max})
                    
    save_checkpoint(output_dir / "model_final.pt", model, optimizer, args.iterations, {"model": model_config.__dict__, "steps": args.steps, "sigma_max": args.sigma_max})
    print(f"saved={output_dir / 'model_final.pt'} device={device}")


if __name__ == "__main__":
    main()
