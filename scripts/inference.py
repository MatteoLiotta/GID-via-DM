#!/usr/bin/env python3
"""Denoise one RGB image or all supported images in a directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import numpy as np
from PIL import Image

# This command move the execution path from ./src/scripts/inference.py to ./src so that the sibling src package can be resolved.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import IMAGE_EXTENSIONS, find_images
from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule
from src.utils import load_checkpoint, save_image


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_rgb(path: Path) -> torch.Tensor:
    # Convert RGB image to CHW tensor normalized to [-1, 1]
    with Image.open(path) as source:
        image = source.convert("RGB")
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div(127.5).sub(1.0)


def load_grayscale(path: Path) -> torch.Tensor:
    # Convert grayscale image to CHW tensor normalized to [-1, 1]
    with Image.open(path) as source:
        image = source.convert("L")
        return torch.from_numpy(np.array(image)).unsqueeze(0).float().div(127.5).sub(1.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--already_noisy", action="store_true")
    parser.add_argument("--RGB", action="store_true")
    return parser


def main() -> None:
    # Takes all inputs from command line
    args = build_parser().parse_args()
    ALREADYNOISY = args.already_noisy

    device = resolve_device(args.device)

    model = TimeConditionedUNet(
        UNetConfig(image_channels=3 if args.RGB else 1)
    ).to(device)
    checkpoint = load_checkpoint(args.checkpoint, model, device)
    metadata = checkpoint.get("config", {})
    schedule = LinearGaussianSchedule(metadata.get("steps", 40), metadata.get("sigma_max", 0.5))
    diffusion = GaussianDiffusion(model, schedule)

    print(f"Loaded sigma_max = {schedule.sigma_max}")
    print(f"Equivalent paper sigma = {schedule.sigma_max * 127.5:.2f}")

    source = Path(args.input)
    images = [source] if source.is_file() else find_images(source)
    if not images:
        raise FileNotFoundError(f"No supported images found in {source}")
    output_dir = Path(args.output_dir)

    for image_path in images:
        # Load the image and convert it to a tensor
        if args.RGB:
            noisy = load_rgb(image_path).unsqueeze(0).to(device)
        else:
            noisy = load_grayscale(image_path).unsqueeze(0).to(device)

        if not ALREADYNOISY:
            # Forcefully set the maximum noise level 
            timesteps = torch.full(
            (noisy.shape[0],),
            schedule.steps,
            device=device,
            dtype=torch.long,
            )

            # Give the timestep N to the scheduler
            noisy, _ = schedule.add_noise(noisy, timesteps)
            relative = image_path.name if source.is_file() else image_path.relative_to(source)
            if args.RGB:
                save_image(noisy, output_dir / Path(relative).with_name(Path(relative).stem + "_noisy_RGB.png"))
            else:
                save_image(noisy, output_dir / Path(relative).with_name(Path(relative).stem + "_noisy_Gray.png"))

        # Denoise the image from timestep N to timestep 0   
        clean = diffusion.sample(noisy, stochastic=not args.deterministic)

        relative = image_path.name if source.is_file() else image_path.relative_to(source)
        if args.RGB:
            save_image(clean, output_dir / Path(relative).with_name(Path(relative).stem + "_denoised_RGB.png"))
            print(f"saved={output_dir / Path(relative).with_name(Path(relative).stem + '_denoised_RGB.png')}")
        else:
            save_image(clean, output_dir / Path(relative).with_name(Path(relative).stem + "_denoised_Gray.png"))
            print(f"saved={output_dir / Path(relative).with_name(Path(relative).stem + '_denoised_Gray.png')}")


if __name__ == "__main__":
    main()
