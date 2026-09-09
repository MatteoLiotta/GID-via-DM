#!/usr/bin/env python3
"""Denoise images with strict checkpoint/noise matching and posterior sampling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import find_images
from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule
from src.utils import (
    crop_to_size,
    pad_to_multiple,
    read_checkpoint,
    restore_checkpoint,
    save_image,
)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_grayscale(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = np.asarray(source.convert("L"), dtype=np.float32)
    return torch.from_numpy(image).unsqueeze(0).div(127.5).sub(1.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--input-mode",
        required=True,
        choices=("clean", "noisy"),
        help="Explicitly prevents accidental double-noising",
    )
    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=None,
        help="Known AWGN sigma in [0,255] units; required for an already-noisy input",
    )
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Posterior-mean-like path; smoother than the paper's stochastic samples",
    )
    parser.add_argument(
        "--save-mean",
        action="store_true",
        help="Also average generated samples; the mean is expected to be smoother",
    )
    parser.add_argument("--save-noisy-preview", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    return parser


def output_base(image_path: Path, source: Path, output_dir: Path) -> Path:
    relative = image_path.name if source.is_file() else image_path.relative_to(source)
    return output_dir / Path(relative).with_suffix("")


def main() -> None:
    args = build_parser().parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    if args.deterministic and args.samples != 1:
        raise ValueError("Deterministic samples are identical; use --samples 1")
    if args.input_mode == "noisy" and args.noise_sigma is None:
        raise ValueError("--noise-sigma is required when --input-mode noisy")

    device = resolve_device(args.device)
    checkpoint = read_checkpoint(args.checkpoint, "cpu")
    config = checkpoint["config"]
    try:
        model_config = UNetConfig(**config["model"])
        schedule = LinearGaussianSchedule.from_config(config["schedule"])
    except (KeyError, TypeError) as error:
        raise ValueError("Checkpoint is missing exact model or schedule metadata") from error
    model = TimeConditionedUNet(model_config).to(device)
    restore_checkpoint(checkpoint, model)
    diffusion = GaussianDiffusion(model, schedule)

    selected_sigma = schedule.pixel_sigma_max if args.noise_sigma is None else args.noise_sigma
    start_step = schedule.step_for_pixel_sigma(selected_sigma)
    print(
        f"checkpoint_step={checkpoint.get('step', 0)} pixel_sigma={selected_sigma:g} "
        f"normalized_sigma={schedule.sigmas()[start_step].item():.9f} start_step={start_step}",
        flush=True,
    )
    if args.deterministic:
        print(
            "warning: deterministic inference removes Eq. (27) posterior noise and is expected to blur details",
            flush=True,
        )
    if args.input_mode == "noisy":
        print(
            "warning: stored noisy images are already quantized/clipped; use in-memory corruption for paper comparisons",
            flush=True,
        )

    source = Path(args.input)
    images = [source] if source.is_file() else find_images(source)
    if not images:
        raise FileNotFoundError(f"No supported images found in {source}")
    output_dir = Path(args.output_dir)

    for image_index, image_path in enumerate(images):
        loaded = load_grayscale(image_path).unsqueeze(0).to(device)
        padded, original_size = pad_to_multiple(loaded, model.spatial_multiple)
        if args.input_mode == "clean":
            timestep = torch.full((1,), start_step, device=device, dtype=torch.long)
            corruption_generator = torch.Generator(device=device).manual_seed(
                args.seed + image_index * 10_000
            )
            observed, _ = schedule.add_noise(padded, timestep, corruption_generator)
        else:
            observed = padded

        base = output_base(image_path, source, output_dir)
        if args.save_noisy_preview or args.input_mode == "clean":
            save_image(crop_to_size(observed, original_size), base.with_name(base.name + "_noisy.png"))

        generated: list[torch.Tensor] = []
        for sample_index in range(args.samples):
            sample_generator = torch.Generator(device=device).manual_seed(
                args.seed + image_index * 10_000 + sample_index + 1
            )
            sample = diffusion.sample(
                observed,
                start_step=start_step,
                stochastic=not args.deterministic,
                generator=sample_generator,
                clip_intermediate=False,
            )
            sample = crop_to_size(sample, original_size)
            generated.append(sample)
            suffix = "_denoised.png" if args.samples == 1 else f"_sample_{sample_index + 1:02d}.png"
            destination = base.with_name(base.name + suffix)
            save_image(sample, destination)
            print(f"saved={destination}", flush=True)

        if args.save_mean:
            mean_sample = torch.stack(generated).mean(dim=0)
            mean_path = base.with_name(base.name + "_sample_mean.png")
            save_image(mean_sample, mean_path)
            print(f"saved={mean_path} (posterior mean; intentionally smoother)", flush=True)


if __name__ == "__main__":
    main()
