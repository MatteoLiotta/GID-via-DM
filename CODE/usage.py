#!/usr/bin/env python3
"""Batch denoise one image or a directory using a locally saved checkpoint."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader

try:
    from .checkpoint import load_for_inference
    from .dataset import InferenceImageDataset, padded_inference_collate
    from .train import resolve_device
except ImportError:  # Direct execution from CODE/.
    from checkpoint import load_for_inference
    from dataset import InferenceImageDataset, padded_inference_collate
    from train import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="model_final.pt or a resumable checkpoint")
    parser.add_argument("--input", required=True, help="Noisy image or directory of noisy images")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--deterministic", action="store_true", help="Use transition means only")
    parser.add_argument(
        "--clean-input",
        action="store_true",
        help="Treat inputs as clean and synthesize terminal noise before denoising",
    )
    parser.add_argument("--save-synthetic-noisy", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    return parser


def save_image(image: torch.Tensor, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    array = image.squeeze(0).detach().clamp(0, 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(array, mode="L").save(destination)


def output_path(output_root: Path, relative: Path, suffix: str) -> Path:
    return output_root / relative.parent / f"{relative.stem}{suffix}.png"


def make_generator(device: torch.device, seed: int) -> Optional[torch.Generator]:
    if device.type == "mps":
        torch.manual_seed(seed)
        return None
    try:
        generator = torch.Generator(device=device)
    except RuntimeError:
        torch.manual_seed(seed)
        return None
    return generator.manual_seed(seed)


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1 or args.num_samples < 1 or args.num_workers < 0:
        raise ValueError("batch-size/num-samples must be positive and num-workers nonnegative.")
    if args.deterministic and args.num_samples != 1:
        raise ValueError("--deterministic produces one unique result; use --num-samples 1.")

    device = resolve_device(args.device)
    model, diffusion, checkpoint = load_for_inference(args.checkpoint, device)
    dataset = InferenceImageDataset(args.input)
    downsample_factor = 2 ** (len(model.config.channel_multipliers) - 1)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=partial(padded_inference_collate, multiple=downsample_factor),
    )
    output_root = Path(args.output_dir).expanduser().resolve()
    print(
        f"device={device} images={len(dataset)} batch_size={args.batch_size} "
        f"noise={diffusion.config.noise_type} checkpoint_step={checkpoint.get('global_step', 0)}"
    )

    for batch_index, batch in enumerate(loader):
        inputs = batch["images"].to(device, non_blocking=True)
        terminal_noisy = inputs
        if args.clean_input:
            noise_generator = make_generator(device, args.seed + batch_index * 10_000)
            terminal_noisy = diffusion.add_terminal_noise(inputs, noise_generator)

        relative_paths: Sequence[Path] = batch["relative_paths"]
        sizes: Sequence[tuple[int, int]] = batch["sizes"]
        sample_mean: Optional[torch.Tensor] = None
        for sample_index in range(args.num_samples):
            generator = make_generator(
                device, args.seed + batch_index * 10_000 + sample_index + 1
            )
            generated = diffusion.sample(
                terminal_noisy,
                stochastic=not args.deterministic,
                generator=generator,
            )
            sample_mean = (
                generated / args.num_samples
                if sample_mean is None
                else sample_mean + generated / args.num_samples
            )
            if args.save_samples and args.num_samples > 1:
                for item_index, (relative, (height, width)) in enumerate(
                    zip(relative_paths, sizes)
                ):
                    save_image(
                        generated[item_index, :, :height, :width],
                        output_path(
                            output_root / "samples",
                            relative,
                            f"_sample_{sample_index + 1:03d}",
                        ),
                    )

        assert sample_mean is not None
        for item_index, (relative, (height, width)) in enumerate(zip(relative_paths, sizes)):
            main_suffix = "_mean" if args.num_samples > 1 else "_denoised"
            save_image(
                sample_mean[item_index, :, :height, :width],
                output_path(output_root, relative, main_suffix),
            )
            if args.clean_input and args.save_synthetic_noisy:
                save_image(
                    terminal_noisy[item_index, :, :height, :width],
                    output_path(output_root, relative, "_noisy"),
                )
    print(f"outputs={output_root}")


if __name__ == "__main__":
    main()
