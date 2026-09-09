"""Image, metric, padding and checkpoint helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image
from torch.nn import functional as F


def to_uint8(image: torch.Tensor) -> torch.Tensor:
    """Convert normalized CHW/BCHW images to displayable uint8."""
    return ((image.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    converted = to_uint8(image.detach().cpu())
    if converted.ndim == 4:
        if converted.shape[0] != 1:
            raise ValueError("save_image accepts one BCHW image at a time")
        converted = converted[0]
    if converted.ndim != 3 or converted.shape[0] not in (1, 3):
        raise ValueError("save_image expects CHW with one or three channels")
    if converted.shape[0] == 1:
        Image.fromarray(converted[0].numpy(), mode="L").save(path)
    else:
        Image.fromarray(converted.permute(1, 2, 0).numpy(), mode="RGB").save(path)


def per_image_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction.float() - target.float()).square().flatten(1).mean(1)


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return PSNR for each image whose normalized data range is two."""
    mse = per_image_mse(prediction, target)
    return 10.0 * torch.log10(4.0 / mse.clamp_min(torch.finfo(mse.dtype).tiny))


def structural_similarity(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 2.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Return a standard Gaussian-window SSIM score for each BCHW image."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("SSIM expects prediction and target with matching BCHW shapes")
    prediction = prediction.float()
    target = target.float()
    window_size = min(window_size, prediction.shape[-2], prediction.shape[-1])
    if window_size % 2 == 0:
        window_size -= 1
    if window_size < 3:
        raise ValueError("images are too small for SSIM")

    coordinates = torch.arange(window_size, device=prediction.device, dtype=prediction.dtype)
    coordinates = coordinates - (window_size - 1) / 2
    gaussian = torch.exp(-(coordinates.square()) / (2 * sigma**2))
    gaussian = gaussian / gaussian.sum()
    window = torch.outer(gaussian, gaussian)
    channels = prediction.shape[1]
    window = window.expand(channels, 1, window_size, window_size)
    padding = window_size // 2

    def filter_image(image: torch.Tensor) -> torch.Tensor:
        return F.conv2d(image, window, padding=padding, groups=channels)

    mu_prediction = filter_image(prediction)
    mu_target = filter_image(target)
    mu_prediction_sq = mu_prediction.square()
    mu_target_sq = mu_target.square()
    mu_cross = mu_prediction * mu_target
    variance_prediction = filter_image(prediction.square()) - mu_prediction_sq
    variance_target = filter_image(target.square()) - mu_target_sq
    covariance = filter_image(prediction * target) - mu_cross
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2 * mu_cross + c1) * (2 * covariance + c2)) / (
        (mu_prediction_sq + mu_target_sq + c1)
        * (variance_prediction + variance_target + c2)
    )
    return score.flatten(1).mean(1)


def pad_to_multiple(image: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad BCHW on the bottom/right and return the original (height, width)."""
    if image.ndim != 4 or multiple < 1:
        raise ValueError("expected BCHW input and a positive multiple")
    height, width = image.shape[-2:]
    pad_height = (-height) % multiple
    pad_width = (-width) % multiple
    if not pad_height and not pad_width:
        return image, (height, width)
    mode = "reflect" if height > pad_height and width > pad_width else "replicate"
    return F.pad(image, (0, pad_width, 0, pad_height), mode=mode), (height, width)


def crop_to_size(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    height, width = size
    return image[..., :height, :width]


def read_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "config" not in checkpoint:
        raise ValueError("Invalid checkpoint: expected model weights and configuration")
    config = checkpoint["config"]
    if not isinstance(config, dict) or config.get("format_version") != 2:
        raise ValueError(
            "Legacy checkpoint has no exact architecture/schedule contract. "
            "Retrain it with the corrected trainer instead of guessing defaults."
        )
    return checkpoint


def restore_checkpoint(
    checkpoint: dict[str, Any],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[Any] = None,
) -> int:
    model.load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None:
        if "optimizer" not in checkpoint:
            raise ValueError("Checkpoint cannot resume training because optimizer state is missing")
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    rng_state = checkpoint.get("rng_state", {})
    if rng_state.get("torch") is not None:
        torch.set_rng_state(rng_state["torch"])
    if torch.cuda.is_available() and rng_state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng_state["cuda"])
    return int(checkpoint.get("step", 0))


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: dict[str, Any],
    scaler: Optional[Any] = None,
) -> None:
    """Atomically write a resumable version-2 checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "config": config,
        "rng_state": {"torch": torch.get_rng_state()},
    }
    if torch.cuda.is_available():
        payload["rng_state"]["cuda"] = torch.cuda.get_rng_state_all()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)
