"""Image conversion, metrics and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image


def to_uint8(image: torch.Tensor) -> torch.Tensor:
    """Convert CHW/BCHW normalized images to uint8 in the original range."""
    return ((image.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    image = to_uint8(image.detach().cpu())

    # Remove batch dimension: BCHW -> CHW
    if image.ndim == 4:
        image = image[0]

    # Grayscale: [1, H, W] -> [H, W]
    if image.shape[0] == 1:
        image = image.squeeze(0)
        Image.fromarray(image.numpy(), mode="L").save(path)
    else:
        # RGB: [3, H, W] -> [H, W, 3]
        Image.fromarray(
            image.permute(1, 2, 0).numpy(),
            mode="RGB",
        ).save(path)


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((prediction.float() - target.float()) ** 2).item()
    return float("inf") if mse == 0 else 10.0 * torch.log10(torch.tensor(4.0 / mse)).item()


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int, config: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": config}, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, device: torch.device | str) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    return checkpoint
