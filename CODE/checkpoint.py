"""Atomic local checkpoints and fast inference loading."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

try:
    from .diffusion import DiffusionProcess
    from .model import build_model
    from .parameters import ModelConfig, NoiseConfig, TrainConfig
except ImportError:  # Direct execution from CODE/.
    from diffusion import DiffusionProcess
    from model import build_model
    from parameters import ModelConfig, NoiseConfig, TrainConfig


FORMAT_VERSION = 1


def _torch_load(path: str | Path, map_location: str | torch.device) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.0 compatibility.
        return torch.load(path, map_location=map_location)


def read_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> Dict[str, Any]:
    checkpoint = _torch_load(path, map_location=device)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint.get('format_version')}")
    required = {"model_state", "model_config", "noise_config"}
    missing = required - checkpoint.keys()
    if missing:
        raise RuntimeError(f"Checkpoint is missing keys: {sorted(missing)}")
    return checkpoint


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_config: ModelConfig,
    noise_config: NoiseConfig,
    train_config: TrainConfig,
    global_step: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[Any] = None,
) -> Path:
    """Write to a sibling temporary file then atomically replace the target."""
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "global_step": global_step,
        "model_state": model.state_dict(),
        "model_config": asdict(model_config),
        "noise_config": asdict(noise_config),
        "train_config": train_config.to_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state"] = scaler.state_dict()

    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def load_for_inference(
    path: str | Path, device: str | torch.device
) -> Tuple[nn.Module, DiffusionProcess, Dict[str, Any]]:
    checkpoint = read_checkpoint(path, device)
    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    noise_config = NoiseConfig.from_dict(checkpoint["noise_config"])
    model = build_model(model_config, noise_config.noise_type).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, DiffusionProcess(model, noise_config), checkpoint
