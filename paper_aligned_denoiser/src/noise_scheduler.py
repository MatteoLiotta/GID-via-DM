"""Paper-aligned linear Gaussian forward-process schedule."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch


PIXEL_SCALE = 127.5
PAPER_GAUSSIAN_PRESETS = {25.0: 20, 50.0: 40}


def normalized_sigma(pixel_sigma: float) -> float:
    """Convert a standard deviation on [0, 255] to the [-1, 1] domain."""
    if not math.isfinite(pixel_sigma) or pixel_sigma <= 0:
        raise ValueError("pixel_sigma must be a finite positive number")
    return pixel_sigma / PIXEL_SCALE


def pixel_sigma(normalized_value: float) -> float:
    """Convert a standard deviation on [-1, 1] to the [0, 255] domain."""
    if not math.isfinite(normalized_value) or normalized_value <= 0:
        raise ValueError("normalized sigma must be a finite positive number")
    return normalized_value * PIXEL_SCALE


def paper_steps_for_sigma(pixel_sigma_value: float) -> int:
    """Return the paper's diffusion-step count for its two Gaussian settings."""
    for preset_sigma, steps in PAPER_GAUSSIAN_PRESETS.items():
        if math.isclose(pixel_sigma_value, preset_sigma, rel_tol=0.0, abs_tol=1e-9):
            return steps
    raise ValueError(
        "The paper specifies automatic step counts only for sigma=25 (N=20) "
        "and sigma=50 (N=40); provide --steps for another noise level."
    )


class LinearGaussianSchedule:
    """Linearly increase noise std from zero to ``sigma_max`` on [-1, 1]."""

    def __init__(self, steps: int, sigma_max: float) -> None:
        if steps < 1:
            raise ValueError("steps must be positive")
        if not math.isfinite(sigma_max) or sigma_max <= 0:
            raise ValueError("sigma_max must be a finite positive number")
        self.steps = int(steps)
        self.sigma_max = float(sigma_max)

    @classmethod
    def from_pixel_sigma(cls, pixel_sigma_value: float, steps: Optional[int] = None) -> "LinearGaussianSchedule":
        resolved_steps = paper_steps_for_sigma(pixel_sigma_value) if steps is None else steps
        return cls(resolved_steps, normalized_sigma(pixel_sigma_value))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LinearGaussianSchedule":
        try:
            steps = int(config["steps"])
            sigma_max = float(config["sigma_max"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Checkpoint is missing a valid Gaussian schedule") from error
        schedule = cls(steps, sigma_max)
        saved_pixel_sigma = config.get("pixel_sigma_max")
        if saved_pixel_sigma is not None and not math.isclose(
            float(saved_pixel_sigma), schedule.pixel_sigma_max, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError("Checkpoint contains inconsistent normalized and pixel-space sigma values")
        return schedule

    @property
    def pixel_sigma_max(self) -> float:
        return pixel_sigma(self.sigma_max)

    def to_config(self) -> dict[str, Any]:
        return {
            "kind": "linear_gaussian_std",
            "steps": self.steps,
            "sigma_max": self.sigma_max,
            "pixel_sigma_max": self.pixel_sigma_max,
            "normalization": "[-1, 1]",
        }

    def sigmas(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return sigma_t=(t/N)*sigma_N for t=0,...,N."""
        return torch.linspace(0.0, self.sigma_max, self.steps + 1, device=device, dtype=dtype)

    def step_for_pixel_sigma(self, pixel_sigma_value: float, tolerance: float = 1e-6) -> int:
        """Map a known input noise level to an exactly represented schedule step."""
        sigma_value = normalized_sigma(pixel_sigma_value)
        raw_step = sigma_value * self.steps / self.sigma_max
        step = int(round(raw_step))
        if step < 1 or step > self.steps:
            raise ValueError(
                f"Input sigma={pixel_sigma_value:g} is outside checkpoint range "
                f"(0, {self.pixel_sigma_max:g}]"
            )
        represented = self.sigma_max * step / self.steps
        if not math.isclose(sigma_value, represented, rel_tol=tolerance, abs_tol=tolerance):
            represented_pixels = represented * PIXEL_SCALE
            raise ValueError(
                f"Input sigma={pixel_sigma_value:g} is not a checkpoint noise level; "
                f"nearest step {step} represents sigma={represented_pixels:g}."
            )
        return step

    def add_noise(
        self,
        clean: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample x_t=x_0+sigma_t*epsilon without clipping or quantization."""
        if not clean.is_floating_point():
            raise TypeError("clean images must be floating-point tensors normalized to [-1, 1]")
        batch = clean.shape[0]
        if timesteps is None:
            timesteps = torch.randint(
                1,
                self.steps + 1,
                (batch,),
                device=clean.device,
                generator=generator,
            )
        if timesteps.shape != (batch,) or (timesteps < 1).any() or (timesteps > self.steps).any():
            raise ValueError(f"timesteps must have shape [batch] and lie in [1, {self.steps}]")

        sigma = self.sigmas(clean.device, clean.dtype)[timesteps]
        sigma = sigma.view(batch, *([1] * (clean.ndim - 1)))
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        return clean + sigma * noise, timesteps
