"""
Linear Gaussian forward-process schedule.
The noise scheduler defines how much Gaussian noise corresponds to each diffusion timestep.
"""

from __future__ import annotations

import torch
from typing import Any, Optional


class LinearGaussianSchedule:
    """
    Linearly increase the noise standard deviation from zero to sigma_max.
    """

    def __init__(self, steps: int = 40, sigma_max: float = 0.5) -> None:

        if steps < 1 or sigma_max <= 0:
            raise ValueError("steps must be positive and sigma_max must be > 0")
        
        self.steps = steps
        self.sigma_max = sigma_max

    def sigmas(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return the noise standard deviations for each timestep."""
        return torch.linspace(0.0, self.sigma_max, self.steps + 1, device=device)
        # Linearly, because linearly spaced between 0 and sigma_max

    def add_noise(
        self, clean: torch.Tensor, timesteps: torch.Tensor | None = None, generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create x_t and return the sampled one-based timesteps."""

        batch = clean.shape[0] # Get the batch size from the clean tensor
        if timesteps is None: # If timesteps are not provided, sample them randomly
            timesteps = torch.randint(1, self.steps + 1, (batch,), device=clean.device, generator=generator)

        # Check if the timesteps are valid
        if timesteps.shape != (batch,) or (timesteps < 1).any() or (timesteps > self.steps).any():
            raise ValueError(f"timesteps must have shape [batch] and lie in [1, {self.steps}]")

        # Produce the sigma steps
        all_sigma = self.sigmas(clean.device)

        # Choose the corresponding sigma for each timestep, 
        sigma = all_sigma[timesteps]

        # Reshape sigma tensor to match the dimension of the image tensor
        sigma = sigma.view(batch, *([1] * (clean.ndim - 1)))

        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)

        # This is the adding noise step: xt = x0 + sigma_t * N(0,1)
        return clean + sigma * noise, timesteps