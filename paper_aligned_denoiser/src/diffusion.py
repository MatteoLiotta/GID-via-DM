"""Training objective and Gaussian posterior sampler from the paper."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .noise_scheduler import LinearGaussianSchedule


class GaussianDiffusion:
    def __init__(self, model: nn.Module, schedule: LinearGaussianSchedule) -> None:
        self.model = model
        self.schedule = schedule

    def training_loss(
        self,
        clean: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Train f(x_t,t) to estimate x_0 with the paper's L2 objective."""
        noisy, sampled_timesteps = self.schedule.add_noise(clean, timesteps, generator)
        prediction = self.model(noisy, sampled_timesteps)
        return F.mse_loss(prediction, clean), prediction, noisy, sampled_timesteps

    @torch.no_grad()
    def sample(
        self,
        noisy: torch.Tensor,
        *,
        start_step: Optional[int] = None,
        stochastic: bool = True,
        generator: Optional[torch.Generator] = None,
        clip_intermediate: bool = False,
    ) -> torch.Tensor:
        """Run Algorithm 3 from observed x_start to a clean posterior sample."""
        resolved_start = self.schedule.steps if start_step is None else int(start_step)
        if resolved_start < 1 or resolved_start > self.schedule.steps:
            raise ValueError(f"start_step must lie in [1, {self.schedule.steps}]")
        if not noisy.is_floating_point() or not torch.isfinite(noisy).all():
            raise ValueError("noisy input must be a finite floating-point tensor")

        was_training = self.model.training
        self.model.eval()
        try:
            sigmas = self.schedule.sigmas(noisy.device, noisy.dtype)
            current = noisy.clone()
            batch = current.shape[0]

            # next_step is t+1 in Eq. (27); current is x_{t+1}.
            for next_step in range(resolved_start, 1, -1):
                timestep = torch.full((batch,), next_step, device=current.device, dtype=torch.long)
                clean_hat = self.model(current, timestep)
                if clip_intermediate:
                    clean_hat = clean_hat.clamp(-1.0, 1.0)

                sigma_t = sigmas[next_step - 1]
                sigma_t_plus_1 = sigmas[next_step]
                ratio = (sigma_t / sigma_t_plus_1).square()
                current = ratio * current + (1.0 - ratio) * clean_hat

                if stochastic:
                    posterior_std = (sigma_t / sigma_t_plus_1) * torch.sqrt(
                        torch.clamp_min(sigma_t_plus_1.square() - sigma_t.square(), 0.0)
                    )
                    current = current + posterior_std * torch.randn(
                        current.shape,
                        device=current.device,
                        dtype=current.dtype,
                        generator=generator,
                    )

            timestep_one = torch.ones(batch, device=current.device, dtype=torch.long)
            return self.model(current, timestep_one).clamp(-1.0, 1.0)
        finally:
            self.model.train(was_training)
