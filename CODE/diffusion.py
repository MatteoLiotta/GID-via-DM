"""Forward corruptions and analytical reverse samplers from arXiv:2302.02398.

The network always estimates x_0 with an L2 objective. Gaussian, Gamma, and
Poisson modes differ only in their noise schedule/corruption and reverse
transition, matching Algorithms 2-7 of the paper.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as functional

try:
    from .parameters import NoiseConfig
except ImportError:  # Direct execution from CODE/.
    from parameters import NoiseConfig


class DiffusionProcess:
    def __init__(self, model: nn.Module, config: NoiseConfig) -> None:
        config.validate()
        self.model = model
        self.config = config

    @property
    def steps(self) -> int:
        return self.config.diffusion_steps

    def _schedule(self, device: torch.device) -> torch.Tensor:
        """Paper Appendix B: standard deviation grows linearly with t."""
        dtype = torch.float32
        indices = torch.arange(self.steps + 1, device=device, dtype=dtype)
        if self.config.noise_type == "gaussian":
            return self.config.gaussian_sigma * indices / self.steps

        schedule = torch.empty_like(indices)
        schedule[0] = torch.inf
        terminal = (
            self.config.gamma_alpha
            if self.config.noise_type == "gamma"
            else self.config.poisson_lambda
        )
        schedule[1:] = terminal * (self.steps / indices[1:]).square()
        return schedule

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        return image * (2.0 / self.config.intensity_max) - 1.0

    def denormalize(self, image: torch.Tensor) -> torch.Tensor:
        return (image + 1.0) * (self.config.intensity_max / 2.0)

    @staticmethod
    def _expand(values: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        return values.view(-1, *([1] * (image.ndim - 1)))

    def corrupt_training_batch(
        self, clean: torch.Tensor, timesteps: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Sample a correctly coupled (x_t, x_N) training batch."""
        batch = clean.shape[0]
        if timesteps is None:
            timesteps = torch.randint(1, self.steps + 1, (batch,), device=clean.device)
        if timesteps.shape != (batch,):
            raise ValueError("timesteps must have shape [batch].")
        if (timesteps < 1).any() or (timesteps > self.steps).any():
            raise ValueError(f"timesteps must lie in [1, {self.steps}].")

        schedule = self._schedule(clean.device)
        parameters = self._expand(schedule[timesteps], clean)
        terminal = schedule[self.steps]
        noise_type = self.config.noise_type

        if noise_type == "gaussian":
            noisy_t = clean + parameters * torch.randn_like(clean)
            return {"x_t": noisy_t, "t": timesteps}

        clean_nonnegative = clean.clamp_min(0.0)
        if noise_type == "gamma":
            concentration = parameters.expand_as(clean_nonnegative)
            eta = torch._standard_gamma(concentration) / concentration
            noisy_t = eta * clean_nonnegative
            return {"x_t": noisy_t, "t": timesteps}

        # A shared terminal count plus independent increments produces the
        # joint Poisson process required by Eqs. (39)-(41), rather than two
        # incorrectly independent noisy observations.
        terminal_counts = torch.poisson(terminal * clean_nonnegative)
        extra_rate = (parameters - terminal).clamp_min(0.0) * clean_nonnegative
        counts_t = terminal_counts + torch.poisson(extra_rate)
        return {
            "x_t": counts_t / parameters,
            "x_N": terminal_counts / terminal,
            "t": timesteps,
        }

    def _model_prediction_normalized(
        self,
        noisy_t: torch.Tensor,
        timesteps: torch.Tensor,
        terminal_noisy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.config.noise_type == "poisson":
            if terminal_noisy is None:
                raise ValueError("Poisson mode requires terminal noisy image x_N.")
            model_input = torch.cat(
                (self.normalize(noisy_t), self.normalize(terminal_noisy)), dim=1
            )
        else:
            model_input = self.normalize(noisy_t)
        return self.model(model_input, timesteps)

    def predict_clean(
        self,
        noisy_t: torch.Tensor,
        timesteps: torch.Tensor,
        terminal_noisy: Optional[torch.Tensor] = None,
        clamp: bool = True,
    ) -> torch.Tensor:
        prediction = self.denormalize(
            self._model_prediction_normalized(noisy_t, timesteps, terminal_noisy)
        )
        return prediction.clamp(0.0, self.config.intensity_max) if clamp else prediction

    def training_loss(self, clean: torch.Tensor) -> torch.Tensor:
        examples = self.corrupt_training_batch(clean)
        prediction = self._model_prediction_normalized(
            examples["x_t"], examples["t"], examples.get("x_N")
        )
        target = self.normalize(clean)
        return functional.mse_loss(prediction, target)

    def add_terminal_noise(
        self, clean: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Generate x_N for testing a checkpoint on known clean images."""
        terminal = self._schedule(clean.device)[self.steps]
        clean_nonnegative = clean.clamp_min(0.0)
        if self.config.noise_type == "gaussian":
            noise = torch.randn(
                clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
            )
            return clean + terminal * noise
        if self.config.noise_type == "gamma":
            concentration = torch.ones_like(clean_nonnegative) * terminal
            eta = torch._standard_gamma(concentration, generator=generator) / terminal
            return clean_nonnegative * eta
        counts = torch.poisson(terminal * clean_nonnegative, generator=generator)
        return counts / terminal

    @torch.no_grad()
    def sample(
        self,
        terminal_noisy: torch.Tensor,
        stochastic: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample x_0 conditioned on a batch of observed noisy x_N images."""
        was_training = self.model.training
        self.model.eval()
        try:
            if self.config.noise_type == "gaussian":
                result = self._sample_gaussian(terminal_noisy, stochastic, generator)
            elif self.config.noise_type == "gamma":
                result = self._sample_gamma(terminal_noisy, stochastic, generator)
            else:
                result = self._sample_poisson(terminal_noisy, stochastic, generator)
        finally:
            self.model.train(was_training)
        return result.clamp(0.0, self.config.intensity_max)

    def _timesteps(self, batch: int, value: int, device: torch.device) -> torch.Tensor:
        return torch.full((batch,), value, device=device, dtype=torch.long)

    def _sample_gaussian(
        self,
        terminal_noisy: torch.Tensor,
        stochastic: bool,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        schedule = self._schedule(terminal_noisy.device)
        current = terminal_noisy.clone()
        batch = current.shape[0]
        for t in range(self.steps - 1, 0, -1):
            next_step = t + 1
            clean_hat = self.predict_clean(
                current, self._timesteps(batch, next_step, current.device)
            )
            sigma_t = schedule[t]
            sigma_next = schedule[next_step]
            ratio = sigma_t.square() / sigma_next.square()
            mean = ratio * current + (1.0 - ratio) * clean_hat
            if stochastic:
                posterior_std = (
                    sigma_t / sigma_next * (sigma_next.square() - sigma_t.square()).sqrt()
                )
                noise = torch.randn(
                    current.shape,
                    device=current.device,
                    dtype=current.dtype,
                    generator=generator,
                )
                current = mean + posterior_std * noise
            else:
                current = mean
        return self.predict_clean(current, self._timesteps(batch, 1, current.device))

    def _sample_gamma(
        self,
        terminal_noisy: torch.Tensor,
        stochastic: bool,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        schedule = self._schedule(terminal_noisy.device)
        current = terminal_noisy.clamp_min(0.0).clone()
        batch = current.shape[0]
        for t in range(self.steps - 1, 0, -1):
            next_step = t + 1
            clean_hat = self.predict_clean(
                current, self._timesteps(batch, next_step, current.device)
            ).clamp_min(1e-6)
            increment = schedule[t] - schedule[next_step]
            if stochastic:
                concentration = torch.ones_like(current) * increment
                tau = torch._standard_gamma(concentration, generator=generator)
            else:
                tau = torch.ones_like(current) * increment
            current = (clean_hat * tau + schedule[next_step] * current) / schedule[t]
        return self.predict_clean(current, self._timesteps(batch, 1, current.device))

    def _sample_poisson(
        self,
        terminal_noisy: torch.Tensor,
        stochastic: bool,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        schedule = self._schedule(terminal_noisy.device)
        terminal_condition = terminal_noisy.clamp_min(0.0)
        current = terminal_condition.clone()
        batch = current.shape[0]
        for t in range(self.steps - 1, 0, -1):
            next_step = t + 1
            clean_hat = self.predict_clean(
                current,
                self._timesteps(batch, next_step, current.device),
                terminal_condition,
            ).clamp_min(0.0)
            increment = schedule[t] - schedule[next_step]
            rate = increment * clean_hat
            tau = (
                torch.poisson(rate, generator=generator)
                if stochastic
                else rate
            )
            current = (schedule[next_step] * current + tau) / schedule[t]
        return self.predict_clean(
            current, self._timesteps(batch, 1, current.device), terminal_condition
        )
