"""Training loss and conditional reverse sampling for Gaussian diffusion."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .noise_scheduler import LinearGaussianSchedule
from .utils import psnr
from skimage.metrics import structural_similarity as ssim

class GaussianDiffusion:
    def __init__(self, model: nn.Module, schedule: LinearGaussianSchedule | None = None) -> None:
        self.model = model
        self.schedule = schedule or LinearGaussianSchedule() # Default to a linear schedule if none is provided.

    def training_loss(self, clean: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        # We add noise to the clean images and get the corresponding timesteps
        noisy, timesteps = self.schedule.add_noise(clean)

        # We then predict the clean images from the noisy ones using the model
        prediction = self.model(noisy, timesteps)

        # MSE over all pixels (and channels) is the training loss
        loss = F.mse_loss(prediction, clean)

        # Calculate PSNR 
        psnr_value = psnr(prediction, clean)

        # Calculate SSIM on the batch using CPU NumPy arrays.
        # Images are normalized in [-1, 1], therefore data_range=2.0.
        prediction_np = (
            prediction.detach()
            .clamp(-1.0, 1.0)
            .float()
            .cpu()
            .numpy()
        )

        clean_np = (
            clean.detach()
            .clamp(-1.0, 1.0)
            .float()
            .cpu()
            .numpy()
        )

        ssim_scores = []

        for predicted_image, clean_image in zip(prediction_np, clean_np):
            # Grayscale: [1, H, W] -> [H, W]
            predicted_image = predicted_image[0]
            clean_image = clean_image[0]
            score = ssim(
                clean_image,
                predicted_image,
                data_range=2.0,
            )

            ssim_scores.append(score)

        ssmi_value = sum(ssim_scores) / len(ssim_scores)

        return loss, psnr_value, ssmi_value

    @torch.no_grad() # This function is used to generate samples from the model, so we don't need gradients.
    def sample(self, noisy: torch.Tensor, stochastic: bool = True, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Reverse from an observed x_N; output remains normalized in [-1, 1]."""

        # Remember if the model was training
        was_training = self.model.training
        self.model.eval()

        try:
            # Get the noise standard deviations for each timestep
            sigmas = self.schedule.sigmas(noisy.device)

            # Create a copy of the noisy input to iteratively denoise
            current = noisy.clone()
            batch = current.shape[0]

            for next_step in range(self.schedule.steps, 1, -1):

                # We create the timestep tensor for the current step, which is used to condition the model's 
                # prediction
                timestep = torch.full((batch,), next_step, device=current.device, dtype=torch.long)

                # Produce an approximation of the clean image from the current noisy image
                clean_hat = self.model(current, timestep).clamp(-1.0, 1.0)

                # Save the current and next noise levels
                sigma_now, sigma_next = sigmas[next_step - 1], sigmas[next_step]

                # Compute the mean of the posterior distribution for the next step
                # The ratio of the current and next noise levels is used to interpolate between the current 
                # noisy image and the predicted clean image.
                # It follows the formula for the posterior mean in a Gaussian diffusion process:
                # mean = r*x_t + (1-r)*x_0_hat, where r = (sigma_t / sigma_{t+1})^2
                ratio = (sigma_now / sigma_next).square()
                mean = ratio * current + (1.0 - ratio) * clean_hat

                if stochastic:
                    # If we want to add stochasticity to the sampling process, we compute the standard deviation 
                    # of the posterior distribution
                    # The formula for the posterior standard deviation is derived from the properties of Gaussian 
                    # distributions:
                    # posterior_std = (sigma_t / sigma_{t+1}) * sqrt(sigma_{t+1}^2 - sigma_t^2)

                    posterior_std = (sigma_now / sigma_next) * (sigma_next.square() - sigma_now.square()).sqrt()
                    mean = mean + posterior_std * torch.randn(current.shape, device=current.device, dtype=current.dtype, generator=generator)
                current = mean

                # At this point we have taken a step from x_t to x_{t-1}.
                # We need to repeat until we reach x_1.
            
            # Finally, we return the predicted clean image from the last step, which is x_0_hat.
            return self.model(current, torch.ones(batch, device=current.device, dtype=torch.long)).clamp(-1.0, 1.0)
        finally:
            self.model.train(was_training)