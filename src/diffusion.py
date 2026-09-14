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


    def training_loss(self, clean: torch.Tensor, timesteps: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None,) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the training loss for a batch of clean images. Use the 
        
            TrainLoss(theta) = ||f(x_t, t) - x_0||^2 loss

        As in the paper.
        """
        # We add noise to the clean images and get the corresponding timesteps
        noisy, timesteps = self.schedule.add_noise(clean, timesteps, generator)

        # We then predict the clean images from the noisy ones using the model
        prediction = self.model(noisy, timesteps)

        # MSE over all pixels (and channels) is the training loss
        loss = F.mse_loss(prediction, clean)

        return loss, prediction, noisy, timesteps

    @torch.no_grad() # This function is used to generate samples from the model, so we don't need gradients.
    def sample(self, noisy: torch.Tensor, start_step: Optional[int] = None, stochastic: bool = True, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Reverse-sample a clean image from an observed noisy state x_t.

        At each step, the network predicts the clean image x_0 from the current state x_t; 
        This prediction is used to construct the Gaussian reverse distribution 
        
                        p_theta(x_{t-1} | x_t) which approximates  q(x_{t-1} | x_t, x_0_hat)

        which is then used to sample the next state x_{t-1}. In particular:

            * mu = (sigma_{t-1} / sigma_t)^2 x_t  + [1 - (sigma_{t-1} / sigma_t)^2] x_0_hat,

            * sigma_post = (sigma_{t-1} / sigma_t) * sqrt(sigma_t^2 - sigma_{t-1}^2).

        The next state x_{t-1} is sampled from this distribution when ``stochastic=True``; 
        otherwise only its mean is used (and there is no actual sampling)

        This process is repeated until x_1 is reached, after which the final clean
        estimate is obtained directly as x_0 = f_theta(x_1, 1).
        """

        # Choose the start step and make sure is a valid input
        resolved_start = self.schedule.steps if start_step is None else int(start_step)
        if resolved_start < 1 or resolved_start > self.schedule.steps:
            raise ValueError(f"start_step must lie in [1, {self.schedule.steps}]")
        
        # Remember if the model was training
        was_training = self.model.training
        self.model.eval()

        try:
            # Get the noise standard deviations for each timestep
            sigmas = self.schedule.sigmas(noisy.device)

            # Create a copy of the noisy input to iteratively denoise
            current = noisy.clone()
            batch = current.shape[0]

            for next_step in range(resolved_start, 1, -1):

                # We create the timestep tensor for the current step, which is used to condition the model's 
                # prediction
                timestep = torch.full((batch,), next_step, device=current.device, dtype=torch.long)

                # Produce an approximation of the clean image from the current noisy image
                clean_hat = self.model(current, timestep) 

                # Save the current and next noise levels
                sigma_now, sigma_next = sigmas[next_step - 1], sigmas[next_step]

                # Compute the mean of the posterior distribution for the next step
                # The ratio of the current and next noise levels is used to interpolate between the current 
                # noisy image and the predicted clean image.
                # It follows the formula for the posterior mean in a Gaussian diffusion process:
                # mean = r*x_t + (1-r)*x_0_hat, where r = (sigma_t / sigma_{t+1})^2
                ratio = (sigma_now / sigma_next).square()

                ## MU OF THE NEW TIME t-1 DISTRIBUTION --------------
                current = ratio * current + (1.0 - ratio) * clean_hat
                ## --------------------------------------------------

                if stochastic:
                    # If we want to add stochasticity to the sampling process, we compute the standard deviation 
                    # of the posterior distribution. The formula for the posterior standard deviation is derived from the properties of Gaussian 
                    # distributions. 
                    # Theposterior_std = (sigma_t / sigma_{t+1}) * sqrt(sigma_{t+1}^2 - sigma_t^2)
                    #
                    # In this case the model precition is used to obtain the next node distribution, allowing 
                    # to sample an image from that.

                    ## SD of the new time t distribution -------------------------------------------------
                    posterior_std = (sigma_now / sigma_next) * torch.sqrt(
                                            torch.clamp_min(sigma_next.square() - sigma_now.square(), 0.0)
                                        )
                    ## -----------------------------------------------------------------------------------

                    ## SAMPLE of that distribution (using reparameterization trick, with sampled mean and sd) -------------------------------------
                    current = current + posterior_std * torch.randn(current.shape, device=current.device, dtype=current.dtype, generator=generator)
                    # x_t-1 =   mu    +     sigma     *    z 
                    ## ----------------------------------------------------------------------------------------------------------------------------


                # At this point we have taken a step from x_t to x_{t-1}.
                # We need to repeat until we reach x_1.
            
            # Finally, we return the predicted clean image from the last step, which is x_0_hat.
            return self.model(current, torch.ones(batch, device=current.device, dtype=torch.long)).clamp(-1.0, 1.0)
        finally:
            self.model.train(was_training)