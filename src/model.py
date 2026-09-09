"""Small grayscale U-Net that predicts clean x_0 from x_t and its timestep."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class UNetConfig: # Parameters for the U-Net architecture.
    image_channels: int = 1 # 1 for grayscale images, 3 for RGB images
    base_channels: int = 64 # Number of channels in the first layer
    channel_multipliers: tuple[int, ...] = (1, 2, 4) # Multipliers for the number of channels down the U-Net
    time_embedding_dim: int = 256 # Dimension of the time embedding vector
    dropout: float = 0.2 # Dropout rate for the convolutional blocks


class _TimeEmbedding(nn.Module):    
    '''Sinusoidal time embedding that transform the timestep into a vector.
    
       This allow the U-Net to understand at what point of the chain is and how much noise have to remove. 
    '''
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # We will create half of the embedding using sine
        # and the other half using cosine.
        half = self.dimension // 2

        # Create a set of different frequencies.
        # Each frequency is used to encode the timestep at a different scale.        
        frequency = torch.exp(
            -math.log(10_000.0) * torch.arange(half, device=timesteps.device) / max(half - 1, 1)
        )

        # Multiply every timestep by every frequency.
        # If timesteps has shape [batch_size] and half=128,
        # the result has shape [batch_size, 128].
        values = timesteps.float()[:, None] * frequency[None, :]

        # Convert the values into sinusoidal features.
        # We concatenate sine and cosine features to obtain
        # the final time representation.
        embedding = torch.cat((values.sin(), values.cos()), dim=1)

        # If the requested embedding dimension is odd,
        # add one zero-valued feature to reach the desired size.
        if self.dimension % 2:
            embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=1)

        # Return the time embedding.
        # Shape: [batch_size, dimension]
        return embedding


class _Block(nn.Module):
    '''Convolutional class of the U-Net'''

    def __init__(self, input_channels: int, output_channels: int, time_dim: int, dropout: float) -> None:
        super().__init__()

        # The first layer contains:
        # + Split and normilize the input channels in 8
        # + It use SiLu as activation function
        # + Convolutional with a kernel of 3x3 and a padding of 1
        self.first = nn.Sequential(nn.GroupNorm(8, input_channels), 
                                   nn.SiLU(), 
                                   nn.Conv2d(input_channels, output_channels, 3, padding=1))

        # It change the time dimension in something compresible to the U-Net
        self.time = nn.Linear(time_dim, output_channels)

        # the second layer contains:
        # + Split and normilize the output channels of the first in 8
        # + It use SiLu as activation function
        # + Some dropout
        # + Convolutional with a kernel of 3x3 and a padding of 1. 
        #
        # Here the number of channels is the same in input as output
        self.second = nn.Sequential(nn.GroupNorm(8, output_channels), 
                                    nn.SiLU(), 
                                    nn.Dropout(dropout), 
                                    nn.Conv2d(output_channels, output_channels, 3, padding=1))

        # It ensure that the channels are summable
        self.skip = nn.Conv2d(input_channels, output_channels, 1) if input_channels != output_channels else nn.Identity()

    def forward(self, image: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        # This is a residual block conditioned on the time
        #                  ┌── self.first ── + time ──  self.second ──┐
        # image ───────────┤                                          ├── + ── output
        #                  └──────────── self.skip ───────────────────┘
        hidden = self.first(image) + self.time(time)[:, :, None, None]
        return self.skip(image) + self.second(hidden)


class TimeConditionedUNet(nn.Module):
    """U-Net with three input and output channels for grayscale restoration."""

    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or UNetConfig()
        if self.config.image_channels != 1:
            raise ValueError("This denoiser is configured for grayscale images (1 channel)")
        channels = [self.config.base_channels * multiplier for multiplier in self.config.channel_multipliers]
        time_dim = self.config.time_embedding_dim
        self.time = nn.Sequential(_TimeEmbedding(self.config.base_channels), nn.Linear(self.config.base_channels, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.input = nn.Conv2d(self.config.image_channels, channels[0], 3, padding=1)
        self.down = nn.ModuleList()
        for current, output in zip(channels, channels[1:]):
            self.down.append(nn.ModuleList([_Block(current, current, time_dim, self.config.dropout), nn.Conv2d(current, output, 4, stride=2, padding=1)]))
        self.middle = _Block(channels[-1], channels[-1], time_dim, self.config.dropout)
        self.up = nn.ModuleList()
        for current, skip in zip(reversed(channels[:-1]), reversed(channels[1:])):
            self.up.append(nn.ModuleList([nn.ConvTranspose2d(skip, current, 4, stride=2, padding=1), _Block(current * 2, current, time_dim, self.config.dropout)]))
        self.output = nn.Sequential(
            nn.GroupNorm(8, channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], self.config.image_channels, 3, padding=1)
        )


    def forward(self, image: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time = self.time(timesteps)
        hidden = self.input(image)
        skips = []
        for block, downsample in self.down:
            hidden = block(hidden, time)
            skips.append(hidden)
            hidden = downsample(hidden)
        hidden = self.middle(hidden, time)
        for (upsample, block), skip in zip(self.up, reversed(skips)):
            hidden = upsample(hidden)
            if hidden.shape[-2:] != skip.shape[-2:]:
                hidden = nn.functional.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = block(torch.cat((hidden, skip), dim=1), time)
        return self.output(hidden)