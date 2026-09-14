"""Small grayscale U-Net that predicts clean x_0 from x_t and its timestep."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class UNetConfig: # Parameters for the U-Net architecture.
    image_channels: int = 1 # 1 for grayscale images, 3 for RGB images
    base_channels: int = 64 # Number of channels in the first layer
    channel_multipliers: tuple[int, ...] = (1, 2, 4, 8,) # Multipliers for the number of channels down the U-Net
    blocks_per_level: int = 2
    time_embedding_dim: int = 256 # Dimension of the time embedding vector
    dropout: float = 0.15 # Dropout rate for the convolutional blocks
    norm_groups: int = 8
    attention_heads: int = 64
    attention_head_dim: int = 16

def _group_count(channels: int, requested: int) -> int:
    groups = min(channels, requested)
    while channels % groups:
        groups -= 1
    return groups

class _TimeEmbedding(nn.Module):    
    '''
        Sinusoidal time embedding that transform the timestep into a vector.
        This allow the U-Net to understand at what point of the chain is and how much noise have to remove. 
        The formula:
            
            * P_emb(pos, 2i) = sin( pos / 10000^(2i/d_model) )
            * P_emb(pos, 2i+1) = cos( pos / 10000^(2i/d_model) )

        where pos is the timestep and d_model is the dimension of the embedding.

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
            -math.log(10_000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) 
            / max(half - 1, 1)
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


class _ResidualBlock(nn.Module):

    '''
    Convolutional class of the U-Net
    '''

    def __init__(self, 
                 input_channels: int, 
                 output_channels: int, 
                 time_dim: int, 
                 dropout: float,
                 norm_groups: int) -> None:
        super().__init__()

        # The first layer contains:
        # + Split and normilize the input channels in 8
        # + It use SiLu as activation function
        # + Convolutional with a kernel of 3x3 and a padding of 1
        self.norm1 = nn.GroupNorm(_group_count(input_channels, norm_groups), input_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)

        # It change the time dimension in something compresible to the U-Net
        self.time = nn.Linear(time_dim, output_channels)

        # the second layer contains:
        # + Split and normilize the output channels of the first in 8
        # + It use SiLu as activation function
        # + Some dropout
        # + Convolutional with a kernel of 3x3 and a padding of 1. 
        #
        # Here the number of channels is the same in input as output
        self.norm2 = nn.GroupNorm(_group_count(output_channels, norm_groups), output_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)

        # It ensure that the channels are summable
        self.skip = nn.Conv2d(input_channels, output_channels, 1) if input_channels != output_channels else nn.Identity()

    def forward(self, image: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        # This is a residual block conditioned on the time:
        #
        #                  ┌──> self.first + time ───> self.second ──┐
        # image ───────────┤                                         + ─── output
        #                  └────────────> self.skip ─────────────────┘
        #
        # 
        # * It takes a feature map of the image (first) and sum it with tensor that contains 
        #   the information on timestep (time).
        # * Then it makes a second feature map (skip) that we sum with another transformation 
        #   of the first feature map (second).
        # 
        # In this way the newtork doesn't have to model a complete new image, but it adds some 
        # changes to the old one.

        hidden = self.conv1(self.act1(self.norm1(image)))
        hidden = hidden + self.time(self.act1(time))[:, :, None, None]
        hidden = self.conv2(self.dropout(self.act2(self.norm2(hidden))))

        return self.skip(image) + hidden



class _AttentionBlock(nn.Module):
    """Memory-conscious bottleneck attention used by the paper-scale model."""

    def __init__(self, 
                 channels: int, 
                 heads: int, 
                 head_dim: int, 
                 norm_groups: int) -> None:
            
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            inner_channels = heads * head_dim
            self.norm = nn.GroupNorm(_group_count(channels, norm_groups), channels)
            self.qkv = nn.Conv1d(channels, inner_channels * 3, 1)
            self.projection = nn.Conv1d(inner_channels, channels, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = image.shape
        hidden = self.norm(image).reshape(batch, channels, height * width)
        query, key, value = self.qkv(hidden).chunk(3, dim=1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch, self.heads, self.head_dim, height * width).transpose(-1, -2)

        query, key, value = map(split_heads, (query, key, value))
        if hasattr(F, "scaled_dot_product_attention"):
            attended = F.scaled_dot_product_attention(query, key, value)
        else:
            scale = self.head_dim**-0.5
            weights = torch.softmax((query * scale) @ key.transpose(-1, -2), dim=-1)
            attended = weights @ value
        attended = attended.transpose(-1, -2).reshape(batch, -1, height * width)
        attended = self.projection(attended).reshape(batch, channels, height, width)
        return image + attended

class TimeConditionedUNet(nn.Module):
    """U-Net with three input and output channels for grayscale restoration."""

    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()

        # Import the configuration
        self.config = config or UNetConfig()

        self.act = nn.SiLU()

        # Define the numbers of channels down the U-net
        channels = [self.config.base_channels * multiplier 
                    for multiplier in self.config.channel_multipliers]

        # Save the time dimension and the new tensor that contain the sinusoidal version of the timestep
        # It will then transformed in a more comprehensive information for the net with 2 linear layers
        time_dim = self.config.time_embedding_dim
        self.spatial_multiple = 2 ** (len(channels) - 1)

        self.time = nn.Sequential(_TimeEmbedding(time_dim), 
                                  nn.Linear(time_dim, time_dim), 
                                  nn.SiLU(), 
                                  nn.Linear(time_dim, time_dim))

        # First transformation [B, 1, H, W] -> [B, 128, H, W]
        self.input = nn.Conv2d(self.config.image_channels, channels[0], 3, padding=1)

        # We add 3 more downsampling levels [B, 128, H, W] -> [B, 256, H/2, W/2] -> [B, 512, H/4, W/4]
        self.down = nn.ModuleList()
        for current, output in zip(channels, channels[1:]):
            blocks = nn.ModuleList(
                _ResidualBlock(
                    current,
                    current,
                    time_dim,
                    self.config.dropout,
                    self.config.norm_groups,
                )
                for _ in range(self.config.blocks_per_level)
            )
            self.down.append(
                nn.ModuleList((blocks, nn.Conv2d(current, output, 4, stride=2, padding=1)))
            )

        self.middle = _ResidualBlock(
            channels[-1],
            channels[-1],
            time_dim,
            self.config.dropout,
            self.config.norm_groups,
        )
        self.middle_attention = (
            _AttentionBlock(
                channels[-1],
                self.config.attention_heads,
                self.config.attention_head_dim,
                self.config.norm_groups,
            )
            if self.config.attention_heads
            else nn.Identity()
        )

        self.up = nn.ModuleList()
        for current, skip_channels in zip(reversed(channels[:-1]), reversed(channels[1:])):
            blocks = nn.ModuleList(
                [
                    _ResidualBlock(
                        current * 2,
                        current,
                        time_dim,
                        self.config.dropout,
                        self.config.norm_groups,
                    )
                ]
                + [
                    _ResidualBlock(
                        current,
                        current,
                        time_dim,
                        self.config.dropout,
                        self.config.norm_groups,
                    )
                    for _ in range(self.config.blocks_per_level - 1)
                ]
            )
            self.up.append(
                nn.ModuleList(
                    (nn.ConvTranspose2d(skip_channels, current, 4, stride=2, padding=1), blocks)
                )
            )

        self.output_norm = nn.GroupNorm(
            _group_count(channels[0], self.config.norm_groups), channels[0]
        )
        self.output = nn.Conv2d(channels[0], self.config.image_channels, 3, padding=1)


    def forward(self, image: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time = self.time(timesteps)
        hidden = self.input(image)
        skips: list[torch.Tensor] = []

        for blocks, downsample in self.down:
            for block in blocks:
                hidden = block(hidden, time)
            skips.append(hidden)
            hidden = downsample(hidden)

        hidden = self.middle(hidden, time)
        hidden = self.middle_attention(hidden)

        for (upsample, blocks), skip in zip(self.up, reversed(skips)):
            hidden = upsample(hidden, output_size=skip.shape)
            if hidden.shape[-2:] != skip.shape[-2:]:
                raise RuntimeError("internal U-Net shape mismatch; input was not padded correctly")
            hidden = torch.cat((hidden, skip), dim=1)
            for block in blocks:
                hidden = block(hidden, time)

        return self.output(self.act(self.output_norm(hidden)))
