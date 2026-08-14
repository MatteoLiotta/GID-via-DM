"""Time-conditioned U-Net used to estimate the clean image x_0."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

try:
    from .parameters import ModelConfig
except ImportError:  # Direct execution from CODE/.
    from parameters import ModelConfig


def _group_count(channels: int, maximum: int = 32) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        arguments = timesteps.float().view(-1, 1) * frequencies.view(1, -1)
        embedding = torch.cat((arguments.sin(), arguments.cos()), dim=-1)
        if self.dimension % 2:
            embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
        return embedding


class TimeBlock(nn.Module):
    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TimeSequential(nn.Sequential, TimeBlock):
    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        for layer in self:
            x = layer(x, embedding) if isinstance(layer, TimeBlock) else layer(x)
        return x


class ResidualBlock(TimeBlock):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        embedding_channels: int,
        dropout: float,
        use_checkpoint: bool,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.input_layers = nn.Sequential(
            nn.GroupNorm(_group_count(input_channels), input_channels),
            nn.SiLU(),
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
        )
        self.embedding_layers = nn.Sequential(
            nn.SiLU(), nn.Linear(embedding_channels, output_channels)
        )
        self.output_layers = nn.Sequential(
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
        )
        nn.init.zeros_(self.output_layers[-1].weight)
        nn.init.zeros_(self.output_layers[-1].bias)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def _forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.input_layers(x)
        hidden = hidden + self.embedding_layers(embedding).to(hidden.dtype)[:, :, None, None]
        return self.skip(x) + self.output_layers(hidden)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(self._forward, x, embedding, use_reentrant=False)
        return self._forward(x, embedding)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, heads: int, use_checkpoint: bool) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError(f"Attention channels ({channels}) must be divisible by heads ({heads}).")
        self.channels = channels
        self.heads = heads
        self.use_checkpoint = use_checkpoint
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.projection = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        hidden = self.norm(x).reshape(batch, channels, height * width)
        query, key, value = self.qkv(hidden).chunk(3, dim=1)
        head_channels = channels // self.heads
        query = query.reshape(batch, self.heads, head_channels, -1)
        key = key.reshape(batch, self.heads, head_channels, -1)
        value = value.reshape(batch, self.heads, head_channels, -1)
        scale = head_channels ** -0.5
        weights = torch.einsum("bhcn,bhcm->bhnm", query * scale, key)
        weights = weights.softmax(dim=-1)
        attended = torch.einsum("bhnm,bhcm->bhcn", weights, value)
        attended = attended.reshape(batch, channels, height * width)
        return x + self.projection(attended).reshape(batch, channels, height, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.operation = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.operation(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.operation = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.operation(x)


class TimeConditionedUNet(nn.Module):
    """A DDPM-style U-Net whose output estimates clean x_0, not noise epsilon."""

    def __init__(self, config: ModelConfig, conditional_channels: int = 1) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.conditional_channels = conditional_channels
        time_dim = config.time_embedding_dim
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(config.base_channels),
            nn.Linear(config.base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        channels = config.base_channels
        self.input_blocks = nn.ModuleList(
            [TimeSequential(nn.Conv2d(conditional_channels, channels, 3, padding=1))]
        )
        skip_channels = [channels]

        for level, multiplier in enumerate(config.channel_multipliers):
            output_channels = config.base_channels * multiplier
            for _ in range(config.num_res_blocks):
                layers: list[nn.Module] = [
                    ResidualBlock(
                        channels,
                        output_channels,
                        time_dim,
                        config.dropout,
                        config.gradient_checkpointing,
                    )
                ]
                channels = output_channels
                if level in config.attention_levels:
                    layers.append(
                        AttentionBlock(
                            channels, config.attention_heads, config.gradient_checkpointing
                        )
                    )
                self.input_blocks.append(TimeSequential(*layers))
                skip_channels.append(channels)
            if level != len(config.channel_multipliers) - 1:
                self.input_blocks.append(TimeSequential(Downsample(channels)))
                skip_channels.append(channels)

        self.middle_block = TimeSequential(
            ResidualBlock(
                channels,
                channels,
                time_dim,
                config.dropout,
                config.gradient_checkpointing,
            ),
            AttentionBlock(channels, config.attention_heads, config.gradient_checkpointing),
            ResidualBlock(
                channels,
                channels,
                time_dim,
                config.dropout,
                config.gradient_checkpointing,
            ),
        )

        self.output_blocks = nn.ModuleList()
        for level, multiplier in reversed(list(enumerate(config.channel_multipliers))):
            output_channels = config.base_channels * multiplier
            for block_index in range(config.num_res_blocks + 1):
                layers = [
                    ResidualBlock(
                        channels + skip_channels.pop(),
                        output_channels,
                        time_dim,
                        config.dropout,
                        config.gradient_checkpointing,
                    )
                ]
                channels = output_channels
                if level in config.attention_levels:
                    layers.append(
                        AttentionBlock(
                            channels, config.attention_heads, config.gradient_checkpointing
                        )
                    )
                if level > 0 and block_index == config.num_res_blocks:
                    layers.append(Upsample(channels))
                self.output_blocks.append(TimeSequential(*layers))

        if skip_channels:
            raise RuntimeError("Internal U-Net skip-channel construction error.")
        self.output = nn.Sequential(
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, config.image_channels, 3, padding=1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, image: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        embedding = self.time_embedding(timesteps)
        hidden = image
        skips = []
        for block in self.input_blocks:
            hidden = block(hidden, embedding)
            skips.append(hidden)
        hidden = self.middle_block(hidden, embedding)
        for block in self.output_blocks:
            skip = skips.pop()
            if hidden.shape[-2:] != skip.shape[-2:]:
                raise ValueError(
                    "Input height and width must be divisible by the U-Net downsample factor."
                )
            hidden = block(torch.cat((hidden, skip), dim=1), embedding)
        return self.output(hidden)


def build_model(config: ModelConfig, noise_type: str) -> TimeConditionedUNet:
    # Eq. (47) conditions Poisson restoration on both x_t and terminal x_N.
    conditional_channels = config.image_channels * (2 if noise_type == "poisson" else 1)
    return TimeConditionedUNet(config, conditional_channels=conditional_channels)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
