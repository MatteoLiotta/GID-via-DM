"""Paper-scale time-conditioned U-Net for predicting clean x_0."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, requested: int) -> int:
    groups = min(channels, requested)
    while channels % groups:
        groups -= 1
    return groups


@dataclass(frozen=True)
class UNetConfig:
    """Architecture saved verbatim in every version-2 checkpoint."""

    architecture_version: int = 2
    image_channels: int = 1
    base_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2, 4, 8, 16)
    blocks_per_level: int = 2
    time_embedding_dim: int = 256
    dropout: float = 0.10
    norm_groups: int = 32
    attention_heads: int = 4
    attention_head_dim: int = 64

    def __post_init__(self) -> None:
        if self.architecture_version != 2:
            raise ValueError("Only architecture_version=2 is supported; retrain legacy checkpoints")
        if self.image_channels < 1 or self.base_channels < 8:
            raise ValueError("image_channels and base_channels must be positive")
        if len(self.channel_multipliers) < 2 or min(self.channel_multipliers) < 1:
            raise ValueError("channel_multipliers must contain at least two positive values")
        if self.blocks_per_level < 1 or self.time_embedding_dim < 2:
            raise ValueError("blocks_per_level and time_embedding_dim are too small")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.norm_groups < 1 or self.attention_heads < 0 or self.attention_head_dim < 1:
            raise ValueError("invalid normalization or attention configuration")


class _TimeEmbedding(nn.Module):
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
        values = timesteps.float()[:, None] * frequencies[None, :]
        embedding = torch.cat((values.sin(), values.cos()), dim=1)
        if self.dimension % 2:
            embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=1)
        return embedding


class _ResidualBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        time_dim: int,
        dropout: float,
        norm_groups: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(input_channels, norm_groups), input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, output_channels)
        self.norm2 = nn.GroupNorm(_group_count(output_channels, norm_groups), output_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.skip = (
            nn.Conv2d(input_channels, output_channels, 1)
            if input_channels != output_channels
            else nn.Identity()
        )

    def forward(self, image: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(image)))
        hidden = hidden + self.time(F.silu(time))[:, :, None, None]
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return self.skip(image) + hidden


class _AttentionBlock(nn.Module):
    """Memory-conscious bottleneck attention used by the paper-scale model."""

    def __init__(self, channels: int, heads: int, head_dim: int, norm_groups: int) -> None:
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
    """Approximately 72.5M parameters with two residual blocks per level."""

    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or UNetConfig()
        channels = [
            self.config.base_channels * multiplier
            for multiplier in self.config.channel_multipliers
        ]
        time_dim = self.config.time_embedding_dim
        self.spatial_multiple = 2 ** (len(channels) - 1)

        self.time = nn.Sequential(
            _TimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input = nn.Conv2d(self.config.image_channels, channels[0], 3, padding=1)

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
        if image.ndim != 4 or timesteps.shape != (image.shape[0],):
            raise ValueError("expected image BCHW and one timestep per batch item")
        if image.shape[-2] % self.spatial_multiple or image.shape[-1] % self.spatial_multiple:
            raise ValueError(
                f"height and width must be divisible by {self.spatial_multiple}; "
                "pad before calling the model"
            )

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
            hidden = upsample(hidden)
            if hidden.shape[-2:] != skip.shape[-2:]:
                raise RuntimeError("internal U-Net shape mismatch; input was not padded correctly")
            hidden = torch.cat((hidden, skip), dim=1)
            for block in blocks:
                hidden = block(hidden, time)

        return self.output(F.silu(self.output_norm(hidden)))
