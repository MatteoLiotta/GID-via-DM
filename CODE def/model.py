"""Time-conditioned U-Net used to estimate the clean image x_0."""

from parameters import *

def _group_count(channels, maximum = 32):
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps):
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
    def forward(self, x, embedding):
        raise NotImplementedError


class TimeSequential(nn.Sequential, TimeBlock):
    def forward(self, x, embedding):
        for layer in self:
            x = layer(x, embedding) if isinstance(layer, TimeBlock) else layer(x)
        return x


class ResidualBlock(TimeBlock):
    def __init__(
        self,
        input_channels,
        output_channels,
        embedding_channels,
        dropout,
        use_checkpoint,
    ):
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

    def _forward(self, x, embedding):
        hidden = self.input_layers(x)
        hidden = hidden + self.embedding_layers(embedding).to(hidden.dtype)[:, :, None, None]
        return self.skip(x) + self.output_layers(hidden)

    def forward(self, x, embedding):
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(self._forward, x, embedding, use_reentrant=False)
        return self._forward(x, embedding)


class AttentionBlock(nn.Module):
    def __init__(self, channels, heads, use_checkpoint):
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

    def _forward(self, x):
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

    def forward(self, x):
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.operation = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.operation(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.operation = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.operation(x)


## =============== ##
## MODEL (finally) ##
## =============== ##
class TimeConditionedUNet(nn.Module):
    """A DDPM-style U-Net whose output estimates clean x_0, not noise epsilon."""

    def __init__(self, conditional_channels=IMAGE_CHANNELS):
        super().__init__()
        self.conditional_channels = conditional_channels
        time_dim = TIME_EMBEDDING_DIM
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(BASE_CHANNELS),
            nn.Linear(BASE_CHANNELS, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        channels = BASE_CHANNELS
        self.input_blocks = nn.ModuleList(
            [TimeSequential(nn.Conv2d(conditional_channels, channels, 3, padding=1))]
        )
        skip_channels = [channels]

        for level, multiplier in enumerate(CHANNEL_MULTIPLIERS):
            output_channels = BASE_CHANNELS * multiplier
            for _ in range(NUM_RES_BLOCKS):
                layers = [
                    ResidualBlock(
                        channels,
                        output_channels,
                        time_dim,
                        DROPOUT,
                        GRADIENT_CHECKPOINTING,
                    )
                ]
                channels = output_channels
                if level in ATTENTION_LEVELS:
                    layers.append(
                        AttentionBlock(
                            channels, ATTENTION_HEADS, GRADIENT_CHECKPOINTING
                        )
                    )
                self.input_blocks.append(TimeSequential(*layers))
                skip_channels.append(channels)
            if level != len(CHANNEL_MULTIPLIERS) - 1:
                self.input_blocks.append(TimeSequential(Downsample(channels)))
                skip_channels.append(channels)

        self.middle_block = TimeSequential(
            ResidualBlock(
                channels,
                channels,
                time_dim,
                DROPOUT,
                GRADIENT_CHECKPOINTING,
            ),
            AttentionBlock(channels, ATTENTION_HEADS, GRADIENT_CHECKPOINTING),
            ResidualBlock(
                channels,
                channels,
                time_dim,
                DROPOUT,
                GRADIENT_CHECKPOINTING,
            ),
        )

        self.output_blocks = nn.ModuleList()
        for level, multiplier in reversed(list(enumerate(CHANNEL_MULTIPLIERS))):
            output_channels = BASE_CHANNELS * multiplier
            for block_index in range(NUM_RES_BLOCKS + 1):
                layers = [
                    ResidualBlock(
                        channels + skip_channels.pop(),
                        output_channels,
                        time_dim,
                        DROPOUT,
                        GRADIENT_CHECKPOINTING,
                    )
                ]
                channels = output_channels
                if level in ATTENTION_LEVELS:
                    layers.append(
                        AttentionBlock(
                            channels, ATTENTION_HEADS, GRADIENT_CHECKPOINTING
                        )
                    )
                if level > 0 and block_index == NUM_RES_BLOCKS:
                    layers.append(Upsample(channels))
                self.output_blocks.append(TimeSequential(*layers))

        if skip_channels:
            raise RuntimeError("Internal U-Net skip-channel construction error.")
        self.output = nn.Sequential(
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, IMAGE_CHANNELS, 3, padding=1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, image, timesteps):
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


def build_model(noise_type=NOISE):
    # Eq. (47) conditions Poisson restoration on both x_t and terminal x_N.
    conditional_channels = IMAGE_CHANNELS * (2 if noise_type == "poisson" else 1)
    return TimeConditionedUNet(conditional_channels=conditional_channels)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())
