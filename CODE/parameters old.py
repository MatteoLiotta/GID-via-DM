"""Central configuration for training and inference.

Defaults follow Xie et al., *Diffusion Model for Generative Image
Denoising*: 128x128 gray patches, batch size 32, AdamW at 1e-4, and the
paper's representative low-noise settings (N=20).
"""


SUPPORTED_NOISE_TYPES = ("gaussian", "gamma", "poisson")
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATAROOT = "$PROJECT_ROOT/Dataset/DIV2K_train_HR" 
NOISE = "gaussian"
GAUSSIAN_SIGMA = 25
DIFFUSION_STEPS = 20
NUM_WORKERS = 4
CHECKPOINT_DIR = "$SCRIPT_DIR/checkpoints"





@dataclass
class ModelConfig:
    image_channels: int = 1
    base_channels: int = 64
    channel_multipliers: Tuple[int, ...] = (1, 2, 4, 8)
    num_res_blocks: int = 2
    time_embedding_dim: int = 256
    dropout: float = 0.0
    attention_levels: Tuple[int, ...] = (3,)
    attention_heads: int = 4
    gradient_checkpointing: bool = False

    def validate(self) -> None:
        if self.image_channels != 1:
            raise ValueError("The paper trains on grayscale images; image_channels must be 1.")
        if self.base_channels < 8:
            raise ValueError("base_channels must be at least 8.")
        if not self.channel_multipliers or any(value < 1 for value in self.channel_multipliers):
            raise ValueError("channel_multipliers must contain positive integers.")
        if self.num_res_blocks < 1:
            raise ValueError("num_res_blocks must be positive.")
        invalid_levels = set(self.attention_levels) - set(range(len(self.channel_multipliers)))
        if invalid_levels:
            raise ValueError(f"Invalid attention levels: {sorted(invalid_levels)}")
        attention_channels = {
            self.base_channels * self.channel_multipliers[level]
            for level in self.attention_levels
        } | {self.base_channels * self.channel_multipliers[-1]}
        if any(channels % self.attention_heads for channels in attention_channels):
            raise ValueError("attention_heads must divide every attention channel count.")

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "ModelConfig":
        values = dict(values)
        for key in ("channel_multipliers", "attention_levels"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


@dataclass
class NoiseConfig:
    noise_type: str = "gaussian"
    diffusion_steps: int = 20
    gaussian_sigma: float = 25.0
    gamma_alpha: float = 26.0
    poisson_lambda: float = 0.2
    intensity_max: float = 255.0

    def validate(self) -> None:
        if self.noise_type not in SUPPORTED_NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {SUPPORTED_NOISE_TYPES}.")
        if self.diffusion_steps < 2:
            raise ValueError("diffusion_steps must be at least 2.")
        if self.gaussian_sigma <= 0:
            raise ValueError("gaussian_sigma must be positive.")
        if self.gamma_alpha <= 1:
            raise ValueError("gamma_alpha must be greater than 1.")
        if self.poisson_lambda <= 0:
            raise ValueError("poisson_lambda must be positive.")
        if self.intensity_max <= 0:
            raise ValueError("intensity_max must be positive.")

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "NoiseConfig":
        return cls(**values)


@dataclass
class TrainConfig:
    data_roots: Tuple[str, ...] = (str(PROJECT_ROOT / "Dataset" / "DIV2K_train_HR"),)
    checkpoint_dir: str = "checkpoints"
    image_size: int = 128
    patches_per_image: int = 8
    batch_size: int = 32
    num_workers: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    max_train_steps: int = 500_000
    gradient_accumulation_steps: int = 1
    save_every_steps: int = 5_000
    log_every_steps: int = 50
    mixed_precision: bool = True
    seed: int = 42
    device: str = "auto"
    resume: str | None = None
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def validate(self) -> None:
        self.noise.validate()
        self.model.validate()
        if not self.data_roots:
            raise ValueError("At least one data root is required.")
        downsample_factor = 2 ** (len(self.model.channel_multipliers) - 1)
        if self.image_size <= 0 or self.image_size % downsample_factor:
            raise ValueError(
                f"image_size must be positive and divisible by {downsample_factor}."
            )
        for name in (
            "patches_per_image",
            "batch_size",
            "max_train_steps",
            "gradient_accumulation_steps",
            "save_every_steps",
            "log_every_steps",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
