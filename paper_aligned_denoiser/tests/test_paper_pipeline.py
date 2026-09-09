import pytest


torch = pytest.importorskip("torch")

from src.diffusion import GaussianDiffusion
from src.model import TimeConditionedUNet, UNetConfig
from src.noise_scheduler import LinearGaussianSchedule, normalized_sigma
from src.utils import crop_to_size, pad_to_multiple


def test_paper_noise_presets() -> None:
    sigma_25 = LinearGaussianSchedule.from_pixel_sigma(25)
    sigma_50 = LinearGaussianSchedule.from_pixel_sigma(50)
    assert sigma_25.steps == 20
    assert sigma_50.steps == 40
    assert sigma_25.sigma_max == pytest.approx(25 / 127.5)
    assert sigma_50.sigma_max == pytest.approx(50 / 127.5)


def test_forward_noise_uses_normalized_standard_deviation() -> None:
    schedule = LinearGaussianSchedule.from_pixel_sigma(25)
    clean = torch.zeros(4096, 1, 1, 1)
    timesteps = torch.full((clean.shape[0],), schedule.steps, dtype=torch.long)
    generator = torch.Generator().manual_seed(7)
    noisy, _ = schedule.add_noise(clean, timesteps, generator)
    assert noisy.std().item() == pytest.approx(normalized_sigma(25), rel=0.04)


def test_known_sigma_must_match_a_schedule_step() -> None:
    schedule = LinearGaussianSchedule.from_pixel_sigma(25)
    assert schedule.step_for_pixel_sigma(25) == 20
    assert schedule.step_for_pixel_sigma(12.5) == 10
    with pytest.raises(ValueError):
        schedule.step_for_pixel_sigma(12.0)


class _RecordingCleanEstimator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.timesteps: list[int] = []

    def forward(self, image, timesteps):
        self.timesteps.extend(timesteps.tolist())
        return torch.zeros_like(image)


def test_sampler_uses_algorithm_3_timestep_order() -> None:
    model = _RecordingCleanEstimator()
    schedule = LinearGaussianSchedule(4, 0.2)
    diffusion = GaussianDiffusion(model, schedule)
    diffusion.sample(torch.zeros(1, 1, 16, 16), stochastic=False)
    assert model.timesteps == [4, 3, 2, 1]


def test_padding_round_trip_avoids_model_interpolation() -> None:
    image = torch.zeros(1, 1, 424, 640)
    padded, original_size = pad_to_multiple(image, 16)
    assert padded.shape[-2:] == (432, 640)
    assert crop_to_size(padded, original_size).shape == image.shape


@pytest.mark.slow
def test_default_model_is_paper_scale() -> None:
    model = TimeConditionedUNet(UNetConfig())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert 68_000_000 <= parameters <= 76_000_000
