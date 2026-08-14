from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from checkpoint import load_for_inference, save_checkpoint
from diffusion import DiffusionProcess
from model import build_model
from parameters import ModelConfig, NoiseConfig, TrainConfig


class DiffusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model_config = ModelConfig(
            base_channels=8,
            channel_multipliers=(1, 2),
            num_res_blocks=1,
            time_embedding_dim=32,
            attention_levels=(1,),
            attention_heads=1,
        )

    def test_paper_schedules(self) -> None:
        gaussian = DiffusionProcess(
            build_model(self.model_config, "gaussian"),
            NoiseConfig(noise_type="gaussian", diffusion_steps=20, gaussian_sigma=25),
        )._schedule(torch.device("cpu"))
        self.assertEqual(float(gaussian[0]), 0.0)
        self.assertAlmostEqual(float(gaussian[-1]), 25.0)
        self.assertTrue(torch.all(gaussian[1:] > gaussian[:-1]))

        gamma = DiffusionProcess(
            build_model(self.model_config, "gamma"),
            NoiseConfig(noise_type="gamma", diffusion_steps=20, gamma_alpha=26),
        )._schedule(torch.device("cpu"))
        self.assertTrue(torch.isinf(gamma[0]))
        self.assertAlmostEqual(float(gamma[-1]), 26.0)
        self.assertTrue(torch.all(gamma[1:-1] > gamma[2:]))

    def test_all_training_corruptions_and_model_inputs(self) -> None:
        clean = torch.full((2, 1, 16, 16), 127.0)
        timesteps = torch.tensor([1, 4])
        for noise_type in ("gaussian", "gamma", "poisson"):
            config = NoiseConfig(noise_type=noise_type, diffusion_steps=4)
            model = build_model(self.model_config, noise_type)
            diffusion = DiffusionProcess(model, config)
            example = diffusion.corrupt_training_batch(clean, timesteps)
            self.assertEqual(example["x_t"].shape, clean.shape)
            loss = diffusion.training_loss(clean)
            self.assertEqual(loss.ndim, 0)
            self.assertTrue(torch.isfinite(loss))

    def test_deterministic_sampler_shapes(self) -> None:
        noisy = torch.full((2, 1, 16, 16), 127.0)
        for noise_type in ("gaussian", "gamma", "poisson"):
            model = build_model(self.model_config, noise_type)
            diffusion = DiffusionProcess(
                model, NoiseConfig(noise_type=noise_type, diffusion_steps=3)
            )
            result = diffusion.sample(noisy, stochastic=False)
            self.assertEqual(result.shape, noisy.shape)
            self.assertTrue(torch.isfinite(result).all())

    def test_checkpoint_round_trip(self) -> None:
        noise = NoiseConfig(noise_type="gaussian", diffusion_steps=3)
        train = TrainConfig(
            data_roots=("unused",),
            image_size=16,
            batch_size=1,
            model=self.model_config,
            noise=noise,
        )
        model = build_model(self.model_config, noise.noise_type)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, self.model_config, noise, train, global_step=7)
            loaded, diffusion, metadata = load_for_inference(path, "cpu")
            self.assertEqual(metadata["global_step"], 7)
            self.assertEqual(diffusion.config.noise_type, "gaussian")
            self.assertEqual(
                set(model.state_dict().keys()), set(loaded.state_dict().keys())
            )


if __name__ == "__main__":
    unittest.main()
