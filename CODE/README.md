# Generative Image Denoising - code

This is a PyTorch implementation of Xie, Yuan, Dong, and Li, *Diffusion Model
for Generative Image Denoising* (arXiv:2302.02398). It supports the Gaussian,
Gamma, and Poisson models derived in the paper, trains on image batches, and
saves a local `model_final.pt` for direct reuse.

## Theory implemented

The U-Net predicts the clean image `x_0` from a corrupted image `x_t` and the
time step, using the paper's L2 objective. Poisson mode additionally conditions
on the observed terminal image `x_N`, as required by Eq. (47).

| Mode | Forward marginal | Reverse implementation |
| --- | --- | --- |
| Gaussian | `x_t = x_0 + sigma_t z` | Algorithm 3 / Eq. (27) |
| Gamma | `x_t = x_0 Gamma(alpha_t,1)/alpha_t` | Algorithm 5 / Eq. (34) |
| Poisson | `x_t = Poisson(lambda_t x_0)/lambda_t` | Algorithm 7 / Eq. (45) |

Appendix B sets noise standard deviation proportional to `t/N`. Therefore
`sigma_t = sigma_N*t/N`, while `alpha_t` and `lambda_t` use
`terminal*(N/t)^2`. Poisson training uses shared terminal counts plus independent
count increments, preserving the joint process in Eqs. (39)-(41).

## Setup

From `CODE/`:

```bash
python -m venv ../py_env
source ../py_env/bin/activate
pip install -r requirements.txt
```

The paper uses grayscale 128x128 random crops from DIV2K and CBSD500, batch
size 32, AdamW, learning rate `1e-4`, gradient accumulation, and mixed
precision. The defaults match these settings. `--data-root` accepts a directory,
one image, or a text manifest; repeat it to combine datasets.

## Dataset download

The dataset is not stored in Git. On the first run, `train.py` downloads the
public Google Drive folder into `Dataset/`. Later runs detect the local images
and skip the download. Interrupted downloads remain in a hidden staging folder
and resume automatically; `Dataset/` is exposed only after a successful
download.

Download explicitly if desired:

```bash
python download_dataset.py
```

The configured Drive parent folder must contain a non-empty folder named
`Dataset`, including `Dataset/DIV2K_train_HR`. Use `--no-auto-download` with
`train.py` to disable this behavior, or `--dataset-url` to override the link.

## Train

Representative paper settings:

```bash
# Gaussian: sigma=25, N=20
python train.py --data-root ../Dataset/DIV2K_train_HR \
  --data-root ../Dataset/CBSD500 --noise gaussian \
  --gaussian-sigma 25 --diffusion-steps 20

# Gamma: alpha=26, N=20
python train.py --data-root ../Dataset/DIV2K_train_HR \
  --noise gamma --gamma-alpha 26 --diffusion-steps 20

# Poisson: lambda=0.2, N=20
python train.py --data-root ../Dataset/DIV2K_train_HR \
  --noise poisson --poisson-lambda 0.2 --diffusion-steps 20
```

Use `N=40` for the paper's stronger-noise settings (`sigma=50`, `alpha=6.5`,
or `lambda=0.1`). Training writes resumable `checkpoint_latest.pt`, a compact
inference `model_final.pt`, and JSON-lines history. Resume with the same model
and noise arguments:

```bash
python train.py --data-root ../Dataset/DIV2K_train_HR \
  --resume checkpoints/checkpoint_latest.pt --noise gaussian
```

The paper identifies its network only as a modified approximately 70M-parameter
U-Net, without publishing the exact layer specification. The default is a
configurable DDPM-style time-conditioned U-Net; its actual parameter count is
printed at startup. Use `--base-channels`, `--channel-multipliers`, and
`--num-res-blocks` to fit the available GPU.

## Batch usage

Input may be one noisy grayscale image or a directory. Different image sizes
are padded and processed in real batches, then cropped back to their originals.

```bash
python usage.py --checkpoint checkpoints/model_final.pt \
  --input ../Dataset/test_noisy --output-dir outputs --batch-size 4
```

Generate several posterior samples and their mean (the paper averages 100):

```bash
python usage.py --checkpoint checkpoints/model_final.pt \
  --input ../Dataset/test_noisy --num-samples 100 --save-samples
```

For an end-to-end sanity check from clean images, add `--clean-input` and
optionally `--save-synthetic-noisy`. `--deterministic` uses reverse-transition
means instead of sampling.

## Tests and cluster

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_download_dataset.py' -v
sbatch SBATCH.sh
```

`SBATCH.sh` automatically resumes `checkpoint_latest.pt` after a time-limited
job. Keep each checkpoint with the noise type and level used to train it; the
inference command reads those values automatically.

## Files

- `parameters.py`: central model/noise/training configuration.
- `download_dataset.py`: one-time, resumable Google Drive dataset bootstrap.
- `dataset.py`: image discovery, random crops, augmentation, batched padding.
- `model.py`: time-conditioned U-Net.
- `diffusion.py`: paper forward processes, L2 loss, and reverse samplers.
- `checkpoint.py`: atomic local save, resume, and fast inference load.
- `train.py`: mixed-precision batched training.
- `usage.py`: batched image/directory denoising and posterior sampling.
- `tests/`: schedule, corruption, sampler, dataset, and checkpoint tests.
