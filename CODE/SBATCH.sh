#!/bin/bash
#SBATCH --job-name=gen-denoise
#SBATCH --output=RESULTS/train_%j.out
#SBATCH --error=RESULTS/train_%j.err
#SBATCH --partition=Main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=24:00:00

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
mkdir -p "$SCRIPT_DIR/RESULTS" "$SCRIPT_DIR/checkpoints"
cd "$SCRIPT_DIR"

source "$PROJECT_ROOT/py_env/bin/activate"

echo "Job ID: $SLURM_JOB_ID"
python -u download_dataset.py --project-root "$PROJECT_ROOT"

echo "Starting Gaussian generative denoising training"
RESUME_ARGS=()
if [[ -f "$SCRIPT_DIR/checkpoints/checkpoint_latest.pt" ]]; then
  RESUME_ARGS=(--resume "$SCRIPT_DIR/checkpoints/checkpoint_latest.pt")
  echo "Resuming from checkpoint_latest.pt"
fi

python -u train.py \
  --data-root "$PROJECT_ROOT/Dataset/DIV2K_train_HR" \
  --noise gaussian \
  --gaussian-sigma 25 \
  --diffusion-steps 20 \
  --batch-size 32 \
  --num-workers 4 \
  --checkpoint-dir "$SCRIPT_DIR/checkpoints" \
  "${RESUME_ARGS[@]}"
