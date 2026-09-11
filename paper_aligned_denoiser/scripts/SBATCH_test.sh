#!/bin/bash
#SBATCH --job-name=test                         # job name
#SBATCH --output=RESULTS/log_%j.txt              # print placement
#SBATCH --error=RESULTS/log_error_%j.txt         # error log
#SBATCH --partition=lovelace                         # Partizione GPU
#SBATCH --nodes=1                                # 1 Nodo
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1                             # 1 GPU
#SBATCH --cpus-per-task=4                        # 4 CPU (per il num_workers=4)
#SBATCH --mem=32G                                # Memoria RAM
#SBATCH --time=00:20:00                          # Tempo limite


echo "Job ID: $SLURM_JOB_ID"
echo "Processing Batch: $BATCH_NUM"

source ../../projenv/bin/activate
# pip install -r ../requirements.txt
# pip install fiftyone

# module load python/3.10
echo "Starting"
# python -u download_coco.py
python -u inference.py --checkpoint checkpoints/val_best.pt --input data/Dataset/000000048825.jpg --output-dir TEST --deterministic
python -u inference.py --checkpoint checkpoints/val_best.pt --input data/Dataset/000000019375.jpg --output-dir TEST --deterministic
python -u inference.py --checkpoint checkpoints/val_best.pt --input data/Dataset/000000029712.jpg --output-dir TEST --deterministic
python -u inference.py --checkpoint checkpoints/val_best.pt --input data/Dataset/000000075234.jpg --output-dir TEST --deterministic
python -u inference.py --checkpoint checkpoints/val_best.pt --input data/Dataset/000000081886.jpg --output-dir TEST --deterministic

