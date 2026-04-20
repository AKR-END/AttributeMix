#!/bin/bash
#SBATCH -A akr
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:00:00
#SBATCH --mail-type=END
set -euo pipefail

source /ssd_scratch/akr/envs/hdclip/bin/activate
export NO_ALBUMENTATIONS_UPDATE=1
export TRANSFORMERS_VERBOSITY=error
export WANDB_MODE=disabled

cd /home2/akr/HD-CLIP-Gen

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
else
    NUM_GPUS=$(nvidia-smi -L | wc -l)
fi
echo "Detected $NUM_GPUS GPUs"

if [ "$NUM_GPUS" -eq 1 ]; then
    python scripts/extract_features.py --config configs/default.yaml
else
    torchrun --nproc_per_node "$NUM_GPUS" scripts/extract_features.py --config configs/default.yaml
fi
