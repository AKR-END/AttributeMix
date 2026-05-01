#!/bin/bash
#SBATCH -A akr
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:00:00
#SBATCH --mail-type=END
set -euo pipefail

# Paper-faithful (Gandelsman et al. 2024) feature extraction.
# Produces per-property shards of shape (N, 257, 768) using c_{i,l,h}
# projected onto Table-2-anchored head text bases.
#
# Usage:
#   sbatch feature_extract/run.sh                      # 1 GPU
#   bash   feature_extract/run.sh                      # interactive
#   NUM_GPUS=4 bash feature_extract/run.sh             # multi-GPU
#   CONFIG=feature_extract/default.yaml bash feature_extract/run.sh

source /ssd_scratch/akr/envs/hdclip/bin/activate
export NO_ALBUMENTATIONS_UPDATE=1
export TRANSFORMERS_VERBOSITY=error
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /home2/akr/HD-CLIP-Gen

CONFIG="${CONFIG:-feature_extract/default.yaml}"
SHARD_SIZE="${SHARD_SIZE:-1000}"

python feature_extract/extract_features.py --config "$CONFIG" --shard-size "$SHARD_SIZE" --start-shard 151 --num-shards 2 --skip-probing

