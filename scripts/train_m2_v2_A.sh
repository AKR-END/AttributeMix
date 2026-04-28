#!/bin/bash
#SBATCH -A research
#SBATCH -J m2_v2A_mask
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --nodelist=gnode087
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/ssd_scratch/eshaansharma/logs/m2_v2A_mask_%j.out
#SBATCH --error=/ssd_scratch/eshaansharma/logs/m2_v2A_mask_%j.err
set -euo pipefail

# ------------------------------------------------------------------
# v2 preset A — uniform-over-subsets CFG dropout, mask-based.
#
# This run uses the new mask-based dropout: cfg_dropout_ produces
# per-(sample, property) bool masks that HDIPAdapter applies to the
# RESAMPLER OUTPUT (not the input). Dropped samples contribute literal
# zero K/V to cross-attn — no bias/LayerNorm-driven null-token leak,
# and zero gradient flows through the dropped property's resampler /
# K/V projections from those samples.
#
# Subset distribution (from configs/train_m2_v2_A.yaml):
#   all_on  0.0625   single  0.25   double  0.375   triple  0.25   all_off  0.0625
# ≡ uniform over the 16 binary kept/dropped subsets.
#
# Submit with:
#     sbatch scripts/train_m2_v2_A.sh
# ------------------------------------------------------------------

CONFIG=configs/train_m2_v2_A.yaml

source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python
ENV_ACCELERATE=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/accelerate

cd /home2/eshaan.sharma/HD-CLIP-Gen

export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

echo "Host:   $(hostname)"
echo "Job:    $SLURM_JOB_ID"
echo "Config: $CONFIG"
echo "CPUs:   $SLURM_CPUS_PER_TASK"
echo "GPUs:   $(nvidia-smi -L | wc -l) visible"
nvidia-smi -L

"$ENV_ACCELERATE" launch \
    --num_processes 4 \
    --mixed_precision fp16 \
    --multi_gpu \
    scripts/train_m2.py --config "$CONFIG"
