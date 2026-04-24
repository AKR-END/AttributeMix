#!/bin/bash
#SBATCH -A research
#SBATCH -J m2_train
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --nodelist=gnode087
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/ssd_scratch/eshaansharma/logs/m2_train_%j.out
#SBATCH --error=/ssd_scratch/eshaansharma/logs/m2_train_%j.err
set -euo pipefail

# ------------------------------------------------------------------
# Env
# ------------------------------------------------------------------
source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python
ENV_ACCELERATE=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/accelerate

cd /home2/eshaan.sharma/HD-CLIP-Gen

export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Deadlock guards we've already needed once; keep them on
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

# ------------------------------------------------------------------
# Sanity
# ------------------------------------------------------------------
echo "Host:   $(hostname)"
echo "Job:    $SLURM_JOB_ID"
echo "CPUs:   $SLURM_NTASKS (requested 36)"
echo "GPUs:   $(nvidia-smi -L | wc -l) visible"
nvidia-smi -L

# ------------------------------------------------------------------
# Launch: 4 ranks, fp16, multi-GPU
# ------------------------------------------------------------------
"$ENV_ACCELERATE" launch \
    --num_processes 4 \
    --mixed_precision fp16 \
    --multi_gpu \
    scripts/train_m2.py --config configs/train_m2.yaml
