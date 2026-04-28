#!/bin/bash
#SBATCH -A research
#SBATCH -J m2_v3
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --nodelist=gnode087
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/ssd_scratch/eshaansharma/logs/v3_%j.out
#SBATCH --error=/ssd_scratch/eshaansharma/logs/v3_%j.err
set -euo pipefail

# Pass the yaml config as the first arg, e.g.
#   sbatch training/run.sh training/configs/ip_plus.yaml
#   sbatch training/run.sh training/configs/paper_baseline.yaml
CONFIG=${1:-training/configs/ip_plus.yaml}

source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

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
    training/train.py --config "$CONFIG"
