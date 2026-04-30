#!/bin/bash
#SBATCH -A akr
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail

# Pass the yaml config as the first arg, e.g.
#   sbatch training/run.sh training/configs/ip_plus.yaml
#   sbatch training/run.sh training/configs/paper_baseline.yaml
CONFIG=${1:-training/configs/ip_plus.yaml}

scratch_dir=/ssd_scratch/akr
home_dir=/home2/akr

source $scratch_dir/envs/hdclip/bin/activate

ENV_ACCELERATE=$scratch_dir/envs/hdclip/bin/accelerate
cd $home_dir/HD-CLIP-Gen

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
