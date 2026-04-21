#!/usr/bin/env bash
# Redirect all heavy caches / env dirs to /ssd_scratch/eshaansharma/
# so the home partition does not fill up. Source this before every
# conda / pip / accelerate / training session:
#
#     source scripts/setup_env.sh
#
# Add this line to your ~/.bashrc once you are happy with it.

set -e

SSD_ROOT="/ssd_scratch/eshaansharma"
mkdir -p \
    "${SSD_ROOT}/cache/pip" \
    "${SSD_ROOT}/cache/hf" \
    "${SSD_ROOT}/cache/hf/transformers" \
    "${SSD_ROOT}/cache/hf/datasets" \
    "${SSD_ROOT}/cache/torch" \
    "${SSD_ROOT}/cache/torch_extensions" \
    "${SSD_ROOT}/conda_envs" \
    "${SSD_ROOT}/conda_pkgs" \
    "${SSD_ROOT}/checkpoints" \
    "${SSD_ROOT}/checkpoints/m2" \
    "${SSD_ROOT}/logs" \
    "${SSD_ROOT}/wandb" \
    "${SSD_ROOT}/tmp"

# pip
export PIP_CACHE_DIR="${SSD_ROOT}/cache/pip"

# HuggingFace Hub + transformers + datasets + diffusers all consult HF_HOME
export HF_HOME="${SSD_ROOT}/cache/hf"
export TRANSFORMERS_CACHE="${SSD_ROOT}/cache/hf/transformers"
export HF_DATASETS_CACHE="${SSD_ROOT}/cache/hf/datasets"

# PyTorch hub + JIT extension builds
export TORCH_HOME="${SSD_ROOT}/cache/torch"
export TORCH_EXTENSIONS_DIR="${SSD_ROOT}/cache/torch_extensions"

# Conda envs + pkg cache (put these into ~/.condarc manually if you prefer)
export CONDA_ENVS_PATH="${SSD_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${SSD_ROOT}/conda_pkgs"

# wandb
export WANDB_DIR="${SSD_ROOT}/wandb"
export WANDB_CACHE_DIR="${SSD_ROOT}/cache/wandb"

# Temp
export TMPDIR="${SSD_ROOT}/tmp"

echo "HD-CLIP-Gen env redirected to ${SSD_ROOT}"
echo "  PIP_CACHE_DIR=${PIP_CACHE_DIR}"
echo "  HF_HOME=${HF_HOME}"
echo "  TORCH_HOME=${TORCH_HOME}"
echo "  CONDA_ENVS_PATH=${CONDA_ENVS_PATH}"
echo "  WANDB_DIR=${WANDB_DIR}"
