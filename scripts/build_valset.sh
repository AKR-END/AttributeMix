#!/bin/bash
#SBATCH -A research
#SBATCH -J m2_valset
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:0
#SBATCH --nodelist=gnode087
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/ssd_scratch/eshaansharma/logs/valset_%j.out
#SBATCH --error=/ssd_scratch/eshaansharma/logs/valset_%j.err
set -euo pipefail

# Builds /ssd_scratch/eshaansharma/valset/valset.json from the 5 held-out
# shards. CPU-only (mmap scan of shards + JSON write); takes well under
# a minute. Pinned to gnode087 because it reads the local /ssd_scratch.
#
# Usage:
#     sbatch scripts/build_valset.sh
# Or run inline (does not need slurm):
#     bash scripts/build_valset.sh

source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python

cd /home2/eshaan.sharma/HD-CLIP-Gen

mkdir -p /ssd_scratch/eshaansharma/valset

"$ENV_PY" scripts/build_valset.py \
    --features_dir /ssd_scratch/akr/features \
    --captions /ssd_scratch/akr/features/captions.json \
    --shards \
        shard_00_00148.pt \
        shard_00_00149.pt \
        shard_00_00150.pt \
        shard_00_00151.pt \
        shard_00_00152.pt \
    --out /ssd_scratch/eshaansharma/valset/valset.json \
    --num_matched 12 \
    --num_cross 8 \
    --num_distractor 8 \
    --seed 42

echo "valset.json:"
ls -lh /ssd_scratch/eshaansharma/valset/valset.json
