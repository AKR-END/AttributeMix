#!/bin/bash
# Run the TextSpan x IP-Adapter probe.
# Reuses the existing HD-CLIP-Gen env on /ssd_scratch.
set -euo pipefail

cd "$(dirname "$0")/../.."   # cd to repo root

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python

export HF_HOME=/ssd_scratch/eshaansharma/cache/hf
export HF_HUB_CACHE=/ssd_scratch/eshaansharma/cache/hf/hub
export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$ENV_PY" experiments/textspan_probe/run.py \
    --data_dir data \
    --output_dir experiments/textspan_probe/out \
    --top_k 5 \
    --steps 30 \
    --guidance 7.5 \
    --seed 0 \
    "$@"
