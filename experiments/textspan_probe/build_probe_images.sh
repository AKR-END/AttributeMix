#!/bin/bash
# Build the curated K=3 conditioning image set by downloading from
# Wikimedia Commons. Pure HTTP + PIL — no GPU, no model load. Run this
# from a login node, no sbatch needed:
#
#     bash experiments/textspan_probe/build_probe_images.sh
#
set -euo pipefail

source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python
cd /home2/eshaan.sharma/HD-CLIP-Gen

"$ENV_PY" experiments/textspan_probe/build_probe_images.py \
    --source_images_dir data/images \
    --output_dir data/images_K3
