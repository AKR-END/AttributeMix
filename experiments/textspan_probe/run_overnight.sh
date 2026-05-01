#!/bin/bash
#SBATCH -A research
#SBATCH -J textspan_probe
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gnode087
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=06:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/ssd_scratch/eshaansharma/logs/textspan_probe_%j.out
#SBATCH --error=/ssd_scratch/eshaansharma/logs/textspan_probe_%j.err
set -euo pipefail

# ------------------------------------------------------------------
# Paper-faithful TextSpan probing on OpenCLIP ViT-H/14, then
# IP-Adapter visualization conditioned on the discovered head buckets.
#
# Stage 1  (~10-20 min)  feature_extract/probe_only.py — greedy
#                        text-direction selection per (layer, head)
#                        + semantic bucket assignment, saved as JSON.
# Stage 2  (~30-45 min)  experiments/textspan_probe/run.py — for each
#                        prompt, generate (text-only | full | color |
#                        texture | shape | scene) per conditioning
#                        image, lay out the panel.
#
# Submit with:
#     sbatch experiments/textspan_probe/run_overnight.sh
# ------------------------------------------------------------------

source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python

cd /home2/eshaan.sharma/HD-CLIP-Gen

export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE=disabled

FIT_PATH="experiments/textspan_probe/fits/textspan_vit_h_K3.json"
OUT_DIR="experiments/textspan_probe/out_K3_curated_scale05"

echo "Host:   $(hostname)"
echo "Job:    ${SLURM_JOB_ID:-interactive}"
echo "GPUs:   $(nvidia-smi -L | wc -l) visible"
nvidia-smi -L

echo
echo "============================================================"
echo "Stage 1 / 2: TextSpan probing on OpenCLIP ViT-H/14"
echo "============================================================"

if [ -f "$FIT_PATH" ]; then
    echo "Existing fit found at $FIT_PATH — skipping probing."
    echo "(Delete it to re-probe.)"
else
    "$ENV_PY" feature_extract/probe_only.py \
        --config feature_extract/vit_h_probe.yaml \
        --output "$FIT_PATH" \
        --disable-paper-anchors
fi

echo
echo "============================================================"
echo "Stage 2 / 2: IP-Adapter visualization"
echo "============================================================"

"$ENV_PY" experiments/textspan_probe/run.py \
    --data_dir data \
    --images_dir data/images_K3 \
    --output_dir "$OUT_DIR" \
    --textspan_fit "$FIT_PATH" \
    --cap_per_property 8 \
    --steps 30 \
    --guidance 7.5 \
    --ip_scale 0.5 \
    --seed 0

echo
echo "Done. Outputs:"
echo "  Fit:       $FIT_PATH"
echo "  Panels:    $OUT_DIR/by_prompt/"
echo "  Head log:  $OUT_DIR/selected_heads.txt"
