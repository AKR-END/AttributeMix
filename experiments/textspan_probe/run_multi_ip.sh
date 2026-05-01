#!/bin/bash
#SBATCH -A research
#SBATCH -J textspan_multi_ip
#SBATCH -p u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gnode087
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=06:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/ssd_scratch/eshaansharma/logs/textspan_multi_ip_%j.out
#SBATCH --error=/ssd_scratch/eshaansharma/logs/textspan_multi_ip_%j.err
set -euo pipefail

# ------------------------------------------------------------------
# Multi-IP-Adapter probe: 3 pretrained IP-Adapter copies side by side,
# one per property (shape, color, lighting). Each receives its own
# paper-faithful TextSpan-projected CLIP embed; the SD UNet's cross-attn
# sums their contributions, so properties compose additively in a single
# image (instead of being mutually exclusive across grid columns).
#
# Per row: cond | text only | full | shape | color | lighting | mixed.
#
# Reuses the K=3 fit produced by run_overnight.sh — runs probing if the
# fit file isn't there yet.
# ------------------------------------------------------------------

source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python

cd /home2/eshaan.sharma/HD-CLIP-Gen

export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE=disabled

FIT_PATH="experiments/textspan_probe/fits/textspan_vit_h_K3.json"
OUT_DIR="experiments/textspan_probe/out_multi_ip_curated_scale05_mix025"

echo "Host:   $(hostname)"
echo "Job:    ${SLURM_JOB_ID:-interactive}"
echo "GPUs:   $(nvidia-smi -L | wc -l) visible"
nvidia-smi -L

if [ ! -f "$FIT_PATH" ]; then
    echo "============================================================"
    echo "Stage 0 / 2: K=3 TextSpan probing (no existing fit)"
    echo "============================================================"
    "$ENV_PY" feature_extract/probe_only.py \
        --config feature_extract/vit_h_probe.yaml \
        --output "$FIT_PATH" \
        --disable-paper-anchors
fi

echo
echo "============================================================"
echo "Multi-IP visualization (3 IP-Adapter instances)"
echo "============================================================"

"$ENV_PY" experiments/textspan_probe/run_multi_ip.py \
    --data_dir data \
    --images_dir data/images_K3 \
    --output_dir "$OUT_DIR" \
    --textspan_fit "$FIT_PATH" \
    --cap_per_property 8 \
    --steps 30 \
    --guidance 7.5 \
    --ip_scale 0.5 \
    --mix_scale 0.25 \
    --seed 0
    # mixed column: 3 IPs each at 0.25 (total ~0.75 cross-attn scale)

echo
echo "Done. Outputs:"
echo "  Fit:       $FIT_PATH"
echo "  Panels:    $OUT_DIR/by_prompt/"
echo "  Head log:  $OUT_DIR/selected_heads.txt"
