#!/bin/bash
# Run eval_checkpoint.py against every checkpoint-N (N % 2500 == 0) that
# doesn't yet have an eval/checkpoint-N/grid.png. Safe to re-run — skips
# work that's already done.
#
# Usage:
#     bash scripts/eval_sweep.sh \
#         /ssd_scratch/akr/features/shard_00_00000.pt \
#         3 \
#         "a close-up of a textured red ceramic bowl on wooden table"
#
# Args: <shard.pt> <idx> <caption>
set -euo pipefail

SHARD="${1:-/ssd_scratch/akr/features/shard_00_00000.pt}"
IDX="${2:-0}"
CAPTION="${3:-a scenic landscape photograph}"

ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python
CKPT_ROOT=/ssd_scratch/eshaansharma/checkpoints/m2
EVAL_ROOT=/ssd_scratch/eshaansharma/eval
SYMLINK="$EVAL_ROOT/latest_grid.png"

cd /home2/eshaan.sharma/HD-CLIP-Gen

mkdir -p "$EVAL_ROOT"

shopt -s nullglob
for ckpt_dir in "$CKPT_ROOT"/checkpoint-*; do
    step=$(basename "$ckpt_dir" | sed 's/checkpoint-//')
    # only eval multiples of 2500
    if (( step % 2500 != 0 )); then continue; fi

    adapter="$ckpt_dir/adapter.pt"
    [ -f "$adapter" ] || { echo "skip $ckpt_dir (no adapter.pt)"; continue; }

    out="$EVAL_ROOT/checkpoint-$step"
    if [ -f "$out/grid.png" ]; then
        echo "skip checkpoint-$step (already evaluated)"
        continue
    fi

    echo "=== eval checkpoint-$step ==="
    "$ENV_PY" scripts/eval_checkpoint.py \
        --checkpoint "$adapter" \
        --shard "$SHARD" \
        --idx "$IDX" \
        --caption "$CAPTION" \
        --out_dir "$out" \
        --symlink "$SYMLINK"
done

echo "All done. Latest: $SYMLINK"
