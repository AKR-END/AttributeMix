#!/bin/bash
# Run scripts/eval_valset.py against every v2-<TAG> checkpoint that doesn't
# yet have a populated eval directory. Idempotent — safe to re-run.
#
# Usage:
#     bash scripts/eval_valset_sweep.sh A      # default
#     bash scripts/eval_valset_sweep.sh B
#     bash scripts/eval_valset_sweep.sh C
set -euo pipefail

TAG=${1:-A}
ENV_PY=/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python
CKPT_ROOT=/ssd_scratch/eshaansharma/checkpoints/m2_v2_${TAG}
EVAL_ROOT=/ssd_scratch/eshaansharma/eval_v2_${TAG}
VALSET=/ssd_scratch/eshaansharma/valset/valset.json
SYMLINK=$EVAL_ROOT/latest

cd /home2/eshaan.sharma/HD-CLIP-Gen
mkdir -p "$EVAL_ROOT"

if [ ! -f "$VALSET" ]; then
    echo "valset.json not found at $VALSET — run scripts/build_valset.py first." >&2
    exit 1
fi

shopt -s nullglob
for ckpt_dir in "$CKPT_ROOT"/checkpoint-*; do
    step=$(basename "$ckpt_dir" | sed 's/checkpoint-//')
    if (( step % 2500 != 0 )); then continue; fi
    adapter="$ckpt_dir/adapter.pt"
    [ -f "$adapter" ] || { echo "skip $ckpt_dir (no adapter.pt)"; continue; }
    out="$EVAL_ROOT/checkpoint-$step"
    if [ -f "$out/index.png" ]; then
        echo "skip checkpoint-$step (already evaluated)"; continue
    fi
    echo "=== eval checkpoint-$step ==="
    "$ENV_PY" scripts/eval_valset.py \
        --checkpoint "$adapter" \
        --valset "$VALSET" \
        --out_dir "$out" \
        --symlink "$SYMLINK"
done

echo "All done. Latest: $SYMLINK"
