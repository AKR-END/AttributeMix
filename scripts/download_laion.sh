#!/bin/bash
#SBATCH -A akr
#SBATCH -n 8
#SBATCH --mem-per-cpu=5G
#SBATCH --time=00:00:00
#SBATCH --mail-type=END
set -euo pipefail

source /ssd_scratch/akr/envs/hdclip/bin/activate
export NO_ALBUMENTATIONS_UPDATE=1

DATA_DIR="/ssd_scratch/akr/data/laion-aesthetics"
METADATA_DIR="/ssd_scratch/akr/data/laion-metadata/laion-aesthetics-v2-5plus"
NUM_PROCESSES=4
IMAGE_SIZE=224
ENCODE_FORMAT="jpg"

mkdir -p "$DATA_DIR" "$METADATA_DIR"

echo "=== Step 1: Download metadata (parquet files) ==="
echo "LAION-Aesthetics v2 5+ metadata from HuggingFace..."

# Download parquet files directly via huggingface_hub (no full dataset load)
PARQUET_COUNT=$(find "$METADATA_DIR" -name "*.parquet" 2>/dev/null | wc -l)
if [ "$PARQUET_COUNT" -eq 0 ]; then
    python -c "
from huggingface_hub import snapshot_download
import os

save_dir = '$METADATA_DIR'
snapshot_download(
    repo_id='laion/laion2B-en-aesthetic',
    repo_type='dataset',
    local_dir=save_dir,
    allow_patterns='*.parquet',
)
parquets = [f for f in os.listdir(save_dir) if f.endswith('.parquet')]
print(f'Downloaded {len(parquets)} parquet files to {save_dir}')
"
    echo "Metadata download complete."
else
    echo "Found $PARQUET_COUNT parquet files, skipping download."
fi

echo ""
echo "=== Step 2: Download images using img2dataset ==="

# Disable wandb
export WANDB_MODE=disabled

img2dataset \
    --url_list "$METADATA_DIR" \
    --input_format "parquet" \
    --url_col "URL" \
    --caption_col "TEXT" \
    --output_format "webdataset" \
    --output_folder "$DATA_DIR" \
    --processes_count "$NUM_PROCESSES" \
    --thread_count 16 \
    --image_size "$IMAGE_SIZE" \
    --resize_mode "center_crop" \
    --encode_format "$ENCODE_FORMAT" \
    --encode_quality 95 \
    --save_additional_columns '["aesthetic"]' \
    --number_sample_per_shard 10000 \
    --incremental_mode "incremental" \
    --distributor "multiprocessing"

echo ""
echo "=== Download complete ==="
echo "Data saved to: $DATA_DIR"
echo "Shard count: $(find $DATA_DIR -name '*.tar' 2>/dev/null | wc -l)"
