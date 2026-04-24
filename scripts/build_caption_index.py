"""
Build a {laion_key: caption} JSON index from LAION-Aesthetics tar shards.

Captions aren't stored in M1's feature shards — only LAION `__key__` is.
This one-shot script scans every tar at `data.raw_data_dir` once, pulls
only the `.txt` side-file of each sample (no image decode), and writes a
single JSON index that `PropertyShardDataset` joins against at load time.

Usage:

    python scripts/build_caption_index.py \
        --data-dir /ssd_scratch/akr/laion-aesthetics \
        --out /ssd_scratch/akr/features/captions.json

The JSON is small (~15-30 MB for 150K entries) and loads in under a second.
"""

import argparse
import json
from pathlib import Path

import webdataset as wds


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on samples (for quick tests)",
    )
    return p.parse_args()


def _extract(sample):
    caption = sample.get("txt", "")
    if isinstance(caption, bytes):
        caption = caption.decode("utf-8", errors="replace")
    key = sample.get("__key__", "")
    if isinstance(key, bytes):
        key = key.decode("utf-8", errors="replace")
    return {"key": key, "caption": caption}


def main():
    args = parse_args()

    tars = sorted(Path(args.data_dir).glob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"No .tar files in {args.data_dir}")
    print(f"Scanning {len(tars)} tar shards for captions...")

    dataset = (
        wds.WebDataset(
            [str(t) for t in tars],
            shardshuffle=False,
            resampled=False,
            handler=wds.warn_and_continue,
        )
        # decode only the .txt side-files; skip image decode for speed
        .decode(wds.autodecode.handle_extension("txt", lambda b: b.decode("utf-8", "replace")),
                handler=wds.warn_and_continue)
        .map(_extract, handler=wds.warn_and_continue)
    )

    index = {}
    n = 0
    for rec in dataset:
        if rec["key"]:
            index[rec["key"]] = rec["caption"]
        n += 1
        if n % 10000 == 0:
            print(f"  scanned {n:,} samples, unique keys {len(index):,}")
        if args.limit is not None and n >= args.limit:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)

    print(f"Wrote {len(index):,} caption entries to {out}")


if __name__ == "__main__":
    main()
