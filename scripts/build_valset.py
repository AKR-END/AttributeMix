"""
Build a fixed validation anchor set from held-out shards.

Held-out shards are excluded from training in `configs/train_m2_v2.yaml`,
so any v2 checkpoint has truly never seen these (shard, idx) pairs.

Output is `valset.json` with a list of anchors. Each anchor records:
    id, type, shard, idx, key, caption [, caption_source_key | caption_real]

Types:
  - matched     : caption is the row's actual LAION caption (honest case)
  - cross       : caption from a DIFFERENT held-out row (conditioning conflict)
  - distractor  : caption from a hard-coded list of strong unrelated prompts

The build is deterministic given `--seed`, so re-running produces identical
anchors and per-checkpoint eval grids stay comparable across runs.

Usage:
    python scripts/build_valset.py \
        --features_dir /ssd_scratch/akr/features \
        --captions /ssd_scratch/akr/features/captions.json \
        --shards shard_00_00148.pt shard_00_00149.pt shard_00_00150.pt \
                 shard_00_00151.pt shard_00_00152.pt \
        --out /ssd_scratch/eshaansharma/valset/valset.json \
        --num_matched 12 --num_cross 8 --num_distractor 8 --seed 42
"""

import argparse
import json
import random
from pathlib import Path

import torch


DISTRACTOR_CAPTIONS = [
    "a grilled salmon dish on a wooden table",
    "a vintage red sports car on a city street at night",
    "a snowy mountain peak at sunrise",
    "a black labrador puppy playing in autumn leaves",
    "a glass of orange juice next to a croissant",
    "a wide-angle desert landscape with cactus silhouettes",
    "a close-up portrait of an elderly man with a white beard",
    "a wooden sailboat on calm turquoise water",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--shards", nargs="+", required=True,
                   help="basenames of held-out shards")
    p.add_argument("--out", required=True)
    p.add_argument("--num_matched", type=int, default=12)
    p.add_argument("--num_cross", type=int, default=8)
    p.add_argument("--num_distractor", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    features_dir = Path(args.features_dir)
    captions_map = json.load(open(args.captions))

    pool = []
    for sname in args.shards:
        path = features_dir / sname
        shard = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        keys = shard.get("keys")
        if keys is None:
            raise KeyError(f"{path} has no 'keys' field; cannot match captions")
        for i in range(len(keys)):
            cap = captions_map.get(keys[i], "")
            if cap:
                pool.append({"shard": str(path), "idx": i, "key": keys[i], "caption": cap})
        del shard
    print(f"Pool: {len(pool):,} captioned rows across {len(args.shards)} held-out shards")

    rng.shuffle(pool)
    anchors = []

    matched_pool = pool[: args.num_matched]
    for j, r in enumerate(matched_pool):
        anchors.append({
            "id": f"matched_{j:02d}", "type": "matched",
            "shard": r["shard"], "idx": r["idx"], "key": r["key"],
            "caption": r["caption"],
        })

    remaining = pool[args.num_matched:]
    for j in range(args.num_cross):
        if len(remaining) < 2 * (j + 1):
            break
        a = remaining[2 * j]
        b = remaining[2 * j + 1]
        anchors.append({
            "id": f"cross_{j:02d}", "type": "cross",
            "shard": a["shard"], "idx": a["idx"], "key": a["key"],
            "caption": b["caption"],
            "caption_source_key": b["key"],
        })

    distractor_pool = pool[args.num_matched + 2 * args.num_cross:]
    for j in range(min(args.num_distractor, len(distractor_pool))):
        r = distractor_pool[j]
        anchors.append({
            "id": f"distractor_{j:02d}", "type": "distractor",
            "shard": r["shard"], "idx": r["idx"], "key": r["key"],
            "caption": DISTRACTOR_CAPTIONS[j % len(DISTRACTOR_CAPTIONS)],
            "caption_real": r["caption"],
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "seed": args.seed, "shards": args.shards, "anchors": anchors,
    }, indent=2))
    print(f"Wrote {len(anchors)} anchors to {out}")
    for a in anchors:
        print(f"  [{a['type']:11s}] {a['id']}  key={a['key']}  cap={a['caption'][:60]!r}")


if __name__ == "__main__":
    main()
