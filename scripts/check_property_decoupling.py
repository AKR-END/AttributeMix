"""
Diagnostic: how decoupled are M1's per-property feature maps?

Loads N samples from the feature shards (CPU only) and reports:
  1. Within-sample pairwise cosine similarity between properties
     (high values  -> heads not decoupled; the property maps are coupled at
      the source, no amount of M2 surgery will fix coupling downstream).
  2. Cross-sample similarity per property (sanity check: maps SHOULD differ
     across different images, otherwise the property collapsed to a constant).
  3. Per-property norms (sanity: similar magnitudes across properties).

If shards include the CLS token (shape (257, 768) with index 0 = CLS), the
patch-token analysis above is run on indices [1:], and an independent
CLS-only analysis is reported separately. CLS encodes whole-image summary,
patches encode local content; coupling/collapse can look very different
between the two streams.

Run on a login node — no GPU needed, finishes in seconds.

Usage:
    python scripts/check_property_decoupling.py \
        --features-dir /ssd_scratch/akr/features \
        --num-samples 64 --max-shards 2
"""

import argparse
import itertools
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.m2.dataset import PropertyShardDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", type=str, required=True)
    p.add_argument("--num-samples", type=int, default=64)
    p.add_argument("--max-shards", type=int, default=2,
                   help="Limit shards loaded so init stays fast.")
    p.add_argument("--property-names", nargs="+", default=None,
                   help="Property keys to inspect. If omitted, auto-detected "
                        "from the first shard (any 3-D tensor that's not "
                        "'latents').")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def autodetect_property_names(features_dir: str) -> list:
    """Peek the first shard and return all keys whose value is a 3-D tensor
    (the property-feature layout). Skips 'latents' explicitly."""
    paths = sorted(Path(features_dir).glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No shards under {features_dir}")
    peek = torch.load(str(paths[0]), map_location="cpu",
                      weights_only=False, mmap=True)
    props = []
    keys_seen = list(peek.keys())
    for k, v in peek.items():
        if k == "latents":
            continue
        if isinstance(v, torch.Tensor) and v.dim() == 3:
            props.append(k)
    del peek
    if not props:
        raise RuntimeError(
            f"No property-shaped tensors found in {paths[0].name}; "
            f"keys = {keys_seen}"
        )
    return props


def flat_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two tensors after flattening to 1-D."""
    return F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1), dim=1).item()


def per_token_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean cosine similarity between corresponding tokens.
    a, b: (S, 768)."""
    return F.cosine_similarity(a, b, dim=-1).mean().item()


def vector_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two 1-D vectors."""
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=1).item()


def stats(xs):
    t = torch.tensor(xs, dtype=torch.float32)
    return t.mean().item(), t.std().item()


def split_cls(t: torch.Tensor):
    """If t is (257, 768), return (cls=(768,), patches=(256, 768)).
    If t is (256, 768) or any other size != 257 in dim 0, return (None, t)."""
    if t.dim() == 2 and t.shape[0] == 257:
        return t[0], t[1:]
    return None, t


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    property_names = args.property_names or autodetect_property_names(args.features_dir)
    print(f"properties (from shard / CLI): {property_names}")

    dataset = PropertyShardDataset(
        features_dir=args.features_dir,
        property_names=property_names,
        max_shards=args.max_shards,
        cache_size=1,
        require_latents=False,
        require_keys=False,
    )
    print(f"dataset size (subset): {len(dataset):,}")
    n = min(args.num_samples, len(dataset))
    idxs = torch.randperm(len(dataset))[:n].tolist()
    # Sort by shard path so each shard loads exactly once even at
    # cache_size=1 (random access across shards would otherwise thrash the
    # LRU and reload multi-GB shards hundreds of times).
    idxs.sort(key=lambda i: dataset.index[i][0])

    samples = [dataset[i] for i in idxs]
    props = list(samples[0]["prop_feats"].keys())
    print(f"properties: {props}")
    print(f"sampled {n} items")

    # Split each sample into (cls_feats, patch_feats). cls_feats is None if
    # shards don't carry a CLS token (legacy 256-token features).
    cls_feats = []   # list[dict[prop -> (768,)]]
    patch_feats = [] # list[dict[prop -> (256, 768)]] (or whatever S is)
    for s in samples:
        cls_d, patch_d = {}, {}
        for p in props:
            c, pat = split_cls(s["prop_feats"][p])
            if c is not None:
                cls_d[p] = c
            patch_d[p] = pat
        cls_feats.append(cls_d if cls_d else None)
        patch_feats.append(patch_d)

    has_cls = cls_feats[0] is not None
    seq_len = patch_feats[0][props[0]].shape[0]
    if has_cls:
        print(f"detected CLS+patch features: CLS=(768,), patches=({seq_len}, 768)")
    else:
        print(f"no CLS token detected; analyzing patch tokens only ({seq_len}, 768)")
    print()

    # Reusable cross-sample pair list (same pairs reused for patch and CLS).
    rng = torch.Generator().manual_seed(args.seed + 1)
    pair_count = min(1000, n * (n - 1) // 2)
    pairs = []
    while len(pairs) < pair_count:
        i, j = torch.randint(0, n, (2,), generator=rng).tolist()
        if i != j:
            pairs.append((i, j))

    header = "PATCH TOKENS" if has_cls else "ALL TOKENS"
    print("#" * 64)
    print(f"# {header}")
    print("#" * 64)

    # ------------------------------------------------------------------
    # 1. Within-sample pairwise property similarity (patch tokens)
    # ------------------------------------------------------------------
    print("=" * 64)
    print("1. WITHIN-SAMPLE pairwise similarity (per image, averaged over images)")
    print("   Low (~0.0-0.3) = decoupled.  High (>0.7) = coupled at source.")
    print("=" * 64)
    print(f"{'pair':<22}  {'flat cos':>14}  {'per-token cos':>16}")
    print("-" * 64)
    for p1, p2 in itertools.combinations(props, 2):
        flat_vals, tok_vals = [], []
        for s in patch_feats:
            a, b = s[p1], s[p2]
            flat_vals.append(flat_cosine(a, b))
            tok_vals.append(per_token_cosine(a, b))
        f_mean, f_std = stats(flat_vals)
        t_mean, t_std = stats(tok_vals)
        print(f"{p1:>10} vs {p2:<8}  {f_mean:>+6.3f} +/- {f_std:.3f}  "
              f"{t_mean:>+6.3f} +/- {t_std:.3f}")

    # ------------------------------------------------------------------
    # 2. Cross-sample similarity per property (patch tokens)
    # ------------------------------------------------------------------
    print()
    print("=" * 64)
    print("2. CROSS-SAMPLE same-property similarity (random pairs of images)")
    print("   If close to within-sample number above, the property is")
    print("   essentially constant across images (collapsed).")
    print("=" * 64)
    print(f"{'property':<10}  {'flat cos':>14}  {'per-token cos':>16}")
    print("-" * 64)
    for p in props:
        flat_vals, tok_vals = [], []
        for i, j in pairs:
            a, b = patch_feats[i][p], patch_feats[j][p]
            flat_vals.append(flat_cosine(a, b))
            tok_vals.append(per_token_cosine(a, b))
        f_mean, f_std = stats(flat_vals)
        t_mean, t_std = stats(tok_vals)
        print(f"{p:<10}  {f_mean:>+6.3f} +/- {f_std:.3f}  "
              f"{t_mean:>+6.3f} +/- {t_std:.3f}")

    # ------------------------------------------------------------------
    # 3. Per-property norms (patch tokens)
    # ------------------------------------------------------------------
    print()
    print("=" * 64)
    print("3. Per-property L2 norms (sanity: similar order of magnitude)")
    print("=" * 64)
    print(f"{'property':<10}  {'mean ||x||':>14}  {'std':>10}")
    print("-" * 64)
    for p in props:
        norms = [s[p].norm().item() for s in patch_feats]
        m, sd = stats(norms)
        print(f"{p:<10}  {m:>14.3f}  {sd:>10.3f}")

    # ------------------------------------------------------------------
    # CLS-only analysis (independent)
    # ------------------------------------------------------------------
    if has_cls:
        print()
        print("#" * 64)
        print("# CLS TOKEN ONLY  (index 0; whole-image summary, single 768-d vector)")
        print("#" * 64)

        print("=" * 64)
        print("C1. WITHIN-SAMPLE pairwise CLS similarity")
        print("    Same metric as block 1 but on the single 768-d CLS vector.")
        print("=" * 64)
        print(f"{'pair':<22}  {'cos':>14}")
        print("-" * 40)
        for p1, p2 in itertools.combinations(props, 2):
            vals = [vector_cosine(s[p1], s[p2]) for s in cls_feats]
            m, sd = stats(vals)
            print(f"{p1:>10} vs {p2:<8}  {m:>+6.3f} +/- {sd:.3f}")

        print()
        print("=" * 64)
        print("C2. CROSS-SAMPLE same-property CLS similarity")
        print("    High value -> CLS for that property barely changes across images.")
        print("=" * 64)
        print(f"{'property':<10}  {'cos':>14}")
        print("-" * 40)
        for p in props:
            vals = [vector_cosine(cls_feats[i][p], cls_feats[j][p]) for i, j in pairs]
            m, sd = stats(vals)
            print(f"{p:<10}  {m:>+6.3f} +/- {sd:.3f}")

        print()
        print("=" * 64)
        print("C3. Per-property CLS L2 norms")
        print("=" * 64)
        print(f"{'property':<10}  {'mean ||x||':>14}  {'std':>10}")
        print("-" * 40)
        for p in props:
            norms = [s[p].norm().item() for s in cls_feats]
            m, sd = stats(norms)
            print(f"{p:<10}  {m:>14.3f}  {sd:>10.3f}")

    print()
    print("Interpretation:")
    print("  - Block 1 high (>0.7) and block 2 also high  -> properties collapsed.")
    print("  - Block 1 high (>0.7) but block 2 lower      -> properties differ per")
    print("    image but share heavy common structure (e.g. CLIP global bias). Could")
    print("    still hurt M2 decoupling. Try centering: subtract per-property mean.")
    print("  - Block 1 low (<0.3)                         -> M1 decoupling looks OK;")
    print("    M2 head collapse is downstream (init symmetry / dropout / loss).")
    if has_cls:
        print("  - CLS and patch streams can disagree: CLS often shows much higher")
        print("    cross-sample similarity (it summarizes global statistics shared")
        print("    across images), while patches retain spatial variation. Treat the")
        print("    two analyses as separate signals; centering decisions should be")
        print("    made per-stream (per-property mean for CLS, per-property mean")
        print("    over (S, 768) for patches).")


if __name__ == "__main__":
    main()
