"""
PropertyShardDataset — streams M1's per-property feature shards from disk.

Current shard format (docs/M2_INPUT.md §1, as of commit 7c08c53):

    /ssd_scratch/akr/features/shard_<rank:02d>_<idx:05d>.pt
    -> {
        "shape":   Tensor(N, 256, 768)  fp16,
        "color":   Tensor(N, 256, 768)  fp16,
        "texture": Tensor(N, 256, 768)  fp16,
        "scene":   Tensor(N, 256, 768)  fp16,
        "latents": Tensor(N, 4, 64, 64) fp16,   # pre-scaled by 0.18215
        "keys":    list[str] length N,          # LAION __key__
    }

The dataset joins a separately-built caption index (key -> caption string),
since captions don't live in the feature shards. If no caption index is
provided, an empty caption is used (training still works; CFG drops text 5%).

Build the caption index once with `scripts/build_caption_index.py`.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset


PROPERTY_NAMES_DEFAULT = ("shape", "color", "texture", "scene")


class _LRUShardCache:
    def __init__(self, max_shards: int = 2):
        self.max_shards = max_shards
        self._data: Dict[str, dict] = {}
        self._order: List[str] = []

    def get(self, path: str) -> dict:
        if path in self._data:
            self._order.remove(path)
            self._order.append(path)
            return self._data[path]
        shard = torch.load(path, map_location="cpu", weights_only=False)
        self._data[path] = shard
        self._order.append(path)
        while len(self._order) > self.max_shards:
            evict = self._order.pop(0)
            del self._data[evict]
        return shard


_SHARD_COUNT_SIDECAR = "shard_counts.json"


def _peek_shard(path: str) -> dict:
    """mmap-load a shard so tensor bytes are paged in lazily; metadata
    (shapes, dict structure) is available immediately."""
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def load_caption_index(path: Optional[str]) -> Dict[str, str]:
    """Load a {laion_key: caption} dict from JSON. Returns {} if path is None
    or the file is missing (training falls back to empty captions)."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


class PropertyShardDataset(Dataset):
    """
    __getitem__ returns:
        {
          "prop_feats": {prop: Tensor(256, 768) float32},
          "vae_latent": Tensor(4, 64, 64) float32  (already * 0.18215),
          "caption":    str,
          "key":        str,
          "global_idx": int,
        }
    """

    def __init__(
        self,
        features_dir: str,
        property_names: Sequence[str] = PROPERTY_NAMES_DEFAULT,
        caption_index_path: Optional[str] = None,
        max_shards: Optional[int] = None,
        cache_size: int = 2,
        shard_pattern: str = "shard_*.pt",
        require_latents: bool = True,
        require_keys: bool = True,
        exclude_shards: Optional[Sequence[str]] = None,
    ):
        self.features_dir = Path(features_dir)
        self.property_names = list(property_names)
        self.captions = load_caption_index(caption_index_path)
        if caption_index_path and not self.captions:
            print(
                f"[PropertyShardDataset] WARNING: caption index {caption_index_path} "
                f"missing or empty — training will use empty captions."
            )

        shard_paths = sorted(str(p) for p in self.features_dir.glob(shard_pattern))
        if exclude_shards:
            # Match by basename, so callers can list e.g. ['shard_00_00148.pt', ...]
            excl = set(exclude_shards)
            shard_paths = [p for p in shard_paths if Path(p).name not in excl]
        if max_shards is not None:
            shard_paths = shard_paths[:max_shards]
        if len(shard_paths) == 0:
            raise FileNotFoundError(
                f"No shards matching {shard_pattern} under {self.features_dir}."
            )

        # Cached row counts per shard. Loads ~instantly on re-runs and
        # lets us skip touching the shard bodies at all during __init__.
        sidecar = self.features_dir / _SHARD_COUNT_SIDECAR
        counts: Dict[str, int] = {}
        if sidecar.exists():
            try:
                with open(sidecar, "r") as f:
                    counts = json.load(f)
            except (json.JSONDecodeError, OSError):
                counts = {}

        self.index: List[Tuple[str, int]] = []
        missing_latents = missing_keys = 0
        new_counts: Dict[str, int] = {}
        for path in shard_paths:
            rel = Path(path).name
            if rel in counts and not (require_latents or require_keys):
                # Sidecar hit AND we don't need to validate fields — skip peek.
                n = counts[rel]
            else:
                peek = _peek_shard(path)
                n = peek[self.property_names[0]].shape[0]
                if "latents" not in peek:
                    missing_latents += 1
                    if require_latents:
                        raise KeyError(
                            f"Shard {path} has no 'latents' field. "
                            f"Re-extract with updated scripts/extract_features.py "
                            f"or set require_latents=False."
                        )
                if "keys" not in peek:
                    missing_keys += 1
                    if require_keys:
                        raise KeyError(f"Shard {path} has no 'keys' field.")
                del peek
                new_counts[rel] = n
            for i in range(n):
                self.index.append((path, i))

        if missing_latents:
            print(f"[PropertyShardDataset] {missing_latents} shards missing latents")
        if missing_keys:
            print(f"[PropertyShardDataset] {missing_keys} shards missing keys")

        # Write (or update) the sidecar so future __init__ calls skip the peeks
        # entirely. Best-effort: racy multi-rank writes are harmless (same
        # content); read-only feature dirs (e.g. owned by M1) are tolerated.
        if new_counts:
            merged = {**counts, **new_counts}
            try:
                with open(sidecar, "w") as f:
                    json.dump(merged, f, indent=2, sort_keys=True)
            except (PermissionError, OSError):
                pass

        self._cache = _LRUShardCache(max_shards=cache_size)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict:
        path, li = self.index[idx]
        shard = self._cache.get(path)
        prop_feats = {
            p: shard[p][li].float().clone() for p in self.property_names
        }
        vae_latent = shard["latents"][li].float().clone()
        key = shard["keys"][li] if "keys" in shard else ""
        caption = self.captions.get(key, "")
        return {
            "prop_feats": prop_feats,
            "vae_latent": vae_latent,
            "caption": caption,
            "key": key,
            "global_idx": idx,
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Stacks tensors; keeps caption/key as lists."""
    property_names = list(batch[0]["prop_feats"].keys())
    prop_feats = {
        p: torch.stack([b["prop_feats"][p] for b in batch], dim=0)
        for p in property_names
    }
    vae_latents = torch.stack([b["vae_latent"] for b in batch], dim=0)
    captions = [b["caption"] for b in batch]
    keys = [b["key"] for b in batch]
    global_idxs = torch.tensor([b["global_idx"] for b in batch], dtype=torch.long)
    return {
        "prop_feats": prop_feats,
        "vae_latent": vae_latents,
        "caption": captions,
        "key": keys,
        "global_idx": global_idxs,
    }


def cfg_dropout_(
    captions: List[str],
    property_names: Sequence[str],
    batch_size: int,
    p_drop_image: float,
    p_drop_text: float,
    rng,
    p_drop_per_prop: float = 0.0,
    subset_schedule: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """
    Per-sample classifier-free-guidance dropout.

    Returns (drop_mask, captions). drop_mask[p] is a BoolTensor of shape
    (batch_size,) where True == "drop this sample's contribution from
    property p". The mask is consumed downstream by HDIPAdapter, which
    zeros the RESAMPLER OUTPUT (not the input) for dropped (sample, prop)
    pairs — so dropped samples produce literally zero K/V in cross-attn,
    and gradients through the property's resampler / K/V projections
    from those samples are exactly zero.

    Mutates `captions` in place (text dropout). prop_feats is NOT touched
    here — pass the same `drop_mask` to `adapter(..., drop_mask=...)` to
    apply the dropout downstream.

    Two modes, picked by `subset_schedule`:

    A) Structured subset (recommended for disentanglement). When set,
       each sample's mode is drawn from a categorical with keys:
           all_on  : keep every property
           single  : keep exactly one property (uniformly random which one)
           double  : keep exactly two
           triple  : keep exactly three
           all_off : drop every property
       Weights need not sum to 1 — `random.Random.choices` normalizes.
       `p_drop_per_prop` and `p_drop_image` are ignored in this mode
       (the schedule already covers all-off via 'all_off').

    B) Independent Bernoulli (legacy). When `subset_schedule` is None:
         - prob `p_drop_per_prop`: drop EACH property independently.
         - prob `p_drop_image`:    drop ALL properties (overrides partial).

    In both modes, `p_drop_text` independently replaces the caption
    with "" (text-side CFG drop, unchanged from v1).
    """
    props = list(property_names)
    K = len(props)
    drop_mask: Dict[str, torch.Tensor] = {
        p: torch.zeros(batch_size, dtype=torch.bool) for p in props
    }

    if subset_schedule:
        modes = list(subset_schedule.keys())
        weights = [float(subset_schedule[m]) for m in modes]
        for b in range(batch_size):
            mode = rng.choices(modes, weights=weights, k=1)[0]
            if mode == "all_on":
                pass
            elif mode == "all_off":
                for p in props:
                    drop_mask[p][b] = True
            elif mode == "single":
                keep = rng.randrange(K)
                for i, p in enumerate(props):
                    if i != keep:
                        drop_mask[p][b] = True
            elif mode == "double":
                keep_set = set(rng.sample(range(K), 2))
                for i, p in enumerate(props):
                    if i not in keep_set:
                        drop_mask[p][b] = True
            elif mode == "triple":
                drop = rng.randrange(K)
                drop_mask[props[drop]][b] = True
            else:
                raise ValueError(f"Unknown subset_schedule mode: {mode!r}")
            if rng.random() < p_drop_text:
                captions[b] = ""
        return drop_mask, captions

    for b in range(batch_size):
        if p_drop_per_prop > 0.0:
            for p in props:
                if rng.random() < p_drop_per_prop:
                    drop_mask[p][b] = True
        if rng.random() < p_drop_image:
            for p in props:
                drop_mask[p][b] = True
        if rng.random() < p_drop_text:
            captions[b] = ""
    return drop_mask, captions
