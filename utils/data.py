"""
Dataset / DataLoader plumbing for the head-decomposed CLIP feature shards.

Shards live at /ssd_scratch/akr/features_paper/ and look like:

    {
        "shape":   Tensor(N, 257, 768)  fp16,   # CLS at idx 0, patches at 1..256
        "color":   Tensor(N, 257, 768)  fp16,
        "texture": Tensor(N, 257, 768)  fp16,
        "scene":   Tensor(N, 257, 768)  fp16,
        "latents": Tensor(N, 4, 64, 64) fp16,    # pre-scaled by 0.18215
        "keys":    list[str] length N,
    }

PropertyShardDataset has two new toggles vs. legacy:
  - use_class_token  — if True, emit the CLS at index 0
  - use_patch_tokens — if True, emit the 256 patches at index 1..256
Both default True (full 257 tokens). Setting only `use_class_token=True`
yields (B, 1, 768) per property — what the paper-baseline MLP wants.
Legacy 256-token shards are detected by inspecting the first shard and
auto-disable CLS slicing (the slice [0:1] would point to a patch).
"""

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler


PROPERTY_NAMES_DEFAULT = ("shape", "color", "texture", "scene")
_SHARD_COUNT_SIDECAR = "shard_counts.json"


# ----------------------------------------------------------------------------
# LRU cache + caption index
# ----------------------------------------------------------------------------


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
            del self._data[self._order.pop(0)]
        return shard


def _peek_shard(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def load_caption_index(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------


class PropertyShardDataset(Dataset):
    """
    __getitem__ returns:
        {
          "prop_feats": {prop: Tensor(T, 768) float32},  # T depends on toggles
          "vae_latent": Tensor(4, 64, 64) float32,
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
        cache_size: int = 1,
        shard_pattern: str = "shard_*.pt",
        require_latents: bool = True,
        require_keys: bool = True,
        exclude_shards: Optional[Sequence[str]] = None,
        use_class_token: bool = True,
        use_patch_tokens: bool = True,
    ):
        if not (use_class_token or use_patch_tokens):
            raise ValueError("At least one of use_class_token / use_patch_tokens must be True")
        self.features_dir = Path(features_dir)
        self.property_names = list(property_names)
        self.captions = load_caption_index(caption_index_path)
        if caption_index_path and not self.captions:
            print(f"[PropertyShardDataset] WARNING: caption index {caption_index_path} "
                  f"missing or empty — training will use empty captions.")

        shard_paths = sorted(str(p) for p in self.features_dir.glob(shard_pattern))
        if exclude_shards:
            excl = set(exclude_shards)
            shard_paths = [p for p in shard_paths if Path(p).name not in excl]
        if max_shards is not None:
            shard_paths = shard_paths[:max_shards]
        if len(shard_paths) == 0:
            raise FileNotFoundError(f"No shards matching {shard_pattern} under {self.features_dir}.")

        # Inspect first shard for token-count autodetect
        first = _peek_shard(shard_paths[0])
        T = first[self.property_names[0]].shape[1]
        del first
        if T == 256:
            if use_class_token:
                print(f"[PropertyShardDataset] shards are {T}-token (legacy, no CLS); "
                      f"forcing use_class_token=False.")
                use_class_token = False
        elif T != 257:
            raise ValueError(f"Unexpected per-property token count {T}; "
                             f"expected 256 (legacy) or 257 (CLS+patches).")
        self._token_count = T
        self.use_class_token = use_class_token
        self.use_patch_tokens = use_patch_tokens

        # Sidecar-cached row counts
        sidecar = self.features_dir / _SHARD_COUNT_SIDECAR
        counts: Dict[str, int] = {}
        if sidecar.exists():
            try:
                counts = json.load(open(sidecar))
            except (json.JSONDecodeError, OSError):
                counts = {}

        self.index: List[Tuple[str, int]] = []
        new_counts: Dict[str, int] = {}
        for path in shard_paths:
            rel = Path(path).name
            if rel in counts and not (require_latents or require_keys):
                n = counts[rel]
            else:
                peek = _peek_shard(path)
                n = peek[self.property_names[0]].shape[0]
                if require_latents and "latents" not in peek:
                    raise KeyError(f"Shard {path} has no 'latents' field.")
                if require_keys and "keys" not in peek:
                    raise KeyError(f"Shard {path} has no 'keys' field.")
                del peek
                new_counts[rel] = n
            for i in range(n):
                self.index.append((path, i))

        if new_counts:
            try:
                json.dump({**counts, **new_counts}, open(sidecar, "w"), indent=2, sort_keys=True)
            except (PermissionError, OSError):
                pass

        self._cache = _LRUShardCache(max_shards=cache_size)

    @property
    def tokens_per_property(self) -> int:
        """Number of tokens emitted per property after slicing."""
        n = 0
        if self.use_class_token: n += 1
        if self.use_patch_tokens: n += 256
        return n

    def __len__(self) -> int:
        return len(self.index)

    def _slice_tokens(self, t: torch.Tensor) -> torch.Tensor:
        """t: (T, D) where T is 256 (legacy) or 257 (CLS+patches)."""
        if self._token_count == 256:
            return t  # legacy: just patches
        if self.use_class_token and self.use_patch_tokens:
            return t                                  # full 257
        if self.use_class_token:
            return t[0:1]                             # CLS only
        return t[1:]                                  # patches only

    def __getitem__(self, idx: int) -> Dict:
        path, li = self.index[idx]
        shard = self._cache.get(path)
        prop_feats = {p: self._slice_tokens(shard[p][li]).float().clone() for p in self.property_names}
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
    property_names = list(batch[0]["prop_feats"].keys())
    return {
        "prop_feats": {
            p: torch.stack([b["prop_feats"][p] for b in batch], dim=0)
            for p in property_names
        },
        "vae_latent": torch.stack([b["vae_latent"] for b in batch], dim=0),
        "caption": [b["caption"] for b in batch],
        "key": [b["key"] for b in batch],
        "global_idx": torch.tensor([b["global_idx"] for b in batch], dtype=torch.long),
    }


# ----------------------------------------------------------------------------
# CFG dropout
# ----------------------------------------------------------------------------


def cfg_dropout_(
    prop_feats: Dict[str, torch.Tensor],
    captions: List[str],
    p_drop_image: float,
    p_drop_text: float,
    rng,
    p_drop_per_prop: float = 0.0,
    subset_schedule: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """
    Per-sample CFG dropout that returns a per-property drop MASK rather than
    mutating prop_feats. The mask is applied later at the encoder OUTPUT so
    dropped properties contribute exactly zero to cross-attn — equivalent to
    setting that property's adapter scale to 0 for that sample on that step.
    Mutating prop_feats at the input would leak through the resampler's biases.

    Returns:
        drop_mask : Dict[prop_name, BoolTensor(B,)]
                    True means "drop this sample from this property" (i.e. its
                    encoder output is zeroed before reaching cross-attn).
        captions  : list of captions, with text-drop applied in place.

    Two modes (same semantics as before):
      - subset_schedule (structured): each sample picks all_on/single/double/
        triple/all_off according to the categorical weights.
      - Bernoulli (legacy): per-prop independent + all-off paths.
    """
    B = next(iter(prop_feats.values())).shape[0]
    props = list(prop_feats.keys())
    K = len(props)
    drop_mask = {p: torch.zeros(B, dtype=torch.bool) for p in props}

    if subset_schedule:
        modes = list(subset_schedule.keys())
        weights = [float(subset_schedule[m]) for m in modes]
        for b in range(B):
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

    for b in range(B):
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


# ----------------------------------------------------------------------------
# Shard-grouped distributed sampler
# ----------------------------------------------------------------------------


class ShardGroupedDistributedSampler(DistributedSampler):
    """Visits shards one at a time per rank, shuffles rows within each shard.

    Each rank gets a disjoint stripe of shards via [rank::world]. With
    cache_size=1 this gives ~99.9% LRU hit rate.
    """

    def __init__(self, dataset, num_replicas: int = 1, rank: int = 0,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False):
        super().__init__(dataset=dataset, num_replicas=num_replicas, rank=rank,
                         shuffle=shuffle, seed=seed, drop_last=drop_last)
        if not hasattr(dataset, "index"):
            raise TypeError("ShardGroupedDistributedSampler needs a dataset with `.index`")

        shard_to_global: dict = {}
        for global_idx, (path, _) in enumerate(dataset.index):
            shard_to_global.setdefault(path, []).append(global_idx)
        self._all_shards: List[str] = sorted(shard_to_global.keys())
        self._shard_to_global = shard_to_global
        self._my_shards: List[str] = self._all_shards[rank::num_replicas]
        self.num_samples = sum(len(self._shard_to_global[s]) for s in self._my_shards)
        self.total_size = self.num_samples * num_replicas

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        shards = list(self._my_shards)
        if self.shuffle:
            rng.shuffle(shards)
        for s in shards:
            idxs = list(self._shard_to_global[s])
            if self.shuffle:
                rng.shuffle(idxs)
            for i in idxs:
                yield int(i)

    def __len__(self) -> int:
        return self.num_samples
