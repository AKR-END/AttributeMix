"""
PropertyShardDataset — streams M1's per-property feature shards from disk.

Shard layout (from M2_INPUT.md §1):

    /ssd_scratch/akr/data/features/shard_<rank:02d>_<idx:05d>.pt
    -> dict[str -> Tensor(N, 256, 768) fp16]   for properties in
       {shape, color, texture, scene}

LIMITATION: M1's current shards contain ONLY property feature maps. They do
NOT contain image IDs, VAE latents, or captions. Training SD v1.5 requires
VAE latents (for the DDPM target) and captions (for the text stream). Until
M1 adds those (or we run a separate alignment pass), this module returns
*dummy* random latents and empty captions so the training loop still runs
end-to-end. Swap `DummyLatentCaptionProvider` for a real provider when
aligned latents + captions land.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import random
import torch
from torch.utils.data import Dataset


PROPERTY_NAMES_DEFAULT = ("shape", "color", "texture", "scene")


@dataclass
class ShardIndexEntry:
    shard_path: str
    local_idx: int


class _LRUShardCache:
    def __init__(self, max_shards: int = 2):
        self.max_shards = max_shards
        self._data: Dict[str, Dict[str, torch.Tensor]] = {}
        self._order: List[str] = []

    def get(self, path: str) -> Dict[str, torch.Tensor]:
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


class DummyLatentCaptionProvider:
    """
    Placeholder. Returns a random (4, 64, 64) latent and an empty caption for
    every index. Deterministic per-index if `seed` is set — useful so the
    same index always sees the same dummy target during sanity checks.

    Swap this out for a real provider that reads from an aligned latent+caption
    shard set once M1 adds them (or a second extraction pass produces them).
    """

    def __init__(self, latent_shape: Tuple[int, int, int] = (4, 64, 64), seed: Optional[int] = 0):
        self.latent_shape = latent_shape
        self.seed = seed

    def __call__(self, global_idx: int) -> Tuple[torch.Tensor, str]:
        if self.seed is not None:
            g = torch.Generator().manual_seed(self.seed + int(global_idx))
            latent = torch.randn(*self.latent_shape, generator=g)
        else:
            latent = torch.randn(*self.latent_shape)
        return latent, ""


class PropertyShardDataset(Dataset):
    """
    __getitem__ returns:
        {
          "prop_feats": {prop: Tensor(256, 768) float32},
          "vae_latent": Tensor(4, 64, 64) float32,
          "caption":    str,
          "global_idx": int,
        }
    """

    def __init__(
        self,
        features_dir: str,
        property_names: Sequence[str] = PROPERTY_NAMES_DEFAULT,
        latent_caption_provider=None,
        max_shards: Optional[int] = None,
        cache_size: int = 2,
        shard_pattern: str = "shard_*.pt",
    ):
        self.features_dir = Path(features_dir)
        self.property_names = list(property_names)
        self.provider = latent_caption_provider or DummyLatentCaptionProvider()

        shard_paths = sorted(str(p) for p in self.features_dir.glob(shard_pattern))
        if max_shards is not None:
            shard_paths = shard_paths[:max_shards]
        if len(shard_paths) == 0:
            raise FileNotFoundError(
                f"No shards matching {shard_pattern} under {self.features_dir}. "
                f"For a local dry-run, point features_dir at a directory with "
                f"at least one .pt shard, or set dummy_shards=True in config."
            )

        self.index: List[ShardIndexEntry] = []
        for path in shard_paths:
            # Peek at shape without keeping the shard in RAM.
            peek = torch.load(path, map_location="cpu", weights_only=False)
            n = peek[self.property_names[0]].shape[0]
            del peek
            for i in range(n):
                self.index.append(ShardIndexEntry(path, i))

        self._cache = _LRUShardCache(max_shards=cache_size)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict:
        entry = self.index[idx]
        shard = self._cache.get(entry.shard_path)
        prop_feats = {
            p: shard[p][entry.local_idx].float().clone()
            for p in self.property_names
        }
        vae_latent, caption = self.provider(idx)
        return {
            "prop_feats": prop_feats,
            "vae_latent": vae_latent,
            "caption": caption,
            "global_idx": idx,
        }


class DummyShardDataset(Dataset):
    """
    Fully-synthetic dataset for smoke tests on machines with no shards on disk.
    Returns the exact same dict structure as PropertyShardDataset.
    """

    def __init__(
        self,
        length: int = 64,
        property_names: Sequence[str] = PROPERTY_NAMES_DEFAULT,
        latent_caption_provider=None,
        feat_shape: Tuple[int, int] = (256, 768),
        seed: int = 0,
    ):
        self.length = length
        self.property_names = list(property_names)
        self.feat_shape = feat_shape
        self.seed = seed
        self.provider = latent_caption_provider or DummyLatentCaptionProvider()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict:
        g = torch.Generator().manual_seed(self.seed + idx)
        prop_feats = {
            p: torch.randn(*self.feat_shape, generator=g) for p in self.property_names
        }
        vae_latent, caption = self.provider(idx)
        return {
            "prop_feats": prop_feats,
            "vae_latent": vae_latent,
            "caption": caption,
            "global_idx": idx,
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Stacks everything except caption (kept as list of str)."""
    property_names = list(batch[0]["prop_feats"].keys())
    prop_feats = {
        p: torch.stack([b["prop_feats"][p] for b in batch], dim=0) for p in property_names
    }
    vae_latents = torch.stack([b["vae_latent"] for b in batch], dim=0)
    captions = [b["caption"] for b in batch]
    global_idxs = torch.tensor([b["global_idx"] for b in batch], dtype=torch.long)
    return {
        "prop_feats": prop_feats,
        "vae_latent": vae_latents,
        "caption": captions,
        "global_idx": global_idxs,
    }


def cfg_dropout_(
    prop_feats: Dict[str, torch.Tensor],
    captions: List[str],
    p_drop_image: float,
    p_drop_text: float,
    generator: Optional[random.Random] = None,
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """
    Per-sample independent classifier-free-guidance dropout.

    - With prob `p_drop_image`, zero out ALL property features for that sample.
    - With prob `p_drop_text`, replace that sample's caption with "".

    Mutates prop_feats in place; returns (prop_feats, captions) for convenience.
    """
    rng = generator or random
    B = next(iter(prop_feats.values())).shape[0]
    for b in range(B):
        if rng.random() < p_drop_image:
            for p in prop_feats:
                prop_feats[p][b].zero_()
        if rng.random() < p_drop_text:
            captions[b] = ""
    return prop_feats, captions
