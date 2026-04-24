"""
Shard-grouped distributed sampler.

Why: PropertyShardDataset loads a ~1.5 GB .pt shard on first access and caches
it. With a plain shuffled DataLoader, every batch hits a different random shard
and every dataloader worker thrashes its cache — both runs out of RAM (OOM
kills seen with num_workers=4) and becomes I/O bound.

This sampler instead emits indices **grouped by shard**: within an epoch, it
visits each shard exactly once (shard order shuffled), and within a shard
visits its rows in shuffled order. Cache hit rate becomes ~(rows_per_shard - 1)
/ rows_per_shard = ~99.9% with cache_size=1 per worker.

Subclasses DistributedSampler so that `accelerator.prepare(loader)` leaves it
alone (accelerate only replaces samplers that aren't DistributedSampler). Shard
splitting across DDP ranks is done by slicing the shard list `[rank::world]`,
so each rank sees a disjoint subset of shards.
"""

from typing import Iterator, List

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler


class ShardGroupedDistributedSampler(DistributedSampler):
    def __init__(
        self,
        dataset,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ):
        # We override everything in __iter__, but still init parent so
        # isinstance(DistributedSampler) checks in accelerate pass.
        super().__init__(
            dataset=dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        if not hasattr(dataset, "index"):
            raise TypeError(
                "ShardGroupedDistributedSampler requires a dataset with a "
                "`.index` attribute of [(shard_path, local_idx), ...]"
            )

        shard_to_global: dict = {}
        for global_idx, (path, _local_idx) in enumerate(dataset.index):
            shard_to_global.setdefault(path, []).append(global_idx)
        # Deterministic shard ordering so each rank's slice is stable
        self._all_shards: List[str] = sorted(shard_to_global.keys())
        self._shard_to_global = shard_to_global

        # This rank's slice of shards (evenly striped)
        self._my_shards: List[str] = self._all_shards[rank::num_replicas]
        self.num_samples = sum(
            len(self._shard_to_global[s]) for s in self._my_shards
        )
        # Also fix parent total_size (used by some accelerate paths)
        self.total_size = self.num_samples * num_replicas

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        shards = list(self._my_shards)
        if self.shuffle:
            rng.shuffle(shards)
        for shard_path in shards:
            idxs = list(self._shard_to_global[shard_path])
            if self.shuffle:
                rng.shuffle(idxs)
            for i in idxs:
                yield int(i)

    def __len__(self) -> int:
        return self.num_samples
