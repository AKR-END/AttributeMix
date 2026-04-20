"""
LAION-Aesthetics data loading pipeline.

Uses WebDataset for efficient streaming from .tar shards.
"""

import torch
from torch.utils.data import DataLoader
import webdataset as wds
from pathlib import Path
from typing import Optional, Callable


def _sample_to_tensor(sample, preprocess):
    """Extract image from webdataset sample and apply preprocessing."""
    for key in ("jpg", "png", "jpeg", "webp"):
        if key in sample and sample[key] is not None:
            try:
                return preprocess(sample[key])
            except Exception:
                return None
    return None


def create_laion_dataloader(
    data_dir: str,
    preprocess: Callable,
    batch_size: int = 64,
    num_workers: int = 8,
    max_samples: Optional[int] = None,
    shuffle: bool = True,
    shardshuffle: int = 100,
) -> DataLoader:
    """
    Create a WebDataset dataloader for LAION-Aesthetics tar shards.

    Yields batches of shape (batch_size, 3, 224, 224).
    """
    shards = sorted(Path(data_dir).glob("*.tar"))
    if len(shards) == 0:
        raise FileNotFoundError(f"No .tar shards found in {data_dir}")
    shard_urls = [str(s) for s in shards]

    dataset = (
        wds.WebDataset(
            shard_urls,
            shardshuffle=shardshuffle if shuffle else False,
            resampled=False,
            handler=wds.warn_and_continue,
        )
        .decode("pil", handler=wds.warn_and_continue)
        .map(lambda s: _sample_to_tensor(s, preprocess), handler=wds.warn_and_continue)
        .select(lambda x: x is not None)
    )

    if shuffle:
        dataset = dataset.shuffle(1000)

    if max_samples is not None:
        dataset = dataset.slice(max_samples)

    dataset = dataset.batched(batch_size, collation_fn=torch.stack, partial=True)

    loader = wds.WebLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )

    return loader


def create_probe_dataset(
    data_dir: str,
    preprocess: Callable,
    num_images: int = 2000,
    num_workers: int = 4,
) -> torch.Tensor:
    """Load a fixed set of images for TextSpan probing."""
    loader = create_laion_dataloader(
        data_dir=data_dir,
        preprocess=preprocess,
        batch_size=min(64, num_images),
        num_workers=num_workers,
        max_samples=num_images,
        shuffle=True,
    )

    images = []
    total = 0
    for batch in loader:
        images.append(batch)
        total += batch.shape[0]
        if total >= num_images:
            break

    return torch.cat(images, dim=0)[:num_images]
