"""
LAION-Aesthetics data loading pipeline.

Uses WebDataset for efficient streaming from .tar shards.
"""

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import webdataset as wds
from pathlib import Path
from typing import Optional, Callable


def make_vae_preprocess(size: int = 512):
    """SD v1.5 VAE input preprocess: resize+center-crop to `size`, normalize
    pixel values from [0, 1] to [-1, 1] (VAE expectation)."""
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


def _sample_to_tensor(sample, preprocess):
    """Extract image from webdataset sample and apply preprocessing."""
    for key in ("jpg", "png", "jpeg", "webp"):
        if key in sample and sample[key] is not None:
            try:
                return preprocess(sample[key])
            except Exception:
                return None
    return None


def _sample_to_dict(sample, clip_preprocess, vae_preprocess):
    """Multi-preprocess variant: returns CLIP-preprocessed tensor, VAE-preprocessed
    tensor, and the webdataset key so downstream code can map shard rows back
    to source images."""
    img = None
    for k in ("jpg", "png", "jpeg", "webp"):
        if k in sample and sample[k] is not None:
            img = sample[k]
            break
    if img is None:
        return None
    try:
        clip_t = clip_preprocess(img)
        vae_t = vae_preprocess(img)
    except Exception:
        return None
    return {"clip": clip_t, "vae": vae_t, "key": sample.get("__key__", "")}


def _collate_dict(samples):
    return {
        "clip": torch.stack([s["clip"] for s in samples]),
        "vae": torch.stack([s["vae"] for s in samples]),
        "keys": [s["key"] for s in samples],
    }


def create_laion_dataloader(
    data_dir: str,
    preprocess: Callable,
    batch_size: int = 64,
    num_workers: int = 8,
    max_samples: Optional[int] = None,
    shuffle: bool = True,
    shardshuffle: int = 100,
    vae_preprocess: Optional[Callable] = None,
) -> DataLoader:
    """
    Create a WebDataset dataloader for LAION-Aesthetics tar shards.

    If vae_preprocess is None, yields tensors of shape (batch_size, 3, 224, 224).
    If vae_preprocess is provided, yields dicts with keys:
        "clip": (B, 3, 224, 224) — CLIP preprocessed
        "vae":  (B, 3, H, W)     — VAE preprocessed (e.g., 512x512, [-1, 1])
        "keys": list[str]        — webdataset __key__ per sample
    """
    shards = sorted(Path(data_dir).glob("*.tar"))
    if len(shards) == 0:
        raise FileNotFoundError(f"No .tar shards found in {data_dir}")
    shard_urls = [str(s) for s in shards]

    base = (
        wds.WebDataset(
            shard_urls,
            shardshuffle=shardshuffle if shuffle else False,
            resampled=False,
            handler=wds.warn_and_continue,
        )
        .decode("pil", handler=wds.warn_and_continue)
    )

    if vae_preprocess is None:
        dataset = (
            base
            .map(lambda s: _sample_to_tensor(s, preprocess),
                 handler=wds.warn_and_continue)
            .select(lambda x: x is not None)
        )
    else:
        dataset = (
            base
            .map(lambda s: _sample_to_dict(s, preprocess, vae_preprocess),
                 handler=wds.warn_and_continue)
            .select(lambda x: x is not None)
        )

    if shuffle:
        dataset = dataset.shuffle(1000)

    if max_samples is not None:
        dataset = dataset.slice(max_samples)

    if vae_preprocess is None:
        dataset = dataset.batched(batch_size, collation_fn=torch.stack, partial=True)
    else:
        dataset = dataset.batched(batch_size, collation_fn=_collate_dict, partial=True)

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
