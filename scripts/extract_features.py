"""
Distributed feature extraction script.

Extracts per-head CLIP-ViT features from LAION-Aesthetics images,
applies TextSpan grouping, and saves per-property spatial feature maps
as .pt shards to disk.

Usage:
    # Single GPU
    python scripts/extract_features.py --config configs/default.yaml

    # Multi-GPU with accelerate
    accelerate launch --num_processes 4 scripts/extract_features.py \
        --config configs/default.yaml

    # Multi-GPU with torchrun
    torchrun --nproc_per_node 4 scripts/extract_features.py \
        --config configs/default.yaml
"""

import argparse
import gc
import json
import time
import torch
import torch.distributed as dist
from pathlib import Path
from tqdm import tqdm

import yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extraction.head_extractor import CLIPHeadExtractor, ExtractionConfig
from src.grouping.textspan import (
    TextSpanGrouper,
    GroupingConfig,
    get_property_feature_maps,
)
from src.data.laion_dataset import create_laion_dataloader, create_probe_dataset


def setup_distributed():
    """Initialize distributed training if available."""
    if "RANK" in __import__("os").environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    else:
        rank = 0
        world_size = 1
        device = "cuda"
    return rank, world_size, device


def log(rank, msg):
    if rank == 0:
        print(msg, flush=True)


def run_textspan_probing(config, device, rank, data_dir, assignments_path):
    """Run TextSpan probing to generate head assignments."""
    if rank == 0:
        print("Running TextSpan probing to assign heads to property groups...")
        ext_config = ExtractionConfig(
            model_name=config["model"]["name"],
            pretrained=config["model"]["pretrained"],
            num_last_layers=config["extraction"]["num_last_layers"],
            include_cls=config["extraction"]["include_cls"],
            device=device,
        )
        grp_config = GroupingConfig(
            num_groups=config["grouping"]["num_groups"],
            property_names=config["grouping"]["property_names"],
            num_probe_images=config["grouping"]["num_probe_images"],
            device=device,
        )

        grouper = TextSpanGrouper(ext_config, grp_config)

        probe_images = create_probe_dataset(
            data_dir=data_dir,
            preprocess=grouper.preprocess,
            num_images=grp_config.num_probe_images,
        )

        assignments = grouper.assign_heads(probe_images, batch_size=32)
        grouper.save_assignments(assignments, assignments_path)
        print(f"Saved head assignments to {assignments_path}")

        # Print summary
        from collections import Counter
        all_props = []
        for heads in assignments["head_assignments"].values():
            all_props.extend(heads.values())
        for prop, count in Counter(all_props).most_common():
            print(f"  {prop}: {count} heads")

    if dist.is_initialized():
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description="Extract CLIP head features")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--assignments",
        type=str,
        default=None,
        help="Path to pre-computed head assignments JSON. "
        "If not provided, runs TextSpan probing first.",
    )
    parser.add_argument(
        "--skip-probing",
        action="store_true",
        help="Skip TextSpan probing (requires --assignments)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=1000,
        help="Number of images per output shard",
    )
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    rank, world_size, device = setup_distributed()
    log(rank, f"Distributed setup: rank={rank}, world_size={world_size}, device={device}")

    data_dir = config["data"]["raw_data_dir"]
    features_dir = config["data"]["features_dir"]
    Path(features_dir).mkdir(parents=True, exist_ok=True)

    # Head assignments
    assignments_path = args.assignments or str(
        Path(features_dir) / "head_assignments.json"
    )

    if not args.skip_probing and not Path(assignments_path).exists():
        run_textspan_probing(config, device, rank, data_dir, assignments_path)

    # Load assignments
    from src.grouping.textspan import TextSpanGrouper, GroupingConfig
    assignments = TextSpanGrouper.load_assignments(assignments_path)
    property_names = assignments["config"]["property_names"]
    log(rank, f"Loaded head assignments from {assignments_path}")

    # Create extractor
    ext_config = ExtractionConfig(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        num_last_layers=config["extraction"]["num_last_layers"],
        include_cls=config["extraction"]["include_cls"],
        output_dtype=getattr(torch, config["extraction"]["output_dtype"]),
        device=device,
    )
    extractor = CLIPHeadExtractor(ext_config)

    # Rehydrate the text basis + visual projection for TextSpan property maps.
    # The grouper instantiates an extra full CLIP (text + visual) for text
    # encoding — we only need the resulting tensors, so copy them out and
    # drop the grouper to reclaim ~3 GB of GPU weights for the extractor.
    grp_config = GroupingConfig(
        num_groups=assignments["config"]["num_groups"],
        property_names=property_names,
        device=device,
    )
    grouper = TextSpanGrouper(ext_config, grp_config)
    text_bank, visual_proj = grouper.materialize_text_directions(assignments)
    text_bank = text_bank.detach().clone()
    visual_proj = visual_proj.detach().clone()
    del grouper
    torch.cuda.empty_cache()

    # Create dataloader
    loader = create_laion_dataloader(
        data_dir=data_dir,
        preprocess=extractor.get_preprocess(),
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        max_samples=config["data"].get("max_samples"),
        shuffle=False,
    )

    # Extraction loop
    shard_idx = 0
    shard_data = {prop: [] for prop in property_names}
    shard_count = 0
    total_images = 0
    start_time = time.time()

    log(rank, "Starting feature extraction...")

    for batch_idx, batch in enumerate(tqdm(loader, disable=(rank != 0))):
        if isinstance(batch, (list, tuple)):
            batch = torch.stack(batch)

        # Skip batches not assigned to this rank (simple round-robin)
        if batch_idx % world_size != rank:
            continue

        # Extract per-head features
        head_features = extractor.extract(batch)

        # Apply grouping to get per-property spatial maps (TextSpan projection).
        prop_maps = get_property_feature_maps(
            head_features,
            assignments,
            property_names,
            visual_proj=visual_proj,
            text_bank=text_bank,
        )

        # Accumulate into shard (move to CPU, then free GPU tensors).
        for prop in property_names:
            shard_data[prop].append(prop_maps[prop].cpu())
        del head_features, prop_maps
        torch.cuda.empty_cache()

        shard_count += batch.shape[0]
        total_images += batch.shape[0]

        # Save shard when full
        if shard_count >= args.shard_size:
            _save_shard(
                shard_data, property_names, features_dir, rank, shard_idx
            )
            shard_idx += 1
            shard_data = {prop: [] for prop in property_names}
            shard_count = 0
            gc.collect()

            if rank == 0:
                elapsed = time.time() - start_time
                ips = total_images / elapsed
                print(
                    f"  Shard {shard_idx} saved | "
                    f"{total_images} images | "
                    f"{ips:.1f} img/s | "
                    f"{elapsed:.0f}s elapsed"
                )

    # Save remaining data
    if shard_count > 0:
        _save_shard(shard_data, property_names, features_dir, rank, shard_idx)
        shard_idx += 1

    elapsed = time.time() - start_time
    log(
        rank,
        f"Extraction complete: {total_images} images, "
        f"{shard_idx} shards, {elapsed:.0f}s total, "
        f"{total_images / elapsed:.1f} img/s",
    )

    if dist.is_initialized():
        dist.destroy_process_group()


def _save_shard(shard_data, property_names, features_dir, rank, shard_idx):
    """Save a shard of extracted features."""
    shard_path = Path(features_dir) / f"shard_{rank:02d}_{shard_idx:05d}.pt"
    save_dict = {}
    for prop in property_names:
        if shard_data[prop]:
            save_dict[prop] = torch.cat(shard_data[prop], dim=0)
    torch.save(save_dict, shard_path)
    del save_dict


if __name__ == "__main__":
    main()
