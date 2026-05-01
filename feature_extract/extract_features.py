"""
Paper-faithful feature extraction script.

End-to-end pipeline:
  1. Load probe images, run PaperTextSpan to discover head bases on
     c_head^{l,h} using the paper's general text bank, assign Table 2
     anchors (and optionally keyword-matched extras) to property buckets.
  2. Stream LAION-Aesthetics. Per image, extract c_{i,l,h} (B, H, 257, 768).
  3. Project c_{i,l,h} onto each property's text basis to produce
     per-property spatial maps of shape (B, 257, 768) — index 0 = CLS source.
  4. Encode the same image through SD 1.5 VAE for cached latents.
  5. Save shards to disk.

Usage:
    python feature_extract/extract_features.py --config configs/default.yaml

    accelerate launch --num_processes 4 feature_extract/extract_features.py \
        --config configs/default.yaml
"""

import argparse
import gc
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from feature_extract.extractor import CLSContributionExtractor, ExtractionConfig
from feature_extract.textspan import (
    PaperTextSpan,
    TextSpanConfig,
    project_c_ilh_to_properties,
)
from src.data.laion_dataset import (
    create_laion_dataloader,
    create_probe_dataset,
    make_vae_preprocess,
)
from diffusers import AutoencoderKL


def setup_distributed():
    import os
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    else:
        rank, world_size, device = 0, 1, "cuda"
    return rank, world_size, device


def log(rank, msg):
    if rank == 0:
        print(msg, flush=True)


def run_textspan_probing(config, device, rank, data_dir, fit_path):
    """Discover paper-faithful head bases on rank 0 only."""
    if rank == 0:
        print("Running paper-faithful TextSpan probing...")
        ext_config = ExtractionConfig(
            model_name=config["model"]["name"],
            pretrained=config["model"]["pretrained"],
            num_last_layers=config["extraction"]["num_last_layers"],
            output_dtype=getattr(torch, config["extraction"]["output_dtype"]),
            device=device,
        )
        ts_config = TextSpanConfig(
            text_bank_path=config["grouping"]["text_bank_path"],
            property_names=config["grouping"]["property_names"],
            max_basis_per_head=config["grouping"].get("max_basis_per_head", 20),
            bucket_method=config["grouping"].get("bucket_method", "semantic"),
            semantic_top_k=config["grouping"].get("semantic_top_k", 5),
            semantic_min_similarity=config["grouping"].get(
                "semantic_min_similarity", 0.20
            ),
            semantic_margin=config["grouping"].get("semantic_margin", 0.05),
            max_heads_per_property=config["grouping"].get(
                "max_heads_per_property"
            ),
            include_keyword_matched=config["grouping"].get(
                "include_keyword_matched", True
            ),
            keyword_top_k=config["grouping"].get("keyword_top_k", 5),
            keyword_min_matches=config["grouping"].get("keyword_min_matches", 3),
            device=device,
        )
        ts = PaperTextSpan(ext_config, ts_config)

        probe_images = create_probe_dataset(
            data_dir=data_dir,
            preprocess=ts.preprocess,
            num_images=config["grouping"]["num_probe_images"],
        )
        fit_result = ts.fit(probe_images, batch_size=32)
        ts.save(fit_result, fit_path)
        print(f"Saved TextSpan fit to {fit_path}")

        bucket_counts = Counter(fit_result["head_buckets"].values())
        for prop, n in bucket_counts.most_common():
            print(f"  {prop}: {n} heads")
        for prop in ts_config.property_names:
            n_dirs = len(fit_result["property_basis"].get(prop, []))
            print(f"  {prop}: {n_dirs} text directions in basis")

    if dist.is_initialized():
        dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--fit",
        type=str,
        default=None,
        help="Path to a saved PaperTextSpan fit JSON. "
        "If absent, runs probing first and saves to <features_dir>/textspan_fit.json.",
    )
    parser.add_argument("--skip-probing", action="store_true")
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument(
        "--start-shard", type=int, default=0,
        help="Resume: skip the first start-shard * shard-size images per rank "
             "and start the shard counter at this index. Use to continue a run "
             "that crashed mid-write without redoing earlier shards.",
    )
    parser.add_argument(
        "--num-shards", type=int, default=None,
        help="If set, stop after writing this many NEW shards (not counting "
             "any skipped via --start-shard). Combine with --start-shard to "
             "redo only the failed tail of an earlier run.",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    rank, world_size, device = setup_distributed()
    log(rank, f"Distributed: rank={rank}, world_size={world_size}, device={device}")

    data_dir = config["data"]["raw_data_dir"]
    features_dir = config["data"]["features_dir"]
    Path(features_dir).mkdir(parents=True, exist_ok=True)

    fit_path = args.fit or str(Path(features_dir) / "textspan_fit.json")

    if not args.skip_probing and not Path(fit_path).exists():
        run_textspan_probing(config, device, rank, data_dir, fit_path)

    fit_result = PaperTextSpan.load(fit_path)
    property_names = fit_result["config"]["property_names"]
    log(rank, f"Loaded TextSpan fit from {fit_path}")

    ext_config = ExtractionConfig(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        num_last_layers=config["extraction"]["num_last_layers"],
        output_dtype=getattr(torch, config["extraction"]["output_dtype"]),
        device=device,
    )
    extractor = CLSContributionExtractor(ext_config)

    # Re-encode the saved text bank with the current text encoder so the
    # 768-d directions match what the extractor projects c_{i,l,h} into.
    ts_config = TextSpanConfig(
        text_bank_path=config["grouping"]["text_bank_path"],
        property_names=property_names,
        device=device,
    )
    ts = PaperTextSpan(ext_config, ts_config)
    text_embeddings = ts.re_encode_text_bank(fit_result["text_bank"]).detach().clone()
    del ts
    torch.cuda.empty_cache()

    vae_size = int(config["data"].get("vae_image_size", 512))
    vae = AutoencoderKL.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        subfolder="vae",
        torch_dtype=torch.float16,
    ).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    vae_scale = float(getattr(vae.config, "scaling_factor", 0.18215))
    log(rank, f"Loaded SD v1.5 VAE (image_size={vae_size}, scale={vae_scale})")

    loader = create_laion_dataloader(
        data_dir=data_dir,
        preprocess=extractor.get_preprocess(),
        vae_preprocess=make_vae_preprocess(size=vae_size),
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        max_samples=config["data"].get("max_samples"),
        shuffle=False,
    )

    shard_idx = args.start_shard
    shard_data = {prop: [] for prop in property_names}
    shard_data["latents"] = []
    shard_keys: list = []
    shard_count = 0
    total_images = args.start_shard * args.shard_size  # bookkeeping for log lines
    images_to_skip = args.start_shard * args.shard_size
    my_images_seen = 0  # images this rank has iterated past so far
    start_time = time.time()

    if args.start_shard > 0:
        log(rank, f"Resuming: shard counter starts at {args.start_shard}, "
                  f"skipping the first {images_to_skip} per-rank images.")
    if args.num_shards is not None:
        log(rank, f"Will stop after writing {args.num_shards} new shards.")

    log(rank, "Starting paper-faithful feature extraction...")

    for batch_idx, batch in enumerate(tqdm(loader, disable=(rank != 0))):
        clip_batch = batch["clip"]
        vae_batch = batch["vae"]
        keys = batch["keys"]

        if batch_idx % world_size != rank:
            continue

        B = clip_batch.shape[0]
        if my_images_seen + B <= images_to_skip:
            my_images_seen += B
            continue
        my_images_seen += B

        # c_{i,l,h} per layer: (B, H, 257, 768)
        c_ilh = extractor.extract_c_ilh(clip_batch)

        # Project onto property bases -> (B, 257, 768) per property
        prop_maps = project_c_ilh_to_properties(
            c_ilh,
            fit_result["property_basis"],
            text_embeddings,
            property_names,
        )

        with torch.no_grad():
            vae_in = vae_batch.to(device=device, dtype=torch.float16)
            posterior = vae.encode(vae_in).latent_dist
            latents = posterior.sample() * vae_scale

        for prop in property_names:
            shard_data[prop].append(prop_maps[prop].cpu())
        shard_data["latents"].append(latents.cpu())
        shard_keys.extend(keys)
        del c_ilh, prop_maps, latents, vae_in
        torch.cuda.empty_cache()

        shard_count += B
        total_images += B

        if shard_count >= args.shard_size:
            _save_shard(
                shard_data, shard_keys, property_names,
                features_dir, rank, shard_idx,
            )
            shard_idx += 1
            shard_data = {prop: [] for prop in property_names}
            shard_data["latents"] = []
            shard_keys = []
            shard_count = 0
            gc.collect()

            if rank == 0:
                elapsed = time.time() - start_time
                ips = (total_images - args.start_shard * args.shard_size) / max(elapsed, 1e-6)
                print(
                    f"  Shard {shard_idx} saved | {total_images} images | "
                    f"{ips:.1f} img/s (new) | {elapsed:.0f}s elapsed"
                )

            if (args.num_shards is not None
                    and (shard_idx - args.start_shard) >= args.num_shards):
                log(rank, f"Reached --num-shards={args.num_shards}; stopping.")
                break

    if shard_count > 0:
        _save_shard(
            shard_data, shard_keys, property_names,
            features_dir, rank, shard_idx,
        )
        shard_idx += 1

    elapsed = time.time() - start_time
    log(
        rank,
        f"Extraction complete: {total_images} images, {shard_idx} shards, "
        f"{elapsed:.0f}s total, {total_images / max(elapsed, 1e-6):.1f} img/s",
    )

    if dist.is_initialized():
        dist.destroy_process_group()


def _save_shard(shard_data, shard_keys, property_names, features_dir, rank, shard_idx):
    shard_path = Path(features_dir) / f"shard_{rank:02d}_{shard_idx:05d}.pt"
    save_dict = {}
    for prop in property_names:
        if shard_data[prop]:
            save_dict[prop] = torch.cat(shard_data[prop], dim=0)
    if shard_data.get("latents"):
        save_dict["latents"] = torch.cat(shard_data["latents"], dim=0)
    save_dict["keys"] = list(shard_keys)
    torch.save(save_dict, shard_path)
    del save_dict


if __name__ == "__main__":
    main()
