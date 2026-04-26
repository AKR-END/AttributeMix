"""
Run the full per-anchor 7-panel eval grid against a fixed val set.

For each anchor in `valset.json`, generates the same 7 panels as
eval_checkpoint.py — vanilla / none / shape / color / texture / scene / all —
on shared seed + latents, and writes one grid PNG per anchor to:

    <out_dir>/<anchor_id>.png

Plus a single index PNG `index.png` that strips together one row per anchor
(the `all` panel) for quick scrolling.

Usage:
    python scripts/eval_valset.py \
        --checkpoint /ssd_scratch/eshaansharma/checkpoints/m2_v2/checkpoint-2500/adapter.pt \
        --valset     /ssd_scratch/eshaansharma/valset/valset.json \
        --out_dir    /ssd_scratch/eshaansharma/eval_v2/checkpoint-2500 \
        --symlink    /ssd_scratch/eshaansharma/eval_v2/latest
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from src.m2.hd_ip_adapter import HDIPAdapter, install_hd_adapter
from src.m2.resampler import PropertyResamplerBank

from scripts.eval_checkpoint import (
    PROPERTY_NAMES, VARIANTS,
    _caption_cond, _caption_uncond, _mask_prop_feats,
    _generate_vanilla, generate, decode, _label_image,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--valset", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--symlink", default=None,
                   help="dir/symlink updated to point at this run's out_dir")
    p.add_argument("--base", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--num_queries", type=int, default=8)
    p.add_argument("--resampler_depth", type=int, default=4)
    p.add_argument("--resampler_heads", type=int, default=8)
    p.add_argument("--resampler_ff_mult", type=int, default=4)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    valset = json.loads(Path(args.valset).read_text())
    anchors = valset["anchors"]
    print(f"Loaded valset with {len(anchors)} anchors from {args.valset}")

    # Frozen SD v1.5 stack
    tokenizer = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.base, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(args.base, subfolder="unet").to(device, dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(args.base, subfolder="scheduler")
    for m in (text_encoder, vae, unet):
        m.eval(); m.requires_grad_(False)

    vanilla_attn_procs = dict(unet.attn_processors)

    num_tokens_per_prop = [args.num_queries] * len(PROPERTY_NAMES)
    resampler_bank = PropertyResamplerBank(
        property_names=PROPERTY_NAMES,
        dim=unet.config.cross_attention_dim,
        depth=args.resampler_depth, heads=args.resampler_heads,
        num_queries=args.num_queries, ff_mult=args.resampler_ff_mult,
    )
    adapter_modules = install_hd_adapter(
        unet, property_names=PROPERTY_NAMES,
        num_tokens_per_prop=num_tokens_per_prop,
        scale=args.scale, warm_start=False,
    )
    hd_attn_procs = dict(unet.attn_processors)
    adapter = HDIPAdapter(unet=unet, resampler_bank=resampler_bank, adapter_modules=adapter_modules)
    adapter.load_state_dict_for_save(torch.load(args.checkpoint, map_location="cpu"), strict=True)
    adapter.to(device, dtype=dtype)
    adapter.eval()

    # Cache loaded shards across anchors (anchors clustered per shard helps a bit)
    shard_cache: dict = {}
    def _load_shard(path):
        if path not in shard_cache:
            shard_cache[path] = torch.load(path, map_location="cpu", weights_only=False)
        return shard_cache[path]

    index_rows = []
    for ai, anchor in enumerate(anchors):
        print(f"\n[{ai+1}/{len(anchors)}] {anchor['id']} ({anchor['type']})  "
              f"key={anchor['key']}  cap={anchor['caption'][:60]!r}", flush=True)

        shard = _load_shard(anchor["shard"])
        idx = anchor["idx"]
        prop_feats_full = {
            p: shard[p][idx].unsqueeze(0).to(device, dtype=dtype) for p in PROPERTY_NAMES
        }
        caption = anchor["caption"]
        text_cond = _caption_cond(tokenizer, text_encoder, caption, device)
        text_uncond = _caption_uncond(tokenizer, text_encoder, device)

        panels = []
        for variant in VARIANTS:
            if variant == "vanilla":
                unet.set_attn_processor(vanilla_attn_procs)
                latents = _generate_vanilla(
                    unet, scheduler, text_cond, text_uncond,
                    steps=args.steps, guidance=args.guidance, seed=args.seed,
                    device=device, dtype=dtype,
                )
                unet.set_attn_processor(hd_attn_procs)
            else:
                if variant == "none":
                    keep = []
                elif variant == "all":
                    keep = PROPERTY_NAMES
                else:
                    keep = [variant]
                pf = _mask_prop_feats(prop_feats_full, keep)
                latents = generate(
                    adapter, unet, scheduler, tokenizer, text_encoder,
                    pf, text_cond, text_uncond,
                    steps=args.steps, guidance=args.guidance, seed=args.seed,
                    device=device, dtype=dtype,
                )
            img = decode(vae, latents)
            panels.append((variant, img))
            if variant == "all":
                index_rows.append((anchor, img))

        # stitch this anchor's grid
        labelled = [_label_image(img, f"{anchor['id']}/{v}", caption) for v, img in panels]
        W, H = labelled[0].size
        strip = Image.new("RGB", (W * len(labelled), H), (20, 20, 20))
        for i, p in enumerate(labelled):
            strip.paste(p, (i * W, 0))
        grid_path = out_dir / f"{anchor['id']}.png"
        strip.save(grid_path)
        print(f"  -> {grid_path}", flush=True)

    # Build index.png — one row per anchor showing the `all` panel
    if index_rows:
        labelled_index = [
            _label_image(img, a["id"], f"[{a['type']}] {a['caption']}")
            for a, img in index_rows
        ]
        W, H = labelled_index[0].size
        col = Image.new("RGB", (W, H * len(labelled_index)), (20, 20, 20))
        for i, p in enumerate(labelled_index):
            col.paste(p, (0, i * H))
        idx_path = out_dir / "index.png"
        col.save(idx_path)
        print(f"\n-> wrote index {idx_path}", flush=True)

    # Update symlink
    if args.symlink:
        link = Path(args.symlink)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(out_dir, link)
        print(f"-> symlink {link} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
