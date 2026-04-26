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
from os.path import basename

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
    fetch_image_from_tar, set_hd_scale,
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
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--shards_dir", default=None,
                   help="If set, ignore the directory in each anchor's `shard` "
                        "field and resolve the basename against this dir. Use "
                        "to run a valset.json that was authored on a different "
                        "machine / under a different shards layout.")
    p.add_argument("--data_dir", default="/ssd_scratch/akr/data/laion-aesthetics",
                   help="Directory of LAION tar shards; used to fetch the "
                        "source image for each anchor's 'cond' panel.")
    p.add_argument("--max_per_type", type=int, default=None,
                   help="If set, keep only the first N anchors of each "
                        "type (matched/cross/distractor). Useful for fast "
                        "smoke tests over a subset of the val set.")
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
    if args.max_per_type is not None:
        seen: dict = {}
        kept = []
        for a in anchors:
            t = a["type"]
            seen[t] = seen.get(t, 0) + 1
            if seen[t] <= args.max_per_type:
                kept.append(a)
        anchors = kept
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

        shard_path = (
            os.path.join(args.shards_dir, basename(anchor["shard"]))
            if args.shards_dir else anchor["shard"]
        )
        shard = _load_shard(shard_path)
        idx = anchor["idx"]
        prop_feats_full = {
            p: shard[p][idx].unsqueeze(0).to(device, dtype=dtype) for p in PROPERTY_NAMES
        }
        caption = anchor["caption"]
        text_encoder.to(device)
        text_cond = _caption_cond(tokenizer, text_encoder, caption, device)
        text_uncond = _caption_uncond(tokenizer, text_encoder, device)
        text_encoder.to("cpu")
        vae.to("cpu")
        torch.cuda.empty_cache()

        panels = []
        # Lead each anchor's grid with the conditioning source image (if found).
        src_img = fetch_image_from_tar(shard_path, anchor["key"], args.data_dir)
        if src_img is not None:
            src_resized = src_img.resize((512, 512), Image.LANCZOS)
            panels.append(("cond", src_resized))
        else:
            print(f"  [source] cond image missing for {anchor['id']}", flush=True)

        for variant in VARIANTS:
            if variant == "vanilla":
                # Pass fresh dict copies — diffusers' set_attn_processor
                # mutates the dict it's given, so reusing the original would
                # leave it empty on the next anchor.
                unet.set_attn_processor(dict(vanilla_attn_procs))
                latents = _generate_vanilla(
                    unet, scheduler, text_cond, text_uncond,
                    steps=args.steps, guidance=args.guidance, seed=args.seed,
                    device=device, dtype=dtype,
                )
                unet.set_attn_processor(dict(hd_attn_procs))
            else:
                if variant == "none":
                    keep = []
                elif variant == "all":
                    keep = PROPERTY_NAMES
                elif variant == "all_0":
                    keep = []
                else:
                    keep = [variant]
                if variant == "all_0":
                    # Zero feats fed to every head, but every head at full
                    # scale — surfaces the residual prior the resampler bank
                    # emits on zero input.
                    pf = _mask_prop_feats(prop_feats_full, [])
                    scale_map = {p: args.scale for p in PROPERTY_NAMES}
                else:
                    pf = _mask_prop_feats(prop_feats_full, keep)
                    scale_map = {
                        p: args.scale if p in keep else 0.0 for p in PROPERTY_NAMES
                    }
                set_hd_scale(unet, scale_map)
                latents = generate(
                    adapter, unet, scheduler, tokenizer, text_encoder,
                    pf, text_cond, text_uncond,
                    steps=args.steps, guidance=args.guidance, seed=args.seed,
                    device=device, dtype=dtype,
                )
                set_hd_scale(unet, args.scale)
            vae.to(device)
            img = decode(vae, latents)
            vae.to("cpu")
            del latents
            torch.cuda.empty_cache()
            panels.append((variant, img))
            if variant == "all":
                index_rows.append((anchor, img))

        # stitch this anchor's grid
        def _title(v):
            return f"cond ({anchor['key']})" if v == "cond" else f"{anchor['id']}/{v}"
        labelled = [_label_image(img, _title(v), caption) for v, img in panels]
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
