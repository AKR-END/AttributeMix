"""
Sample HD-CLIP-Gen on a user image + caption.

Runs the full feature pipeline inline: CLIP-ViT-L/14 extracts c_{i,l,h},
textspan projects to per-property maps (B, 257, 768), and the trained
adapter conditions SD v1.5 on those + the caption. Emits the same 7-panel
grid as eval_checkpoint.py (vanilla / none / shape / color / texture /
scene / all), plus the source image as the leading 'cond' panel.

Usage:
    python sample_image.py --checkpoint /scratch/akr/ckpts/checkpoint-22500/adapter.pt --config ../training/configs/paper_baseline.yaml --fit /ssd_scratch/akr/features_paper_8/textspan_fit.json --image /home2/akr/HD-CLIP-Gen/data/images/red_flower.png --caption "a football" --out_dir /scratch/akr/red
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from scripts.eval_checkpoint import (
    _caption_cond, _caption_uncond, _mask_prop_feats,
    _generate_vanilla, generate, decode, _label_image,
    set_hd_scale, load_eval_cfg, build_adapter,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True,
                   help="Training yaml the checkpoint was trained with.")
    p.add_argument("--fit", required=True,
                   help="Textspan fit JSON (head_assignments.json) used to "
                        "project per-head contributions onto property bases. "
                        "Must match the fit used at training-time feature "
                        "extraction.")
    p.add_argument("--image", required=True,
                   help="Path to the conditioning image.")
    p.add_argument("--caption", required=True,
                   help="Text prompt to condition on alongside the image.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_last_layers", type=int, default=4,
                   help="Number of final ViT layers extracted (must match "
                        "feature-extraction time; default in default.yaml is 4).")
    p.add_argument("--base", default=None,
                   help="Override pretrained.base_model from the yaml.")
    p.add_argument("--scale", type=float, default=None,
                   help="Override model.scale from the yaml at eval time.")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--symlink", default=None,
                   help="Symlink updated to point at this run's grid.png.")
    p.add_argument("--variants", nargs="+", default=None,
                   help="Subset of variants to render. Available: vanilla, "
                        "none, all_0, all, plus one per trained property "
                        "(e.g. shape, color, lighting). Default: render all.")
    return p.parse_args()


def extract_prop_feats(image_path, fit_path, device, dtype, property_names, num_last_layers=4):
    """Run CLIP-ViT-L/14 + textspan projection on a single image.

    `property_names` is the list of properties the *trained adapter* expects
    (cfg.model.property_names from the training yaml). The fit JSON may carry
    a superset (e.g. an 8-property probing run) — we only project onto the
    subset the model was trained on.

    Returns ({prop: (1, T, 768) on `device`/`dtype`}, PIL.Image).
    The CLIP model is dropped before returning so the GPU is free for SD.
    """
    import open_clip
    import torch.nn.functional as F
    from feature_extract.extractor import CLSContributionExtractor, ExtractionConfig
    from feature_extract.textspan import PaperTextSpan, project_c_ilh_to_properties

    src_img = Image.open(image_path).convert("RGB")

    ext_cfg = ExtractionConfig(
        model_name="ViT-L-14", pretrained="openai",
        num_last_layers=num_last_layers, output_dtype=torch.float16,
        device=str(device),
    )
    extractor = CLSContributionExtractor(ext_cfg)

    fit_result = PaperTextSpan.load(fit_path)
    fit_props = fit_result["config"]["property_names"]
    missing = [p for p in property_names if p not in fit_props]
    if missing:
        raise ValueError(
            f"Trained model expects properties {property_names}, but the fit at "
            f"{fit_path} only covers {fit_props}. Missing: {missing}."
        )

    # Re-encode the saved text bank with the current CLIP text tower so its
    # 768-d directions match what `extractor` projects c_{i,l,h} into. We
    # avoid PaperTextSpan here because its __init__ insists on reading the
    # text bank from disk — and the path stored in the fit's config is the
    # one used at training-extract time, often unavailable post-hoc.
    text_model, _, _ = open_clip.create_model_and_transforms(
        ext_cfg.model_name, pretrained=ext_cfg.pretrained,
    )
    text_model = text_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(ext_cfg.model_name)
    text_bank = fit_result["text_bank"]
    embs = []
    for i in range(0, len(text_bank), 512):
        tok = tokenizer(text_bank[i:i + 512]).to(device)
        with torch.no_grad():
            e = text_model.encode_text(tok)
        embs.append(F.normalize(e, dim=-1))
    text_embeddings = torch.cat(embs, dim=0).detach()
    del text_model
    torch.cuda.empty_cache()

    clip_in = extractor.get_preprocess()(src_img).unsqueeze(0).to(device)
    with torch.no_grad():
        c_ilh = extractor.extract_c_ilh(clip_in)
        # project_c_ilh_to_properties only computes the listed props.
        prop_maps = project_c_ilh_to_properties(
            c_ilh, fit_result["property_basis"], text_embeddings, property_names,
        )
    prop_feats = {p: prop_maps[p].to(device=device, dtype=dtype) for p in property_names}

    del extractor, c_ilh, prop_maps, text_embeddings
    torch.cuda.empty_cache()
    return prop_feats, src_img


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_eval_cfg(args)
    base = cfg["pretrained"]["base_model"]
    eval_scale = float(cfg["model"].get("scale", 1.0))
    device = torch.device(args.device)
    dtype = torch.float16
    out_dir = Path(args.out_dir)
    (out_dir / "individual").mkdir(parents=True, exist_ok=True)

    # Properties this checkpoint was trained on, plus the per-property panels
    # we'll render. Built dynamically so K=3 and K=8 configs both work.
    property_names = list(cfg["model"]["property_names"])
    all_variants = ["vanilla", "none", "all_0"] + property_names + ["all"]
    if args.variants:
        unknown = [v for v in args.variants if v not in all_variants]
        if unknown:
            raise ValueError(
                f"Unknown variant(s) {unknown}. "
                f"Available for this checkpoint: {all_variants}"
            )
        # Always include vanilla as the reference. cond is added separately
        # and is always rendered first regardless.
        variants = list(args.variants)
        if "vanilla" not in variants:
            variants = ["vanilla"] + variants
    else:
        variants = all_variants
    print(f"Properties from cfg: {property_names}")
    print(f"Rendering variants:  {variants}")

    # Stage 1: extract prop_feats from the user image. Done first so the
    # CLIP-ViT-L/14 is freed before the SD stack lands on the GPU.
    print(f"Extracting per-property features from {args.image}", flush=True)
    prop_feats_full, src_img = extract_prop_feats(
        args.image, args.fit, device, dtype,
        property_names=property_names,
        num_last_layers=args.num_last_layers,
    )
    print(f"  prop_feats shapes: "
          f"{ {p: tuple(v.shape) for p, v in prop_feats_full.items()} }",
          flush=True)

    # Stage 2: SD v1.5 + adapter
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(device, dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(base, subfolder="scheduler")
    for m in (text_encoder, vae, unet):
        m.eval(); m.requires_grad_(False)

    vanilla_attn_procs = dict(unet.attn_processors)
    adapter, hd_attn_procs = build_adapter(unet, cfg, args.checkpoint, device, dtype)

    caption = args.caption
    text_cond = _caption_cond(tokenizer, text_encoder, caption, device)
    text_uncond = _caption_uncond(tokenizer, text_encoder, device)
    text_encoder.to("cpu")
    vae.to("cpu")
    torch.cuda.empty_cache()

    panels = []
    src_resized = src_img.resize((512, 512), Image.LANCZOS)
    src_resized.save(out_dir / "individual" / "cond.png")
    panels.append(_label_image(src_resized, f"cond ({Path(args.image).name})", caption))
    print("  panel 'cond' done", flush=True)

    for variant in variants:
        if variant == "vanilla":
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
                keep = property_names
            elif variant == "all_0":
                keep = []
            else:
                keep = [variant]
            if variant == "all_0":
                pf = _mask_prop_feats(prop_feats_full, [])
                scale_map = {p: eval_scale for p in property_names}
            else:
                pf = _mask_prop_feats(prop_feats_full, keep)
                scale_map = {
                    p: eval_scale if p in keep else 0.0 for p in property_names
                }
            set_hd_scale(unet, scale_map)
            latents = generate(
                adapter, unet, scheduler, tokenizer, text_encoder,
                pf, text_cond, text_uncond,
                steps=args.steps, guidance=args.guidance, seed=args.seed,
                device=device, dtype=dtype,
            )
            set_hd_scale(unet, eval_scale)
        vae.to(device)
        img = decode(vae, latents)
        vae.to("cpu")
        img.save(out_dir / "individual" / f"{variant}.png")
        panels.append(_label_image(img, variant, caption))
        del latents
        torch.cuda.empty_cache()
        print(f"  panel '{variant}' done", flush=True)

    W, H = panels[0].size
    strip = Image.new("RGB", (W * len(panels), H), (20, 20, 20))
    for i, p in enumerate(panels):
        strip.paste(p, (i * W, 0))
    grid_path = out_dir / "grid.png"
    strip.save(grid_path)
    print(f"-> wrote {grid_path}", flush=True)

    if args.symlink:
        link = Path(args.symlink)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(grid_path, link)
        print(f"-> symlink {link} -> {grid_path}", flush=True)


if __name__ == "__main__":
    main()
