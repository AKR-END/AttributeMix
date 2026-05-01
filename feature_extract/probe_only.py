"""Run only the TextSpan probing step (no LAION feature-shard extraction).

Discovers per-(layer, head) text-span bases on a probe image set, assigns
property buckets via semantic similarity to per-property anchor phrases,
and saves the fit to JSON. The result is consumed by
experiments/textspan_probe/run.py to label heads.

Suitable for any CLIP variant supported by open_clip — point at a config
that selects the model. For non-ViT-L variants (e.g. ViT-H/14) pass
--disable-paper-anchors so we don't apply Table-2 head coordinates that
were derived from ViT-L's 24-layer architecture.

Usage:
    python feature_extract/probe_only.py \\
        --config feature_extract/vit_h_probe.yaml \\
        --output experiments/textspan_probe/fits/textspan_vit_h.json \\
        --disable-paper-anchors
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from feature_extract.extractor import ExtractionConfig
from feature_extract.textspan import (
    PAPER_TABLE2_ANCHORS,
    PROPERTY_ANCHOR_PHRASES,
    PaperTextSpan,
    TextSpanConfig,
)
from src.data.laion_dataset import create_probe_dataset


# Texture phrases drawn from data/text_descriptions/image_descriptions_general.txt
# style — short, surface/material-oriented descriptions whose CLIP text
# embeddings form a coherent "texture" centroid in shared CLIP space.
# Injected at runtime so we don't have to mutate feature_extract/textspan.py
# (which is consumed by other M2 training paths).
TEXTURE_ANCHOR_PHRASES = [
    "A rough texture",
    "A smooth surface",
    "A glossy surface",
    "A matte surface",
    "A metallic surface",
    "A wooden surface",
    "A fabric texture",
    "A leather texture",
    "A stone surface",
    "A glass surface",
    "A fuzzy texture",
    "A fluffy material",
    "A soft fabric",
    "A hard surface",
    "A porous surface",
    "A polished surface",
    "A reflective surface",
    "A patterned surface",
    "A woven texture",
    "A grainy surface",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True,
                    help="Path to save the fit JSON.")
    ap.add_argument("--disable-paper-anchors", action="store_true",
                    help="Clear PAPER_TABLE2_ANCHORS. Use this for any CLIP "
                         "variant other than ViT-L/14 — the Table-2 head "
                         "indices are layer-dependent and won't be color/"
                         "shape heads in a different architecture.")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Mutate module-level dicts BEFORE PaperTextSpan instantiates anything.
    if args.disable_paper_anchors:
        for k in list(PAPER_TABLE2_ANCHORS.keys()):
            PAPER_TABLE2_ANCHORS[k] = []
        print("[probe] Disabled PAPER_TABLE2_ANCHORS (non-ViT-L mode).")

    if "texture" in cfg["grouping"]["property_names"] and "texture" not in PROPERTY_ANCHOR_PHRASES:
        PROPERTY_ANCHOR_PHRASES["texture"] = list(TEXTURE_ANCHOR_PHRASES)
        print(f"[probe] Injected {len(TEXTURE_ANCHOR_PHRASES)} texture anchor phrases.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[probe] WARNING: no CUDA visible — probing will be very slow.")

    ext_cfg = ExtractionConfig(
        model_name=cfg["model"]["name"],
        pretrained=cfg["model"]["pretrained"],
        num_last_layers=cfg["extraction"]["num_last_layers"],
        output_dtype=getattr(torch, cfg["extraction"]["output_dtype"]),
        device=device,
    )
    ts_cfg = TextSpanConfig(
        text_bank_path=cfg["grouping"]["text_bank_path"],
        property_names=cfg["grouping"]["property_names"],
        max_basis_per_head=cfg["grouping"].get("max_basis_per_head", 20),
        bucket_method=cfg["grouping"].get("bucket_method", "semantic"),
        semantic_top_k=cfg["grouping"].get("semantic_top_k", 5),
        semantic_min_similarity=cfg["grouping"].get("semantic_min_similarity", 0.20),
        semantic_margin=cfg["grouping"].get("semantic_margin", 0.05),
        max_heads_per_property=cfg["grouping"].get("max_heads_per_property"),
        device=device,
    )

    print(f"[probe] Loading model={ext_cfg.model_name} pretrained={ext_cfg.pretrained}")
    ts = PaperTextSpan(ext_cfg, ts_cfg)
    print(f"[probe] target_layers={ts.extractor.target_layers} "
          f"num_heads={ts.extractor.num_heads} "
          f"d_shared={ts.extractor.embed_dim_shared}")

    print(f"[probe] Loading {cfg['grouping']['num_probe_images']} probe images "
          f"from {cfg['data']['raw_data_dir']}...")
    probe_images = create_probe_dataset(
        data_dir=cfg["data"]["raw_data_dir"],
        preprocess=ts.preprocess,
        num_images=cfg["grouping"]["num_probe_images"],
        num_workers=cfg["data"].get("num_workers", 4),
    )
    print(f"[probe] probe_images: {tuple(probe_images.shape)}")

    print(f"[probe] Running greedy text-direction selection per head "
          f"(max_basis_per_head={ts_cfg.max_basis_per_head}, "
          f"bucket_method={ts_cfg.bucket_method})...")
    fit = ts.fit(probe_images, batch_size=cfg["data"].get("batch_size", 16))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(fit, str(out))
    print(f"[probe] Saved fit: {out}")

    counts = Counter(fit["head_buckets"].values())
    print("[probe] Bucket counts:")
    for prop, n in counts.most_common():
        print(f"  {prop:10s} {n:4d} heads")
    print("[probe] Property basis sizes (text directions):")
    for prop in ts_cfg.property_names:
        n_dirs = len(fit["property_basis"].get(prop, []))
        print(f"  {prop:10s} {n_dirs:4d} directions")


if __name__ == "__main__":
    main()
