"""
Visualize per-property spatial maps for layers=1 vs layers=4 configs
to sanity-check that centered-scoring disentanglement gains correspond
to visually cleaner property localization.

Output: one PNG per image with rows=[original, shape, color, texture, scene]
and two columns [layers=1, layers=4]. Heatmap intensity is the cosine-similarity
projection of each patch feature onto the mean CLIP text embedding for that
property — i.e., "how much property-content is in this patch", which is
independent of how many heads contribute to the sum.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import open_clip
import torch.nn.functional as F

from src.extraction.head_extractor import CLIPHeadExtractor, ExtractionConfig
from src.grouping.textspan import TextSpanGrouper, GroupingConfig, get_property_feature_maps
from src.data.laion_dataset import create_probe_dataset


PROPS = ["shape", "color", "texture", "scene"]


@torch.no_grad()
def compute_maps(probe_images, sample_images, num_last_layers, device):
    ext_cfg = ExtractionConfig(num_last_layers=num_last_layers, device=device)
    grp_cfg = GroupingConfig(num_groups=4, property_names=PROPS, device=device)
    grouper = TextSpanGrouper(ext_cfg, grp_cfg)
    assignments = grouper.assign_heads(probe_images, batch_size=16)
    head_feats = grouper.extractor.extract(sample_images.to(device))

    # TextSpan property maps live in CLIP shared space already.
    text_bank, visual_proj = grouper.materialize_text_directions(assignments)
    prop_maps = get_property_feature_maps(
        head_feats, assignments, PROPS,
        visual_proj=visual_proj, text_bank=text_bank,
    )

    # Project each patch onto the mean text direction for that property
    # (gives a signed scalar intensity that is comparable across properties).
    text_dirs = {
        p: F.normalize(grouper.text_embeddings[p].mean(dim=0), dim=-1)
        for p in PROPS
    }
    maps = {}
    for p in PROPS:
        feats = prop_maps[p].float()            # (B, P, E_shared)
        feats = F.normalize(feats, dim=-1)
        sim = feats @ text_dirs[p]              # (B, P) cosine projection
        maps[p] = sim.cpu().numpy()
    return maps, assignments


def denormalize(img_tensor):
    # Undo CLIP normalization for display
    mean = np.array([0.48145466, 0.4578275, 0.40821073])
    std = np.array([0.26862954, 0.26130258, 0.27577711])
    img = img_tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    return np.clip(img, 0, 1)


def heatmap_overlay(img_np, norms_p, size=224):
    # norms_p: (256,) -> 16x16 -> upscale to 224
    grid = norms_p.reshape(16, 16)
    gmin, gmax = grid.min(), grid.max()
    grid = (grid - gmin) / (gmax - gmin + 1e-8)
    # upscale with torch
    up = F.interpolate(
        torch.from_numpy(grid)[None, None].float(),
        size=(size, size), mode="bilinear", align_corners=False,
    )[0, 0].numpy()
    heat = cm.inferno(up)[..., :3]
    return 0.45 * img_np + 0.55 * heat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/ssd_scratch/akr/data/laion-aesthetics")
    parser.add_argument("--out_dir", default="/ssd_scratch/akr/data/viz")
    parser.add_argument("--num_probe", type=int, default=500)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    _, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    probe = create_probe_dataset(args.data_dir, preprocess, args.num_probe)
    samples = create_probe_dataset(args.data_dir, preprocess, args.num_samples)

    print("Running layers=1 ...")
    maps_L1, _ = compute_maps(probe, samples, 1, args.device)
    print("Running layers=4 ...")
    maps_L4, _ = compute_maps(probe, samples, 4, args.device)

    for i in range(args.num_samples):
        img_np = denormalize(samples[i])
        fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
        for ax in axes.flat: ax.axis("off")
        axes[0, 0].imshow(img_np); axes[0, 0].set_title("layers=1 (L23 only)")
        axes[1, 0].imshow(img_np); axes[1, 0].set_title("layers=4 (L20-23)")
        for j, prop in enumerate(PROPS, start=1):
            axes[0, j].imshow(heatmap_overlay(img_np, maps_L1[prop][i]))
            axes[0, j].set_title(prop)
            axes[1, j].imshow(heatmap_overlay(img_np, maps_L4[prop][i]))
            axes[1, j].set_title(prop)
        plt.tight_layout()
        path = out_dir / f"sample_{i:02d}.png"
        plt.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {path}")

    print(f"\nDone. {args.num_samples} images written to {out_dir}")


if __name__ == "__main__":
    main()
