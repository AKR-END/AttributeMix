"""
Decomposition ablation experiments.

Evaluates the quality of head decomposition and TextSpan grouping across:
  - Layer selection: last 1 vs. last 4 layers
  - Group count K: 2, 4, 8
  - Metrics: intra/inter-group cosine similarity, TextSpan confidence,
    disentanglement score

Usage:
    python scripts/run_ablations.py --data_dir /ssd_scratch/akr/data/laion-aesthetics \
        --output_dir /ssd_scratch/akr/data/ablations
"""

import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extraction.head_extractor import CLIPHeadExtractor, ExtractionConfig
from src.grouping.textspan import (
    TextSpanGrouper,
    GroupingConfig,
    PROPERTY_TEXT_BANK,
    get_property_feature_maps,
)


def compute_disentanglement_metrics(
    extractor: CLIPHeadExtractor,
    assignments: dict,
    images: torch.Tensor,
    property_names: list,
    batch_size: int = 16,
) -> dict:
    """
    Compute disentanglement metrics for a given head assignment.

    Metrics:
      - intra_group_sim: average cosine similarity between heads in the same group
      - inter_group_sim: average cosine similarity between heads in different groups
      - disentanglement_score: intra / inter ratio (higher = better separation)
      - assignment_confidence: average confidence of TextSpan assignment
    """
    device = extractor.config.device

    # Collect per-head average features across images
    # Shape: (num_layers * num_heads, E_visual)
    head_features_accum = defaultdict(list)

    for i in range(0, images.shape[0], batch_size):
        batch = images[i : i + batch_size]
        results = extractor.extract(batch)

        for layer_key, feats in results.items():
            layer_idx = int(layer_key.split("_")[1])
            feats_f = feats.float()  # (B, H, P, E)
            for h in range(extractor.num_heads):
                # Average over patches to get per-head representation
                head_avg = feats_f[:, h].mean(dim=1)  # (B, E)
                head_features_accum[(layer_idx, h)].append(head_avg.cpu())

    # Average across all images
    head_vectors = {}
    for key, feat_list in head_features_accum.items():
        all_feats = torch.cat(feat_list, dim=0)  # (N, E)
        head_vectors[key] = F.normalize(all_feats.mean(dim=0), dim=0)

    # Group heads by property
    head_map = assignments["head_assignments"]
    groups = defaultdict(list)
    for layer_idx, heads in head_map.items():
        for h, prop in heads.items():
            if (layer_idx, h) in head_vectors:
                groups[prop].append(head_vectors[(layer_idx, h)])

    # Compute intra-group similarity
    intra_sims = {}
    for prop, vectors in groups.items():
        if len(vectors) < 2:
            intra_sims[prop] = 1.0
            continue
        vecs = torch.stack(vectors)  # (N_h, E)
        sim_matrix = torch.matmul(vecs, vecs.T)
        # Exclude diagonal
        mask = ~torch.eye(len(vectors), dtype=torch.bool)
        intra_sims[prop] = sim_matrix[mask].mean().item()

    # Compute inter-group similarity
    inter_sims = {}
    prop_list = list(groups.keys())
    for i, p1 in enumerate(prop_list):
        for j, p2 in enumerate(prop_list):
            if i >= j:
                continue
            v1 = torch.stack(groups[p1])
            v2 = torch.stack(groups[p2])
            cross_sim = torch.matmul(v1, v2.T).mean().item()
            inter_sims[f"{p1}-{p2}"] = cross_sim

    avg_intra = np.mean(list(intra_sims.values()))
    avg_inter = np.mean(list(inter_sims.values())) if inter_sims else 0.0
    disentanglement = avg_intra / (avg_inter + 1e-8)

    # Average variance-explained by selected text basis per head (new TextSpan).
    # Falls back to empty → 0.0 for legacy assignment files.
    variance_vals = list(assignments.get("variance_explained", {}).values())
    avg_confidence = float(np.mean(variance_vals)) if variance_vals else 0.0

    return {
        "intra_group_sim": intra_sims,
        "inter_group_sim": inter_sims,
        "avg_intra_sim": avg_intra,
        "avg_inter_sim": avg_inter,
        "disentanglement_score": disentanglement,
        "avg_assignment_confidence": avg_confidence,
        "group_sizes": {prop: len(vecs) for prop, vecs in groups.items()},
    }


def run_ablation(
    num_last_layers: int,
    num_groups: int,
    property_names: list,
    probe_images: torch.Tensor,
    eval_images: torch.Tensor,
    device: str,
    output_dir: Path,
):
    """Run a single ablation configuration."""
    config_name = f"layers{num_last_layers}_K{num_groups}"
    print(f"\n{'='*60}")
    print(f"Ablation: {config_name}")
    print(f"  Layers: last {num_last_layers}, Groups: {num_groups}")
    print(f"  Properties: {property_names}")
    print(f"{'='*60}")

    ext_config = ExtractionConfig(
        num_last_layers=num_last_layers,
        device=device,
    )
    grp_config = GroupingConfig(
        num_groups=num_groups,
        property_names=property_names,
        device=device,
    )

    # Run TextSpan
    grouper = TextSpanGrouper(ext_config, grp_config)
    assignments = grouper.assign_heads(probe_images, batch_size=16)

    # Print assignments
    for layer_idx, heads in sorted(assignments["head_assignments"].items()):
        row = " ".join(f"{heads[h][:4]:>4}" for h in range(grouper.extractor.num_heads))
        print(f"  Layer {layer_idx}: {row}")

    # Compute metrics
    metrics = compute_disentanglement_metrics(
        grouper.extractor,
        assignments,
        eval_images,
        property_names,
        batch_size=16,
    )

    print(f"\n  Results:")
    print(f"    Avg intra-group sim: {metrics['avg_intra_sim']:.4f}")
    print(f"    Avg inter-group sim: {metrics['avg_inter_sim']:.4f}")
    print(f"    Disentanglement score: {metrics['disentanglement_score']:.4f}")
    print(f"    Avg confidence: {metrics['avg_assignment_confidence']:.4f}")
    print(f"    Group sizes: {metrics['group_sizes']}")

    # Save
    save_path = output_dir / f"{config_name}.json"
    save_data = {
        "config": config_name,
        "num_last_layers": num_last_layers,
        "num_groups": num_groups,
        "property_names": property_names,
        "metrics": {
            k: v for k, v in metrics.items()
            if k != "scores"  # skip large tensors
        },
        "head_assignments": assignments["head_assignments"],
    }
    # Convert int keys to strings for JSON
    save_data["head_assignments"] = {
        str(k): {str(hk): hv for hk, hv in v.items()}
        for k, v in save_data["head_assignments"].items()
    }
    with open(save_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"  Saved to {save_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Decomposition ablations")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/ssd_scratch/akr/data/laion-aesthetics",
        help="Path to LAION data shards",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/ssd_scratch/akr/data/ablations",
    )
    parser.add_argument(
        "--num_probe",
        type=int,
        default=500,
        help="Number of probe images for TextSpan",
    )
    parser.add_argument(
        "--num_eval",
        type=int,
        default=200,
        help="Number of eval images for disentanglement metrics",
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load probe and eval images
    print("Loading probe images...")
    try:
        from src.data.laion_dataset import create_probe_dataset
        import open_clip
        _, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai"
        )
        probe_images = create_probe_dataset(
            args.data_dir, preprocess, args.num_probe
        )
        eval_images = create_probe_dataset(
            args.data_dir, preprocess, args.num_eval
        )
    except FileNotFoundError:
        print("No LAION data found, using random images for testing.")
        probe_images = torch.randn(args.num_probe, 3, 224, 224)
        eval_images = torch.randn(args.num_eval, 3, 224, 224)

    # Property name configs for different K values
    property_configs = {
        2: ["shape", "color"],
        4: ["shape", "color", "texture", "scene"],
        8: ["shape", "color", "texture", "scene",
            "material", "pose", "lighting", "background"],
    }

    # Add text banks for K=8 extra properties
    if "material" not in PROPERTY_TEXT_BANK:
        PROPERTY_TEXT_BANK["material"] = [
            "a metallic object", "a wooden object", "a glass object",
            "a plastic object", "a ceramic object", "a stone object",
            "a fabric material", "a rubber material", "a paper material",
            "a concrete surface",
        ]
        PROPERTY_TEXT_BANK["pose"] = [
            "facing forward", "facing sideways", "from above",
            "from below", "tilted view", "rotated object",
            "upside down", "leaning", "standing upright", "lying flat",
        ]
        PROPERTY_TEXT_BANK["lighting"] = [
            "bright sunlight", "dim lighting", "warm light",
            "cool light", "dramatic shadows", "soft diffused light",
            "backlit", "side lighting", "overhead lighting", "natural daylight",
        ]
        PROPERTY_TEXT_BANK["background"] = [
            "white background", "dark background", "blurred background",
            "outdoor background", "indoor background", "plain background",
            "complex background", "natural background", "urban background",
            "abstract background",
        ]

    # Run ablations
    all_results = {}

    # Axis 1: Layer selection (last 1 vs last 4) with K=4
    for n_layers in [1, 4]:
        key = f"layers{n_layers}_K4"
        metrics = run_ablation(
            num_last_layers=n_layers,
            num_groups=4,
            property_names=property_configs[4],
            probe_images=probe_images,
            eval_images=eval_images,
            device=args.device,
            output_dir=output_dir,
        )
        all_results[key] = metrics

    # Axis 2: Group count K (2, 4, 8) with last 4 layers
    for K in [2, 8]:  # K=4 already done above
        key = f"layers4_K{K}"
        metrics = run_ablation(
            num_last_layers=4,
            num_groups=K,
            property_names=property_configs[K],
            probe_images=probe_images,
            eval_images=eval_images,
            device=args.device,
            output_dir=output_dir,
        )
        all_results[key] = metrics

    # Summary table
    print(f"\n{'='*60}")
    print("ABLATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<20} {'Intra':>8} {'Inter':>8} {'Disent':>8} {'Conf':>8}")
    print(f"{'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for key, m in all_results.items():
        print(
            f"{key:<20} "
            f"{m['avg_intra_sim']:>8.4f} "
            f"{m['avg_inter_sim']:>8.4f} "
            f"{m['disentanglement_score']:>8.4f} "
            f"{m['avg_assignment_confidence']:>8.4f}"
        )

    # Save summary
    summary_path = output_dir / "summary.json"
    summary = {
        key: {
            "avg_intra_sim": m["avg_intra_sim"],
            "avg_inter_sim": m["avg_inter_sim"],
            "disentanglement_score": m["disentanglement_score"],
            "avg_assignment_confidence": m["avg_assignment_confidence"],
            "group_sizes": m["group_sizes"],
        }
        for key, m in all_results.items()
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
