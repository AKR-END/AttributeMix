"""
TextSpan Property Grouping.

Assigns each (layer, head) pair in CLIP-ViT to a semantic property group
using the TextSpan method from Gandelsman et al. 2024.

For each head, we measure how strongly its subspace correlates with text
descriptions of different visual properties (shape, color, texture, scene).
Heads are then assigned to the property they best represent.
"""

import json
import torch
import torch.nn.functional as F
import open_clip
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from src.extraction.head_extractor import CLIPHeadExtractor, ExtractionConfig


# Text description banks for each property.
# These are used to compute per-head text-image similarity in each property subspace.
PROPERTY_TEXT_BANK = {
    "shape": [
        "a round object",
        "a square object",
        "a triangular shape",
        "a rectangular object",
        "an elongated shape",
        "a curved shape",
        "a circular outline",
        "a flat surface",
        "sharp edges",
        "smooth contours",
        "an angular shape",
        "a spherical object",
        "a cylindrical shape",
        "an irregular shape",
        "a symmetric shape",
        "a thin object",
        "a thick object",
        "a tall object",
        "a wide object",
        "a compact shape",
        "a pointy shape",
        "a spiral shape",
        "a star shape",
        "a complex geometry",
        "a simple silhouette",
        "an organic form",
        "a geometric pattern",
        "parallel lines",
        "a zigzag pattern",
        "a wavy outline",
    ],
    "color": [
        "a red object",
        "a blue object",
        "a green object",
        "a yellow object",
        "a white object",
        "a black object",
        "a pink object",
        "a purple object",
        "a orange object",
        "a brown object",
        "a gray object",
        "a golden object",
        "a silver object",
        "bright colors",
        "dark colors",
        "pastel colors",
        "vivid saturated colors",
        "muted tones",
        "warm colors",
        "cool colors",
        "a monochrome image",
        "a colorful image",
        "high contrast colors",
        "a gradient of colors",
        "complementary colors",
        "earth tones",
        "neon colors",
        "a teal object",
        "a maroon object",
        "a beige object",
    ],
    "texture": [
        "a rough surface",
        "a smooth surface",
        "a glossy surface",
        "a matte surface",
        "a metallic surface",
        "a wooden texture",
        "a fabric texture",
        "a stone texture",
        "a leather texture",
        "a furry texture",
        "a bumpy surface",
        "a grainy texture",
        "a woven pattern",
        "a knitted texture",
        "a striped pattern",
        "a dotted pattern",
        "a checkered pattern",
        "a cracked surface",
        "a rusty surface",
        "a polished surface",
        "a translucent material",
        "a reflective surface",
        "a frosted texture",
        "a sandy texture",
        "a slimy surface",
        "a feathered texture",
        "a scaly texture",
        "a porous surface",
        "a ribbed texture",
        "a velvety surface",
    ],
    "scene": [
        "an indoor scene",
        "an outdoor scene",
        "a landscape view",
        "a cityscape",
        "a close-up shot",
        "a wide angle view",
        "a top-down view",
        "a side view",
        "a background with sky",
        "a background with trees",
        "a background with water",
        "a background with buildings",
        "a cluttered background",
        "a clean background",
        "a blurred background",
        "a dark environment",
        "a bright environment",
        "natural lighting",
        "artificial lighting",
        "a shadow on the ground",
        "a depth perspective",
        "an object in the foreground",
        "objects in the distance",
        "a flat composition",
        "a centered composition",
        "a symmetrical layout",
        "a crowded scene",
        "an empty space",
        "a foggy atmosphere",
        "a sunny day",
    ],
}


@dataclass
class GroupingConfig:
    num_groups: int = 4
    property_names: list = field(
        default_factory=lambda: ["shape", "color", "texture", "scene"]
    )
    num_probe_images: int = 2000
    device: str = "cuda"


class TextSpanGrouper:
    """Assigns CLIP-ViT heads to semantic property groups via TextSpan."""

    def __init__(
        self,
        extraction_config: ExtractionConfig,
        grouping_config: GroupingConfig,
    ):
        self.ext_config = extraction_config
        self.grp_config = grouping_config
        self.device = grouping_config.device

        # Load CLIP text encoder for encoding property descriptions
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            extraction_config.model_name, pretrained=extraction_config.pretrained
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(extraction_config.model_name)

        # Head extractor
        self.extractor = CLIPHeadExtractor(extraction_config)

        # Visual projection to shared CLIP space: (E_visual, E_shared)
        self.visual_proj = self.model.visual.proj.to(self.device)

        # Compute text embeddings for all properties
        self.text_embeddings = self._encode_text_bank()

    @torch.no_grad()
    def _encode_text_bank(self) -> dict:
        """Encode all text descriptions per property using CLIP text encoder."""
        result = {}
        for prop, texts in PROPERTY_TEXT_BANK.items():
            if prop not in self.grp_config.property_names:
                continue
            tokens = self.tokenizer(texts).to(self.device)
            embeddings = self.model.encode_text(tokens)  # (N_texts, E)
            embeddings = F.normalize(embeddings, dim=-1)
            result[prop] = embeddings
        return result

    @torch.no_grad()
    def compute_head_text_alignment(
        self, images: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute alignment scores between each head's features and each property's
        text descriptions.

        Args:
            images: (B, 3, 224, 224) preprocessed images

        Returns:
            scores: (num_target_layers, num_heads, num_properties) alignment scores
        """
        # Extract per-head features
        results = self.extractor.extract(images)

        num_layers = len(self.extractor.target_layers)
        H = self.extractor.num_heads
        K = len(self.grp_config.property_names)

        scores = torch.zeros(num_layers, H, K, device=self.device)

        for l_idx, layer_key in enumerate(
            [f"layer_{i}" for i in self.extractor.target_layers]
        ):
            per_head = results[layer_key].float()  # (B, H, P, E)

            for h in range(H):
                # Get this head's features, average over patches and batch
                head_feat = per_head[:, h]  # (B, P, E)
                # Global average pool over patches to get a single vector per image
                head_avg = head_feat.mean(dim=1)  # (B, E_visual)
                # Project to shared CLIP space
                head_avg = head_avg @ self.visual_proj  # (B, E_shared)
                head_avg = F.normalize(head_avg, dim=-1)

                for k, prop in enumerate(self.grp_config.property_names):
                    text_emb = self.text_embeddings[prop]  # (N_texts, E_shared)
                    # Cosine similarity: (B, N_texts)
                    sim = torch.matmul(head_avg, text_emb.T)
                    # Average over texts and batch
                    scores[l_idx, h, k] = sim.mean()

        return scores

    @torch.no_grad()
    def assign_heads(
        self,
        probe_images: torch.Tensor,
        batch_size: int = 32,
    ) -> dict:
        """
        Run TextSpan over probe images to assign heads to property groups.

        Args:
            probe_images: (N, 3, 224, 224) images for probing
            batch_size: batch size for processing

        Returns:
            dict with:
                "head_assignments": {layer_idx: {head_idx: property_name}}
                "scores": full alignment score tensor
                "confidence": per-head assignment confidence
        """
        N = probe_images.shape[0]
        all_scores = []

        for i in range(0, N, batch_size):
            batch = probe_images[i : i + batch_size].to(self.device)
            scores = self.compute_head_text_alignment(batch)
            all_scores.append(scores)

        # Average scores across all probe batches
        avg_scores = torch.stack(all_scores).mean(dim=0)  # (L, H, K)

        # Assign each head to its best-scoring property
        best_props = avg_scores.argmax(dim=-1)  # (L, H)

        head_assignments = {}
        confidence = {}
        for l_idx, layer_global_idx in enumerate(self.extractor.target_layers):
            head_assignments[layer_global_idx] = {}
            confidence[layer_global_idx] = {}
            for h in range(self.extractor.num_heads):
                prop_idx = best_props[l_idx, h].item()
                prop_name = self.grp_config.property_names[prop_idx]
                head_assignments[layer_global_idx][h] = prop_name

                # Confidence: ratio of best score to second-best
                sorted_scores = avg_scores[l_idx, h].sort(descending=True).values
                conf = (sorted_scores[0] / (sorted_scores[1] + 1e-8)).item()
                confidence[layer_global_idx][h] = conf

        return {
            "head_assignments": head_assignments,
            "scores": avg_scores.cpu(),
            "confidence": confidence,
        }

    def save_assignments(self, assignments: dict, path: str):
        """Save head assignments to JSON."""
        # Convert tensor scores to list for JSON serialization
        save_data = {
            "head_assignments": assignments["head_assignments"],
            "confidence": assignments["confidence"],
            "scores": assignments["scores"].tolist(),
            "config": {
                "model_name": self.ext_config.model_name,
                "num_last_layers": self.ext_config.num_last_layers,
                "target_layers": self.extractor.target_layers,
                "num_heads": self.extractor.num_heads,
                "num_groups": self.grp_config.num_groups,
                "property_names": self.grp_config.property_names,
            },
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(save_data, f, indent=2)

    @staticmethod
    def load_assignments(path: str) -> dict:
        """Load head assignments from JSON."""
        with open(path) as f:
            data = json.load(f)
        # Convert string keys back to ints
        data["head_assignments"] = {
            int(k): {int(hk): hv for hk, hv in v.items()}
            for k, v in data["head_assignments"].items()
        }
        data["confidence"] = {
            int(k): {int(hk): hv for hk, hv in v.items()}
            for k, v in data["confidence"].items()
        }
        return data


def get_property_feature_maps(
    head_features: dict,
    assignments: dict,
    property_names: list,
) -> dict:
    """
    Given per-head features and head assignments, produce per-property
    spatial feature maps by summing heads assigned to each property.

    Args:
        head_features: dict from CLIPHeadExtractor.extract()
            {"layer_{i}": Tensor (B, H, P, E)}
        assignments: dict with "head_assignments" key
        property_names: list of property names

    Returns:
        dict of {property_name: Tensor (B, P, E)} — summed across
        all (layer, head) pairs assigned to that property.
    """
    head_map = assignments["head_assignments"]
    sample_key = next(iter(head_features))
    B = head_features[sample_key].shape[0]
    P = head_features[sample_key].shape[2]
    E = head_features[sample_key].shape[3]
    device = head_features[sample_key].device
    dtype = head_features[sample_key].dtype

    property_maps = {
        prop: torch.zeros(B, P, E, device=device, dtype=dtype)
        for prop in property_names
    }

    for layer_key, features in head_features.items():
        layer_idx = int(layer_key.split("_")[1])
        if layer_idx not in head_map:
            continue
        for h, prop in head_map[layer_idx].items():
            if prop in property_maps:
                property_maps[prop] += features[:, h]  # (B, P, E)

    return property_maps
