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

    def _build_combined_text_bank(self):
        """Stack all per-property text embeddings into a single bank.

        Returns:
            T: (N_texts, E_shared), L2-normalized
            texts: list[str] of the original prompts (parallel to T)
            labels: list[str] of property name for each prompt (parallel to T)
        """
        texts, labels, embs = [], [], []
        for prop in self.grp_config.property_names:
            for i, t in enumerate(PROPERTY_TEXT_BANK[prop]):
                texts.append(t)
                labels.append(prop)
                embs.append(self.text_embeddings[prop][i])
        T = torch.stack(embs).to(self.device)
        return T, texts, labels

    @torch.no_grad()
    def _collect_head_matrices(self, probe_images, batch_size):
        """Run probe images through the extractor and collect each head's
        patch-averaged, shared-space output matrix M_{l,h} ∈ (N, E_shared).
        """
        N = probe_images.shape[0]
        E_shared = self.visual_proj.shape[1]
        layers = self.extractor.target_layers
        H = self.extractor.num_heads
        head_mats = {
            (li, h): torch.empty(N, E_shared) for li in layers for h in range(H)
        }
        cursor = 0
        for i in range(0, N, batch_size):
            batch = probe_images[i : i + batch_size].to(self.device)
            results = self.extractor.extract(batch)
            B = batch.shape[0]
            for li in layers:
                feats = results[f"layer_{li}"].float()  # (B, H, P, E_v)
                for h in range(H):
                    v = feats[:, h].mean(dim=1) @ self.visual_proj  # (B, E_s)
                    v = F.normalize(v, dim=-1)
                    head_mats[(li, h)][cursor : cursor + B] = v.cpu()
            cursor += B
        return head_mats

    @torch.no_grad()
    def assign_heads(
        self,
        probe_images: torch.Tensor,
        batch_size: int = 32,
        max_basis: int = 4,
        min_variance_frac: float = 0.0,
    ) -> dict:
        """Proper TextSpan: per-head greedy orthogonal text basis selection.

        For each head, iteratively pick text directions that best explain the
        residual variance of the head's output across probe images, then
        Gram-Schmidt the residual against the selected direction.

        Args:
            probe_images: (N, 3, 224, 224) images for probing
            batch_size: batch size for the extractor
            max_basis: maximum number of text directions selected per head
            min_variance_frac: stop early if next direction adds less than
                this fraction of the head's total variance

        Returns:
            dict with:
                "head_assignments": {layer_idx: {head_idx: dominant_property}}
                "head_basis": {(layer_idx, head_idx): [(text_idx, property), ...]}
                "text_bank": list of all prompts used (parallel to text_idx)
                "text_labels": property label per prompt
                "variance_explained": {(layer_idx, head_idx): fraction in [0, 1]}
        """
        T, texts, labels = self._build_combined_text_bank()
        T_cpu = T.cpu()
        head_mats = self._collect_head_matrices(probe_images, batch_size)

        head_basis = {}
        head_assignments = {}
        variance_explained = {}

        for li in self.extractor.target_layers:
            head_assignments[li] = {}
            for h in range(self.extractor.num_heads):
                M = head_mats[(li, h)]  # (N, E_s)
                total_var = float((M ** 2).sum().item()) + 1e-12
                residual = M.clone()
                selected, used = [], set()

                for _ in range(max_basis):
                    # Variance explained by each candidate direction
                    scores = ((residual @ T_cpu.T) ** 2).sum(dim=0)  # (N_texts,)
                    for u in used:
                        scores[u] = -1.0
                    best = int(scores.argmax().item())
                    if scores[best].item() < min_variance_frac * total_var:
                        break
                    selected.append((best, labels[best]))
                    used.add(best)
                    # Gram-Schmidt on the residual against the chosen direction
                    t = T_cpu[best]
                    coef = residual @ t  # (N,)
                    residual = residual - coef.unsqueeze(-1) * t.unsqueeze(0)

                head_basis[(li, h)] = selected
                variance_explained[(li, h)] = 1.0 - float(
                    (residual ** 2).sum().item()
                ) / total_var

                # Dominant property = most common label in basis; ties broken
                # by earliest selection (i.e., highest variance explained).
                if selected:
                    counts = {}
                    for _, lab in selected:
                        counts[lab] = counts.get(lab, 0) + 1
                    max_count = max(counts.values())
                    dominant = next(
                        lab for _, lab in selected if counts[lab] == max_count
                    )
                else:
                    dominant = self.grp_config.property_names[0]
                head_assignments[li][h] = dominant

        return {
            "head_assignments": head_assignments,
            "head_basis": head_basis,
            "text_bank": texts,
            "text_labels": labels,
            "variance_explained": variance_explained,
        }

    @torch.no_grad()
    def materialize_text_directions(self, assignments: dict):
        """Re-encode the saved text bank with the current CLIP text encoder
        and return (T: (N_texts, E_shared), visual_proj: (E_visual, E_shared)).
        Used by downstream code that loaded assignments from JSON.
        """
        texts = assignments["text_bank"]
        tokens = self.tokenizer(texts).to(self.device)
        embs = self.model.encode_text(tokens)
        T = F.normalize(embs, dim=-1)
        return T, self.visual_proj

    def save_assignments(self, assignments: dict, path: str):
        """Save head assignments + text basis to JSON."""
        # Serialize basis / variance with string keys for JSON
        basis_ser = {
            f"{li}_{h}": [[int(t), str(lab)] for t, lab in v]
            for (li, h), v in assignments["head_basis"].items()
        }
        var_ser = {
            f"{li}_{h}": float(v)
            for (li, h), v in assignments["variance_explained"].items()
        }
        save_data = {
            "head_assignments": assignments["head_assignments"],
            "head_basis": basis_ser,
            "variance_explained": var_ser,
            "text_bank": assignments["text_bank"],
            "text_labels": assignments["text_labels"],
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
        """Load head assignments + text basis from JSON."""
        with open(path) as f:
            data = json.load(f)
        data["head_assignments"] = {
            int(k): {int(hk): hv for hk, hv in v.items()}
            for k, v in data["head_assignments"].items()
        }
        if "head_basis" in data:
            data["head_basis"] = {
                (int(k.split("_")[0]), int(k.split("_")[1])): [
                    (int(t), str(lab)) for t, lab in v
                ]
                for k, v in data["head_basis"].items()
            }
        if "variance_explained" in data:
            data["variance_explained"] = {
                (int(k.split("_")[0]), int(k.split("_")[1])): float(v)
                for k, v in data["variance_explained"].items()
            }
        return data


def get_property_feature_maps(
    head_features: dict,
    assignments: dict,
    property_names: list,
    visual_proj: torch.Tensor = None,
    text_bank: torch.Tensor = None,
) -> dict:
    """Per-property spatial feature maps.

    Two code paths:
      - TextSpan (preferred, when assignments has "head_basis"): project each
        patch's per-head output onto the selected property text directions and
        sum across (layer, head, direction). Output lives in CLIP shared space
        (E_shared), not the visual embedding space.
      - Legacy fallback (only "head_assignments" present): sum head features
        from heads with that property label. Output in E_visual.

    Args:
        head_features: {"layer_{i}": (B, H, P, E_visual)} from CLIPHeadExtractor
        assignments: dict produced by TextSpanGrouper.assign_heads (or loaded)
        property_names: list of property names
        visual_proj: (E_visual, E_shared) — required for TextSpan path
        text_bank: (N_texts, E_shared), L2-normalized — required for TextSpan path

    Returns:
        {property_name: Tensor (B, P, E)} — E is E_shared for TextSpan path,
        E_visual for legacy.
    """
    if "head_basis" in assignments and visual_proj is not None and text_bank is not None:
        return _get_property_maps_textspan(
            head_features, assignments, property_names, visual_proj, text_bank
        )
    return _get_property_maps_legacy(head_features, assignments, property_names)


def _get_property_maps_textspan(
    head_features, assignments, property_names, visual_proj, text_bank
):
    head_basis = assignments["head_basis"]
    sample_key = next(iter(head_features))
    B, _, P, _ = head_features[sample_key].shape
    device = head_features[sample_key].device
    dtype = head_features[sample_key].dtype
    E_shared = text_bank.shape[1]

    visual_proj = visual_proj.to(device=device, dtype=dtype)
    text_bank = text_bank.to(device=device, dtype=dtype)

    property_maps = {
        prop: torch.zeros(B, P, E_shared, device=device, dtype=dtype)
        for prop in property_names
    }

    for layer_key, features in head_features.items():
        layer_idx = int(layer_key.split("_")[1])
        feats_shared = features.to(dtype) @ visual_proj  # (B, H, P, E_shared)
        H = feats_shared.shape[1]
        for h in range(H):
            basis = head_basis.get((layer_idx, h), [])
            if not basis:
                continue
            # Group selected directions by property, project once per group
            by_prop = {}
            for t_idx, lab in basis:
                by_prop.setdefault(lab, []).append(t_idx)
            for prop, idxs in by_prop.items():
                if prop not in property_maps:
                    continue
                T_sub = text_bank[idxs]                      # (M, E_shared)
                coefs = feats_shared[:, h] @ T_sub.T         # (B, P, M)
                property_maps[prop] += coefs @ T_sub          # (B, P, E_shared)

    return property_maps


def _get_property_maps_legacy(head_features, assignments, property_names):
    head_map = assignments["head_assignments"]
    sample_key = next(iter(head_features))
    B, _, P, E = head_features[sample_key].shape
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
                property_maps[prop] += features[:, h]
    return property_maps
