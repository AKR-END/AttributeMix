# M2 Input Specification

Everything M2 needs to know to consume the per-property feature shards produced
by the M1 extraction pipeline and build the Perceiver-Resampler + decoupled
cross-attention adapters on top of them.

---

## 1. File layout

Shards live at `/ssd_scratch/akr/data/features/`:

```
shard_<rank:02d>_<idx:05d>.pt     # 153 shards, ~1.5 GB each
head_assignments.json             # TextSpan metadata (see §10)
```

Each `.pt` file is a Python dict saved with `torch.save`:

```python
{
    "shape":   Tensor (N, 256, 768)   fp16,  # property maps (TextSpan-projected)
    "color":   Tensor (N, 256, 768)   fp16,
    "texture": Tensor (N, 256, 768)   fp16,
    "scene":   Tensor (N, 256, 768)   fp16,
    "latents": Tensor (N, 4, 64, 64)  fp16,  # SD v1.5 VAE latents, pre-scaled
    "keys":    list[str] of length N,        # webdataset __key__ per row
}
```

The row index `i` aligns across all entries: `shape[i]`, `color[i]`, ...,
`latents[i]`, `keys[i]` all refer to the **same image**.

- `N` ≤ 1000 (final shard is partial; currently 68 images)
- Total images: **~152,000**
- Total disk: ~230 GB (stream shards — do not load all at once)

Load pattern:

```python
shard = torch.load(path, map_location="cpu", weights_only=False)
shape_feats   = shard["shape"].float()      # (N, 256, 768)
color_feats   = shard["color"].float()
texture_feats = shard["texture"].float()
scene_feats   = shard["scene"].float()
latents       = shard["latents"].float()    # (N, 4, 64, 64) — already * scaling_factor
keys          = shard["keys"]               # list[str], length N
```

**Latents are pre-scaled.** They've already been multiplied by the VAE's
`scaling_factor` (0.18215 for SD v1.5), so they are ready to be fed to the
UNet as-is. Do **not** scale again. To decode back to an image:
`img = vae.decode(latents / scaling_factor).sample`.

---

## 2. Tensor shape and axis semantics

Per-property tensor: **`(N, 256, 768)`**

| Axis | Size | Meaning |
|---|---|---|
| 0 | N | image index within shard |
| 1 | 256 | patch tokens — ViT-L/14 at 224×224 → **16×16 grid**, CLS dropped. Reshape to `(N, 16, 16, 768)` for 2D. Row-major. |
| 2 | 768 | CLIP **shared vision-text space** dim (`E_shared`). Not ViT's internal 1024-d visual space. |

For any fixed `(n, p)`, the four property vectors correspond to the **same
spatial patch** in the original image. Spatial alignment across properties
is guaranteed.

---

## 3. What's actually in a feature vector

Each `(n, p, :)` vector is the projection of the corresponding image patch's
multi-head CLIP-ViT output onto property-specific text directions selected by
proper TextSpan (Gandelsman et al., 2024). Concretely:

```
shape[n, p, :] = Σ_{l ∈ {20,21,22,23}}          # last 4 ViT-L/14 layers
                 Σ_{h ∈ 0..15}                   # all 16 attention heads
                 Σ_{t ∈ shape-labeled directions in TextSpan basis of (l,h)}
                 ⟨ head_feat[n, l, h, p] @ W_visual_proj , t ⟩ · t
```

- `head_feat[n, l, h, p]` is head `h`'s contribution to the residual stream at
  patch `p` in layer `l`, shape `(1024,)` (ViT's internal dim).
- `W_visual_proj` is CLIP's learned `visual.proj`, `(1024, 768)`.
- `t` is a unit text-embedding selected by greedy orthogonal selection over
  a 120-prompt text bank labeled by property.

The feature is therefore a **CLIP-text-space vector representing the
property-specific content at that patch**. Think of each patch as a mini text
token that encodes what color / shape / etc. information lives at that
spatial location.

---

## 4. Key properties to design against

### 4.1 Already in CLIP text space (`D = 768`)
SD v1.5 cross-attention expects `(B, 77, 768)` from CLIP text. Our resampler
output should also be `(B, Q, 768)`. Consequences:
- No extra projection needed between resampler and UNet K/V.
- Decoupled adapter K/V can be **warm-started** from the UNet's existing text
  K/V projections.
- Property tokens are drop-in replacements for text tokens at cross-attention.

### 4.2 NOT L2-normalized — magnitude encodes localization
Patches with little property content have small-norm vectors; patches with
strong property content have large-norm vectors. **Do not L2-normalize before
the resampler.** Rely on LayerNorm inside the resampler blocks to handle
scale per token, which preserves localization.

### 4.3 Sparse per property
Most patches contribute little to a given property map. Shape concentrates on
object contours, color on saturated regions, texture on patterned surfaces,
scene on backgrounds. Cross-attention queries will naturally ignore
low-magnitude patches.

### 4.4 Properties are semi-orthogonal, not disjoint
TextSpan picks orthogonal directions within each head, but across heads and
properties there is overlap. Two implications:
- `shape[n, p]` and `color[n, p]` share some direction in 768-d space.
- Inference-time cross-image mixing ("shape from A, color from B") will have
  partial interference. Proposal's disentanglement metric quantifies this.

Don't assume strict orthogonality in init or losses.

### 4.5 No CLS / no global pooled token
There is no global image descriptor in the shards. If you want one, mean-pool
the 256 patch tokens or add a learned global query to the resampler that
attends over everything.

### 4.6 Linear in ViT activations
No nonlinearity was applied between ViT attention outputs and the shards.
Pipeline is end-to-end differentiable in principle, though shards are treated
as frozen during M2 training.

---

## 5. Spatial layout details

- Grid: 16 × 16 = 256 patches (no CLS).
- Order: flattened row-major. Patch index `p = row * 16 + col`.
- Reshape: `feats.view(N, 16, 16, 768)` recovers the 2D grid.
- No positional embedding is baked in — ViT's positional info was summed
  across heads and does not survive explicitly. If the resampler benefits
  from position, add learned 2D positional embeddings on the 16×16 grid.

---

## 6. Resampler design notes

Recommended shape contract:

```
Input per property:   (B, 256, 768)
Output per property:  (B, Q, 768)            # Q ∈ {4, 8, 16} per proposal
```

- One resampler per property (4 total), independent weights (per proposal).
- Perceiver-Resampler pattern: Q learned latent queries cross-attend to the
  256 patch tokens.
- Suggested config: 4–6 cross-attention blocks, 8 heads, mlp_ratio 4,
  hidden dim 768. ~2–4 M params per resampler.
- Four resamplers in parallel. Total property tokens per image with Q=8:
  4 × 8 = 32 conditioning tokens per UNet cross-attention layer.

---

## 7. Decoupled cross-attention in SD v1.5

Following IP-Adapter's mechanism:

```
attn_out = text_attn(h, text_tokens)
         + Σ_prop α_prop · prop_attn(h, prop_tokens[prop])
```

- Each `prop_attn` has its own learned K, V projections, shares Q with the UNet.
- 4 properties × (K_proj + V_proj) extra params per UNet cross-attention
  layer — small fraction of the 860 M UNet.
- Scalar `α_prop` can be learned or scheduled (proposal defaults to 1.0 for
  training, manual control at inference for mixing).
- Freeze text_attn. Train only `prop_attn` K/V projections and the four
  resamplers (~35 M trainable per proposal's estimate).

---

## 8. Data loading for training

Straightforward PyTorch dataset:

```python
class PropertyShardDataset(torch.utils.data.Dataset):
    def __init__(self, shard_paths, props=("shape","color","texture","scene")):
        self.paths = shard_paths
        self.props = props
        # Build (shard_idx, local_idx) index; cache shard in __getitem__.
        self.index = []
        for si, p in enumerate(shard_paths):
            n = torch.load(p, map_location="cpu", weights_only=False)[props[0]].shape[0]
            self.index.extend([(si, i) for i in range(n)])
        self._cache = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, li = self.index[i]
        if si not in self._cache:
            self._cache = {si: torch.load(self.paths[si],
                                          map_location="cpu",
                                          weights_only=False)}
        shard = self._cache[si]
        return {p: shard[p][li].float() for p in self.props}
```

Caveat: cache size should be bounded (e.g., LRU of 1–2 shards) because each
shard is 1.5 GB. For SD v1.5 training with batch 2, a simple sequential
shard walker is fine.

---

## 9. Property-mixing inference

Shards support mixing trivially: concatenate property channels from *different*
reference images into one adapter input batch.

```python
# Take shape from image A, color from image B, texture+scene from image C
mix_feats = {
    "shape":   shard_A["shape"][idx_a:idx_a+1],
    "color":   shard_B["color"][idx_b:idx_b+1],
    "texture": shard_C["texture"][idx_c:idx_c+1],
    "scene":   shard_C["scene"][idx_c:idx_c+1],
}
```

Feed each channel through its dedicated resampler, then route to its adapter.
No retraining required.

---

## 10. `head_assignments.json`

The TextSpan metadata used during extraction:

```
config.model_name       = "ViT-L-14"
config.target_layers    = [20, 21, 22, 23]
config.num_heads        = 16
config.num_groups       = 4
config.property_names   = ["shape", "color", "texture", "scene"]

head_assignments        = {layer: {head: dominant_property}}
head_basis              = {"layer_head": [[text_idx, property], ...]}
text_bank               = [list of ~120 prompt strings]
text_labels             = [property name per prompt]
variance_explained      = {"layer_head": fraction in [0,1]}
```

**M2 does not need this file for training** — the projection it defines is
already baked into the shards. It is only useful for:
- Re-running extraction on new images (inference from unseen references).
- Diagnostic inspection of which heads went to which property.
- Debugging property-map quality.

---

## 11. Recreating feature maps for new images at inference

If a reference image is not in the precomputed shards, re-run the extraction
pipeline on just that image. The same `head_assignments.json` produces the
same projection, so cached shards and on-the-fly features are interchangeable.

Entry point: `scripts/extract_features.py` with `--assignments
<path_to_head_assignments.json>` and a small data dir containing the new
reference image(s).

---

## 12. Quick summary card

| Item | Value |
|---|---|
| Properties | 4: shape, color, texture, scene |
| Spatial tokens per image | 256 (16×16, no CLS) |
| Feature dim | 768 (CLIP shared space) |
| Dtype | fp16 |
| Total images | ~152,000 |
| Total shards | ~153 |
| Per-shard size | ~1.5 GB (property maps) + ~32 MB (latents) + negligible (keys) |
| VAE | `runwayml/stable-diffusion-v1-5`, subfolder `vae`, fp16, input 512×512, output (4, 64, 64), pre-scaled by 0.18215 |
| Source | ViT-L/14 OpenAI, last 4 layers, K=4 groups, TextSpan orthogonal basis (≤ 4 dirs / head) |
| Algorithm | Proper TextSpan (Gandelsman et al., 2024) — greedy orthogonal text-basis selection + text-direction projection |

**One-line summary:** *Each property's resampler receives `(B, 256, 768)`
patch-level CLIP-text-space vectors representing the property-specific
content at each spatial patch of the reference image; four such streams
(shape/color/texture/scene) share the same 16×16 grid and can be routed to
decoupled cross-attention adapters on a frozen SD v1.5 UNet.*
