# M2 Training Guide

Everything you need to train the HD-CLIP-Gen M2 adapter stack on the
IIIT cluster (3-4× NVIDIA RTX 2080 Ti, 11 GB each).

---

## 1. One-time environment setup

```bash
source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh
# Use Python 3.11 — requirements.txt is pinned from a 3.11 env
# (contourpy 1.3.3 etc. require >=3.11)
conda create -p /ssd_scratch/eshaansharma/conda_envs/hdclip python=3.11 -y
conda activate /ssd_scratch/eshaansharma/conda_envs/hdclip
# torch==2.7.1+cu118 lives on PyTorch's wheel index, not PyPI
pip install -r /home2/eshaan.sharma/HD-CLIP-Gen/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu118
wandb login   # optional
```

Append `source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh` to your
`~/.bashrc` so pip/HF/torch/conda/wandb caches always land on `/ssd_scratch`.

---

## 2. One-time caption index

Feature shards contain `latents` + `keys` but **not captions**. Build a
`{key: caption}` JSON once from the LAION tars:

```bash
python scripts/build_caption_index.py \
    --data-dir /ssd_scratch/akr/data/laion-aesthetics \
    --out      /ssd_scratch/akr/features/captions.json
```

~15-30 MB, one-time cost (only reads `.txt` side-files, no image decode).
Training still works without it — it just uses empty captions.

---

## 3. Trainable footprint

Frozen: UNet, text encoder. (VAE isn't loaded during training — latents are
already pre-scaled and stored in the feature shards.)

Trainable:
- `PropertyResamplerBank` — 4 × Resampler(depth=4, heads=8, Q=8, dim=768)
  ≈ **~8 M params total**
- `HDAttnProcessor.to_k_ip / to_v_ip` — 4 properties × 2 Linear per cross-attn
  layer × 16 cross-attn layers ≈ **~30-40 M params**

Total trainable: **~35-50 M**, Adam state ≈ 400-600 MB.

---

## 4. VRAM budget per 2080 Ti (11 GB)

| Component | fp16 VRAM |
|---|---|
| UNet weights | 1.7 GB |
| Text encoder weights | 0.25 GB |
| Adapter (fp32 master + fp16 + Adam) | ~1.2 GB |
| Activations @ batch 4, 512², grad-ckpt on | ~6 GB |
| Scratch | ~0.5 GB |
| **Total** | **~9.5 GB** |

Gradient checkpointing on the UNet is mandatory at 512 × 512.

---

## 5. Launch commands

Single-GPU sanity check:

```bash
source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh
accelerate launch --num_processes 1 --mixed_precision fp16 \
    scripts/train_m2.py --config configs/train_m2.yaml
```

Four GPUs on one node:

```bash
source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh
accelerate launch \
    --num_processes 4 \
    --mixed_precision fp16 \
    --multi_gpu \
    scripts/train_m2.py --config configs/train_m2.yaml
```

With `batch_size_per_gpu=4`, `grad_accum_steps=4`, 4 GPUs →
**effective batch = 64**. 50K steps ≈ 3.2 M samples seen (~21 passes over
the 152K shard set). That matches the proposal's ~2-3 day budget.

Three GPUs: drop to `--num_processes 3`, raise `grad_accum_steps` to ~6 to
keep effective batch near 64.

---

## 6. Multi-GPU details

`accelerate.prepare()` wraps `HDIPAdapter` in DDP. Only the
trainable submodules (resampler bank + adapter K/V) participate in allreduce
— the frozen UNet has `requires_grad=False` so DDP skips its parameters.
`accelerator.accumulate()` defers the optimizer step and allreduce until
`grad_accum_steps` microbatches are accumulated. Data is sharded per rank
automatically.

---

## 7. Checkpoints

Saved every `save_every` steps at `${paths.output_dir}/checkpoint-<step>/`:
- `adapter.pt` — trainable state only (small, portable, used by inference)
- accelerator state subdir — full optimizer + RNG, for resume

Resume:

```yaml
# configs/train_m2.yaml
paths:
  resume_from: /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-25000
```

---

## 8. Inference with property mixing

```bash
python scripts/infer_m2.py \
    --config configs/train_m2.yaml \
    --ckpt /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-50000/adapter.pt \
    --prompt "" \
    --shape-source  /ssd_scratch/akr/features/shard_00_00000.pt:42 \
    --color-source  /ssd_scratch/akr/features/shard_00_00000.pt:17 \
    --texture-source /ssd_scratch/akr/features/shard_00_00000.pt:17 \
    --scene-source  /ssd_scratch/akr/features/shard_00_00000.pt:42 \
    --prop-scale shape=1.0 color=0.8 texture=0.6 scene=1.0 \
    --out out.png
```

Omit any `--<prop>-source` to zero that stream. `--prop-scale` lets you dial
each property independently — the knob for the proposal's disentanglement
analysis.

---

## 9. End-to-end run order

1. `source scripts/setup_env.sh` (once per shell)
2. `pip install -r requirements.txt` (once per env)
3. `python scripts/build_caption_index.py --data-dir ... --out ...` (once)
4. `accelerate launch --num_processes 4 --mixed_precision fp16 --multi_gpu scripts/train_m2.py --config configs/train_m2.yaml`
5. `python scripts/infer_m2.py --ckpt ... --shape-source ...` (after training)
