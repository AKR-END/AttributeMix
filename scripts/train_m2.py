"""
Train the HD-CLIP-Gen M2 adapter stack on top of a frozen SD v1.5.

Multi-GPU via accelerate. Launch with:

    accelerate launch --num_processes 4 --mixed_precision fp16 --multi_gpu \
        scripts/train_m2.py --config configs/train_m2.yaml

Trainable parameters:
  - PropertyResamplerBank (K=4 Perceiver-Resamplers, ~8 M total)
  - K=4 × to_k_ip / to_v_ip Linear layers per cross-attn site (~30-40 M)

Frozen (and not loaded into memory unless needed):
  - UNet  (loaded, no grad)
  - Text encoder (loaded, no grad)
  - VAE   (NOT loaded — latents are already in the shards, pre-scaled)
"""

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from src.m2.dataset import PropertyShardDataset, cfg_dropout_, collate_fn
from src.m2.hd_ip_adapter import HDIPAdapter, install_hd_adapter
from src.m2.resampler import PropertyResamplerBank
from src.m2.sampler import ShardGroupedDistributedSampler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def load_config(path: str):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # DDP kwargs: find_unused_parameters is essential because gradient
    # checkpointing on the UNet can cause some adapter params to not receive
    # gradients on some microbatches (e.g. when the grad-ckpt autograd graph
    # is rebuilt, DDP's hook expectations diverge). Without this flag DDP
    # busy-waits forever in allreduce. static_graph=False is the safer default.
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=True,
        static_graph=False,
    )
    accelerator = Accelerator(
        mixed_precision=cfg["training"]["mixed_precision"],
        gradient_accumulation_steps=cfg["training"]["grad_accum_steps"],
        log_with=(
            cfg["logging"]["report_to"]
            if cfg["logging"]["report_to"] not in (None, "none")
            else None
        ),
        project_config=ProjectConfiguration(
            project_dir=str(output_dir), logging_dir=str(output_dir / "logs")
        ),
        kwargs_handlers=[ddp_kwargs],
    )
    if accelerator.is_main_process:
        print(
            f"Accelerator: {accelerator.num_processes} processes, "
            f"mixed_precision={cfg['training']['mixed_precision']}",
            flush=True,
        )

    set_seed(cfg["training"]["seed"])

    property_names = cfg["adapter"]["property_names"]
    num_queries = cfg["adapter"]["num_queries"]
    num_tokens_per_prop = [num_queries] * len(property_names)

    # ------------------------------------------------------------------
    # Frozen backbones (no VAE needed — latents pre-stored in shards)
    # ------------------------------------------------------------------
    base = cfg["pretrained"]["base_model"]
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    weight_dtype = torch.float16 if cfg["training"]["mixed_precision"] == "fp16" else (
        torch.bfloat16 if cfg["training"]["mixed_precision"] == "bf16" else torch.float32
    )

    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)

    if cfg["training"]["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
        # Force non-reentrant checkpointing. Reentrant mode has known deadlocks
        # with DDP (each microbatch rebuilds autograd hooks in a different
        # order across ranks). Non-reentrant uses saved-tensors hooks and
        # plays nicely with DDP. Safe no-op if diffusers already defaults
        # to non-reentrant internally.
        try:
            from functools import partial
            import torch.utils.checkpoint as ckpt_utils
            # Monkeypatch: any checkpoint call without explicit use_reentrant
            # gets forced to False. This is heavy-handed but targeted.
            _orig_ckpt = ckpt_utils.checkpoint

            def _nonreentrant_ckpt(*args, use_reentrant=False, **kwargs):
                return _orig_ckpt(*args, use_reentrant=use_reentrant, **kwargs)

            ckpt_utils.checkpoint = _nonreentrant_ckpt
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Trainable parts
    # ------------------------------------------------------------------
    resampler_bank = PropertyResamplerBank(
        property_names=property_names,
        dim=unet.config.cross_attention_dim,
        depth=cfg["adapter"]["resampler_depth"],
        heads=cfg["adapter"]["resampler_heads"],
        num_queries=num_queries,
        ff_mult=cfg["adapter"]["resampler_ff_mult"],
    )

    adapter_modules = install_hd_adapter(
        unet,
        property_names=property_names,
        num_tokens_per_prop=num_tokens_per_prop,
        scale=cfg["adapter"]["scale"],
        warm_start=cfg["adapter"]["warm_start"],
    )

    adapter = HDIPAdapter(
        unet=unet, resampler_bank=resampler_bank, adapter_modules=adapter_modules
    )
    if accelerator.is_main_process:
        n_train = sum(p.numel() for p in adapter.trainable_parameters())
        print(f"Trainable params: {n_train/1e6:.2f} M", flush=True)

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    d = cfg["data"]
    dataset = PropertyShardDataset(
        features_dir=d["features_dir"],
        property_names=property_names,
        caption_index_path=d.get("caption_index"),
        max_shards=d.get("max_shards"),
        cache_size=d.get("cache_size", 2),
        shard_pattern=d.get("shard_pattern", "shard_*.pt"),
        exclude_shards=d.get("exclude_shards"),
    )
    if accelerator.is_main_process:
        print(f"Dataset size: {len(dataset):,}", flush=True)
        sample = dataset[0]
        print(
            f"  sample latent shape: {tuple(sample['vae_latent'].shape)}, "
            f"dtype float; key: {sample['key']!r}; "
            f"caption: {sample['caption'][:60]!r}",
            flush=True,
        )

    # Shard-grouped sampler: each rank sees a disjoint stripe of shards, and
    # iterates shards in shuffled order (rows inside a shard shuffled too).
    # Keeps cache hit rate ~99% with cache_size=1 per worker.
    sampler = ShardGroupedDistributedSampler(
        dataset,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        shuffle=True,
        seed=cfg["training"]["seed"],
        drop_last=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size_per_gpu"],
        sampler=sampler,                    # replaces shuffle=True
        num_workers=cfg["training"]["num_workers"],
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True,
        persistent_workers=cfg["training"]["num_workers"] > 0,
    )

    # ------------------------------------------------------------------
    # Optimizer / lr scheduler
    # ------------------------------------------------------------------
    # Capture the trainable param list ONCE before accelerator.prepare wraps
    # the adapter in DDP. After prepare, `adapter.trainable_parameters` lives
    # on `adapter.module`, not on the DDP wrapper — reusing this list avoids
    # having to reach through the wrapper from every site in the loop.
    trainable_params = list(adapter.trainable_parameters())

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg["training"]["learning_rate"],
        betas=tuple(cfg["training"]["adam_betas"]),
        eps=cfg["training"]["adam_eps"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    lr_scheduler = get_scheduler(
        cfg["training"]["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=cfg["training"]["lr_warmup_steps"],
        num_training_steps=cfg["training"]["max_train_steps"],
    )

    adapter, optimizer, loader, lr_scheduler = accelerator.prepare(
        adapter, optimizer, loader, lr_scheduler
    )

    if (
        accelerator.is_main_process
        and cfg["logging"]["report_to"] not in (None, "none")
    ):
        init_kwargs = {}
        if cfg["logging"]["report_to"] == "wandb":
            init_kwargs["wandb"] = {"name": cfg["logging"].get("run_name")}
        accelerator.init_trackers(
            cfg["logging"].get("wandb_project", "hd-clip-gen"),
            config=cfg,
            init_kwargs=init_kwargs,
        )

    # Optional resume
    global_step = 0
    if cfg["paths"].get("resume_from"):
        accelerator.load_state(cfg["paths"]["resume_from"])
        try:
            global_step = int(Path(cfg["paths"]["resume_from"]).name.split("-")[-1])
        except Exception:
            pass
        if accelerator.is_main_process:
            print(f"Resumed from {cfg['paths']['resume_from']} (step={global_step})")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    rng = random.Random(cfg["training"]["seed"] + accelerator.process_index)
    max_steps = cfg["training"]["max_train_steps"]
    log_every = cfg["logging"]["log_every"]
    save_every = cfg["logging"]["save_every"]

    adapter.train()
    epoch = 0
    sampler.set_epoch(epoch)
    loader_iter = iter(loader)
    while global_step < max_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            loader_iter = iter(loader)
            batch = next(loader_iter)

        with accelerator.accumulate(adapter):
            prop_feats = {
                p: v.to(accelerator.device) for p, v in batch["prop_feats"].items()
            }
            # Latents are already * scaling_factor per docs/M2_INPUT.md
            latents = batch["vae_latent"].to(accelerator.device, dtype=weight_dtype)
            captions = list(batch["caption"])

            # CFG dropout — produces per-sample, per-property bool masks.
            # The mask is applied AFTER the resampler in HDIPAdapter, so
            # dropped samples contribute literally zero K/V to cross-attn
            # (no bias-driven null-token leak) and gradients to dropped
            # property params from those samples are exactly zero.
            B = next(iter(prop_feats.values())).shape[0]
            drop_mask, captions = cfg_dropout_(
                captions=captions,
                property_names=property_names,
                batch_size=B,
                p_drop_image=cfg["training"]["cfg_drop_image"],
                p_drop_text=cfg["training"]["cfg_drop_text"],
                p_drop_per_prop=cfg["training"].get("cfg_drop_per_prop", 0.0),
                subset_schedule=cfg["training"].get("cfg_drop_subset"),
                rng=rng,
            )
            drop_mask = {
                p: m.to(accelerator.device) for p, m in drop_mask.items()
            }

            # Text encode (frozen)
            tok = tokenizer(
                captions,
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            ).to(accelerator.device)
            with torch.no_grad():
                text_embeds = text_encoder(
                    tok.input_ids, attention_mask=tok.attention_mask
                )[0]
                text_embeds = text_embeds.to(dtype=weight_dtype)

            # DDPM noise / timestep / noisy latents
            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (bsz,),
                device=latents.device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            prop_feats_cast = {
                k: v.to(dtype=weight_dtype) for k, v in prop_feats.items()
            }
            noise_pred = adapter(
                noisy_latents,
                timesteps,
                text_embeds,
                prop_feats_cast,
                drop_mask=drop_mask,
            )

            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(
                    f"Unknown prediction type {noise_scheduler.config.prediction_type}"
                )

            per_sample_loss = F.mse_loss(
                noise_pred.float(), target.float(), reduction="none"
            ).mean(dim=[1, 2, 3])
            loss = per_sample_loss.mean()

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(
                    trainable_params, cfg["training"]["max_grad_norm"]
                )
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            global_step += 1

            if global_step % log_every == 0:
                # gather is a collective — every rank must call it, so it lives
                # outside the is_main_process guard. Wrapping it in that guard
                # deadlocks NCCL (rank 0 enters all-gather, others never do).
                all_losses = accelerator.gather(per_sample_loss.detach())
                all_ts = accelerator.gather(timesteps.detach())
                loss_val = all_losses.mean().item()
                if accelerator.is_main_process:
                    # Bin by timestep: low = [0,333), mid = [333,667), high = [667,1000)
                    def _bucket(mask):
                        return all_losses[mask].mean().item() if mask.any() else float("nan")
                    loss_low = _bucket(all_ts < 333)
                    loss_mid = _bucket((all_ts >= 333) & (all_ts < 667))
                    loss_high = _bucket(all_ts >= 667)
                    print(
                        f"step {global_step:>6d}/{max_steps} | "
                        f"loss {loss_val:.4f} | "
                        f"t<333 {loss_low:.3f} t<667 {loss_mid:.3f} t>=667 {loss_high:.3f} | "
                        f"lr {lr_scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                    if cfg["logging"]["report_to"] not in (None, "none"):
                        accelerator.log(
                            {
                                "train/loss": loss_val,
                                "train/loss_low_t": loss_low,
                                "train/loss_mid_t": loss_mid,
                                "train/loss_high_t": loss_high,
                                "train/lr": lr_scheduler.get_last_lr()[0],
                            },
                            step=global_step,
                        )

            if global_step % save_every == 0 or global_step == max_steps:
                save_dir = output_dir / f"checkpoint-{global_step}"
                if accelerator.is_main_process:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(adapter)
                    torch.save(
                        unwrapped.state_dict_for_save(), save_dir / "adapter.pt"
                    )
                    print(f"  -> saved adapter to {save_dir}", flush=True)
                accelerator.save_state(str(save_dir))

    accelerator.end_training()


if __name__ == "__main__":
    main()
