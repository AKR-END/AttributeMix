"""
Unified training loop for any HDIPAdapter variant.

The loop is model-agnostic: it expects an `HDIPAdapter` (already wrapping
some encoder via `training/models/build_model`) and a yaml config describing
data + training + logging. No variant-specific branching here.
"""

import random
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from training.models import build_model
from utils.data import (
    PropertyShardDataset, ShardGroupedDistributedSampler,
    cfg_dropout_, collate_fn,
)
from utils.logging import fmt_step_line, log_main


def _force_nonreentrant_checkpoint():
    """Patch torch.utils.checkpoint.checkpoint to force use_reentrant=False.
    Reentrant checkpointing has known deadlocks with DDP under accelerate."""
    import torch.utils.checkpoint as ckpt_utils
    _orig_ckpt = ckpt_utils.checkpoint
    def _nr(*args, use_reentrant=False, **kwargs):
        return _orig_ckpt(*args, use_reentrant=use_reentrant, **kwargs)
    ckpt_utils.checkpoint = _nr


def train(cfg: Dict) -> None:
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=True, static_graph=False,
    )
    accelerator = Accelerator(
        mixed_precision=cfg["training"]["mixed_precision"],
        gradient_accumulation_steps=cfg["training"]["grad_accum_steps"],
        log_with=(cfg["logging"]["report_to"]
                  if cfg["logging"]["report_to"] not in (None, "none") else None),
        project_config=ProjectConfiguration(
            project_dir=str(output_dir), logging_dir=str(output_dir / "logs")
        ),
        kwargs_handlers=[ddp_kwargs],
    )
    log_main(accelerator,
             f"Accelerator: {accelerator.num_processes} processes, "
             f"mixed_precision={cfg['training']['mixed_precision']}")
    set_seed(cfg["training"]["seed"])

    # ------------------------------------------------------------------
    # Frozen backbones
    # ------------------------------------------------------------------
    base = cfg["pretrained"]["base_model"]
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    weight_dtype = (torch.float16 if cfg["training"]["mixed_precision"] == "fp16"
                    else torch.bfloat16 if cfg["training"]["mixed_precision"] == "bf16"
                    else torch.float32)
    text_encoder.requires_grad_(False); unet.requires_grad_(False)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)

    if cfg["training"]["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
        try:
            _force_nonreentrant_checkpoint()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Build the variant-specific adapter
    # ------------------------------------------------------------------
    adapter, num_tokens_per_prop = build_model(unet, cfg)
    log_main(accelerator,
             f"Model: type={cfg['model']['type']} "
             f"property_names={cfg['model']['property_names']} "
             f"num_tokens_per_prop={num_tokens_per_prop} "
             f"warm_start={cfg['model'].get('warm_start', True)}")
    log_main(accelerator,
             f"Trainable params: "
             f"{sum(p.numel() for p in adapter.trainable_parameters())/1e6:.2f} M")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    d = cfg["data"]
    dataset = PropertyShardDataset(
        features_dir=d["features_dir"],
        property_names=cfg["model"]["property_names"],
        caption_index_path=d.get("caption_index"),
        max_shards=d.get("max_shards"),
        cache_size=d.get("cache_size", 1),
        shard_pattern=d.get("shard_pattern", "shard_*.pt"),
        exclude_shards=d.get("exclude_shards"),
        use_class_token=d.get("use_class_token", True),
        use_patch_tokens=d.get("use_patch_tokens", True),
    )
    log_main(accelerator, f"Dataset size: {len(dataset):,} | "
             f"tokens/prop: {dataset.tokens_per_property}")

    sampler = ShardGroupedDistributedSampler(
        dataset, num_replicas=accelerator.num_processes,
        rank=accelerator.process_index, shuffle=True,
        seed=cfg["training"]["seed"], drop_last=True,
    )
    loader = DataLoader(
        dataset, batch_size=cfg["training"]["batch_size_per_gpu"],
        sampler=sampler, num_workers=cfg["training"]["num_workers"],
        collate_fn=collate_fn, drop_last=True, pin_memory=True,
        persistent_workers=cfg["training"]["num_workers"] > 0,
    )

    # ------------------------------------------------------------------
    # Optim / lr
    # ------------------------------------------------------------------
    trainable_params = list(adapter.trainable_parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg["training"]["learning_rate"],
        betas=tuple(cfg["training"]["adam_betas"]),
        eps=cfg["training"]["adam_eps"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    lr_scheduler = get_scheduler(
        cfg["training"]["lr_scheduler"], optimizer=optimizer,
        num_warmup_steps=cfg["training"]["lr_warmup_steps"],
        num_training_steps=cfg["training"]["max_train_steps"],
    )

    adapter, optimizer, loader, lr_scheduler = accelerator.prepare(
        adapter, optimizer, loader, lr_scheduler
    )

    if (accelerator.is_main_process
        and cfg["logging"]["report_to"] not in (None, "none")):
        init_kwargs = {}
        if cfg["logging"]["report_to"] == "wandb":
            init_kwargs["wandb"] = {"name": cfg["logging"].get("run_name")}
        accelerator.init_trackers(
            cfg["logging"].get("wandb_project", "hd-clip-gen"),
            config=cfg, init_kwargs=init_kwargs,
        )

    global_step = 0
    if cfg["paths"].get("resume_from"):
        accelerator.load_state(cfg["paths"]["resume_from"])
        try:
            global_step = int(Path(cfg["paths"]["resume_from"]).name.split("-")[-1])
        except Exception:
            pass
        log_main(accelerator,
                 f"Resumed from {cfg['paths']['resume_from']} (step={global_step})")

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
            prop_feats = {p: v.to(accelerator.device) for p, v in batch["prop_feats"].items()}
            latents = batch["vae_latent"].to(accelerator.device, dtype=weight_dtype)
            captions = list(batch["caption"])

            # cfg_dropout_ now returns a per-property BoolTensor mask (no
            # mutation of prop_feats). The mask is applied at the encoder
            # OUTPUT, so dropped properties contribute exactly zero to
            # cross-attn — equivalent to setting that adapter's scale=0.
            drop_mask, captions = cfg_dropout_(
                prop_feats, captions,
                p_drop_image=cfg["training"]["cfg_drop_image"],
                p_drop_text=cfg["training"]["cfg_drop_text"],
                p_drop_per_prop=cfg["training"].get("cfg_drop_per_prop", 0.0),
                subset_schedule=cfg["training"].get("cfg_drop_subset"),
                rng=rng,
            )

            tok = tokenizer(captions, padding="max_length", truncation=True,
                            max_length=tokenizer.model_max_length,
                            return_tensors="pt").to(accelerator.device)
            with torch.no_grad():
                text_embeds = text_encoder(tok.input_ids,
                                           attention_mask=tok.attention_mask)[0]
                text_embeds = text_embeds.to(dtype=weight_dtype)

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (bsz,), device=latents.device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            prop_feats_cast = {k: v.to(dtype=weight_dtype) for k, v in prop_feats.items()}
            noise_pred = adapter(
                noisy_latents, timesteps, text_embeds, prop_feats_cast,
                prop_drop_mask=drop_mask,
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
                accelerator.clip_grad_norm_(trainable_params, cfg["training"]["max_grad_norm"])
            optimizer.step(); lr_scheduler.step(); optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            global_step += 1

            if global_step % log_every == 0:
                all_losses = accelerator.gather(per_sample_loss.detach())
                all_ts = accelerator.gather(timesteps.detach())
                loss_val = all_losses.mean().item()
                if accelerator.is_main_process:
                    def _bucket(mask):
                        return all_losses[mask].mean().item() if mask.any() else float("nan")
                    loss_low = _bucket(all_ts < 333)
                    loss_mid = _bucket((all_ts >= 333) & (all_ts < 667))
                    loss_high = _bucket(all_ts >= 667)
                    print(fmt_step_line(global_step, max_steps, loss_val,
                                        lr_scheduler.get_last_lr()[0],
                                        loss_low, loss_mid, loss_high), flush=True)
                    if cfg["logging"]["report_to"] not in (None, "none"):
                        accelerator.log({
                            "train/loss": loss_val,
                            "train/loss_low_t": loss_low,
                            "train/loss_mid_t": loss_mid,
                            "train/loss_high_t": loss_high,
                            "train/lr": lr_scheduler.get_last_lr()[0],
                        }, step=global_step)

            if global_step % save_every == 0 or global_step == max_steps:
                save_dir = output_dir / f"checkpoint-{global_step}"
                if accelerator.is_main_process:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(adapter)
                    torch.save(unwrapped.state_dict_for_save(), save_dir / "adapter.pt")
                    print(f"  -> saved adapter to {save_dir}", flush=True)
                accelerator.save_state(str(save_dir))

    accelerator.end_training()
