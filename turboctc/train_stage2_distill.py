"""Stage 2: Offline LLM Knowledge Distillation (Section 3.2).

Trains the pre-trained Conformer-CTC encoder jointly with an auxiliary 4-layer
AED Transformer decoder sharing the frozen teacher LLM output projection
(e.g. `ibm-granite/granite-4.1-3b-base` or `ibm-granite/granite-4.2-3b`):
  - Combined loss: 0.3 * L_CTC + 0.7 * L_distill (top-10 KL divergence).
  - Supports T4/Colab (`fp16` + `GradScaler`, `grad_accum_steps`, `.tar` shards,
    `TeacherTopKStore` SQLite lookup, validation WER eval, and auto-resume).
  - Discards the AED decoder on export and saves only the improved CTC encoder.
"""

import argparse
import copy
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader

from turboctc.config import BaseTrainConfig, DistillTrainConfig, TurboCTCConfig
from turboctc.data import (
    BalancedDurationBatchSampler,
    BucketedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    TeacherTopKStore,
    WebDatasetTarStreamDataset,
    collate_ctc_batch,
)
from turboctc.distill import AuxiliaryAEDDecoder, GraniteDistillationWrapper
from turboctc.features import AcousticFrontend, SpecAugment
from turboctc.model import GraniteTurboCTC
from turboctc.optim import (
    build_plateau_linear_scheduler,
    partition_parameters_for_adamw,
)
from turboctc.text import IndonesianBPETokenizer
from turboctc.train_stage1_base import (
    _build_val_batches,
    _compute_blank_ratio,
    _enable_line_buffering,
    _format_duration,
    _init_loggers,
    _log,
    _log_metrics,
    _resolve_amp,
    _setup_ddp,
    evaluate_validation,
)


def _load_teacher_head(
    head_path: Optional[str],
    distill_cfg: DistillTrainConfig,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int, int]:
    if not head_path or not os.path.exists(head_path):
        return None, None, 1, 0
    payload = torch.load(head_path, map_location="cpu", weights_only=True)
    weight = payload["weight"]
    bias = payload.get("bias")
    distill_cfg.teacher_vocab_size = int(weight.shape[0])
    distill_cfg.teacher_hidden_size = int(weight.shape[1])
    bos_id = int(payload.get("bos_token_id", 1))
    pad_id = int(payload.get("pad_token_id", 0))
    return weight, bias, bos_id, pad_id


def _build_stage2_train_loader(
    model_cfg: TurboCTCConfig,
    distill_cfg: DistillTrainConfig,
    base_cfg: BaseTrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    teacher_store: Optional[TeacherTopKStore],
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, Any, bool, int]:
    grad_accum = max(1, distill_cfg.grad_accum_steps)
    pin_mem = distill_cfg.pin_memory and torch.cuda.is_available()

    if distill_cfg.shard_urls:
        stream_ds = WebDatasetTarStreamDataset(
            shard_urls=distill_cfg.shard_urls,
            sample_rate=model_cfg.sample_rate,
            max_batch_duration_sec=distill_cfg.max_batch_duration_sec,
            min_duration_sec=distill_cfg.min_duration_sec,
            max_duration_sec=distill_cfg.max_duration_sec,
            filter_ctc_invalid=distill_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=distill_cfg.ctc_max_length_ratio,
            tokenizer=tokenizer,
            shuffle_buffer_size=distill_cfg.shuffle_buffer_size,
            bucket_pool_size=distill_cfg.bucket_pool_size,
            noise_prob=base_cfg.noise_prob,
            noise_snr_range=base_cfg.noise_snr_range,
            rank=rank,
            world_size=world_size,
            infinite=False,
            teacher_store=teacher_store,
            require_teacher=(teacher_store is not None),
        )
        loader = DataLoader(stream_ds, batch_size=None, num_workers=distill_cfg.num_workers, pin_memory=pin_mem)
        if distill_cfg.steps_per_epoch:
            est_steps_per_epoch = distill_cfg.steps_per_epoch
        elif teacher_store is not None:
            n_utt = teacher_store.count()
            est_micro = max(1, math.ceil(n_utt * 4.0 / max(1.0, distill_cfg.max_batch_duration_sec) / world_size))
            est_steps_per_epoch = max(1, math.ceil(est_micro / grad_accum))
        else:
            est_steps_per_epoch = 100
        return loader, stream_ds, True, est_steps_per_epoch

    if distill_cfg.smoke_test or distill_cfg.manifest_path is None:
        dataset = SyntheticSmokeDataset(
            num_samples=16,
            sample_rate=model_cfg.sample_rate,
            ctc_vocab_size=model_cfg.vocab_size,
            teacher_vocab_size=distill_cfg.teacher_vocab_size,
            teacher_top_k=distill_cfg.top_k_tokens,
            include_distill=True,
            noise_prob=base_cfg.noise_prob,
        )
        max_dur = min(distill_cfg.max_batch_duration_sec, 10.0)
    else:
        dataset = ManifestDataset(
            manifest_path=distill_cfg.manifest_path,
            sample_rate=model_cfg.sample_rate,
            noise_prob=base_cfg.noise_prob,
            noise_snr_range=base_cfg.noise_snr_range,
            min_duration_sec=distill_cfg.min_duration_sec,
            max_duration_sec=distill_cfg.max_duration_sec,
            filter_ctc_invalid=distill_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=distill_cfg.ctc_max_length_ratio,
            tokenizer=tokenizer,
            teacher_store=teacher_store,
            require_teacher=True,
        )
        max_dur = distill_cfg.max_batch_duration_sec

    micro_per_epoch = (
        distill_cfg.steps_per_epoch * grad_accum
        if distill_cfg.steps_per_epoch
        else (2 * grad_accum if distill_cfg.smoke_test else None)
    )
    if distill_cfg.use_bucketed_sampler and not distill_cfg.smoke_test:
        sampler = BucketedDurationBatchSampler(
            records=dataset.records,
            max_batch_duration_sec=max_dur,
            num_batches=micro_per_epoch,
            rank=rank,
            world_size=world_size,
        )
    else:
        sampler = BalancedDurationBatchSampler(
            records=dataset.records,
            max_batch_duration_sec=max_dur,
            alpha=distill_cfg.balance_alpha,
            num_batches=micro_per_epoch,
            rank=rank,
            world_size=world_size,
        )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_ctc_batch,
        num_workers=distill_cfg.num_workers,
        pin_memory=pin_mem,
    )
    steps_per_epoch = distill_cfg.steps_per_epoch or max(1, math.ceil(len(sampler) / grad_accum))
    return loader, sampler, False, steps_per_epoch


def _save_stage2_resume_checkpoint(
    path: str,
    raw_wrapper: GraniteDistillationWrapper,
    model_cfg: TurboCTCConfig,
    distill_cfg: DistillTrainConfig,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[Any],
    global_step: int,
    epoch: int,
    best_val_wer: float,
) -> None:
    payload: Dict[str, Any] = {
        "wrapper_state_dict": raw_wrapper.state_dict(),
        "model_state_dict": raw_wrapper.encoder.state_dict(),
        "model_config": model_cfg,
        "distill_config": distill_cfg,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "best_val_wer": best_val_wer,
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _save_stage2_encoder_checkpoint(
    path: str,
    encoder: GraniteTurboCTC,
    model_cfg: TurboCTCConfig,
    distill_cfg: DistillTrainConfig,
    global_step: int,
    best_val_wer: float,
) -> None:
    tmp_path = f"{path}.tmp"
    torch.save(
        {
            "model_state_dict": encoder.state_dict(),
            "model_config": model_cfg,
            "distill_config": distill_cfg,
            "global_step": global_step,
            "best_val_wer": best_val_wer,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def train_stage2(
    model_cfg: Optional[TurboCTCConfig] = None,
    distill_cfg: Optional[DistillTrainConfig] = None,
    base_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    """Run Stage 2 LLM knowledge distillation and export only the distilled CTC encoder."""
    _enable_line_buffering()
    model_cfg = copy.deepcopy(model_cfg or TurboCTCConfig())
    distill_cfg = copy.deepcopy(distill_cfg or DistillTrainConfig())
    base_cfg = copy.deepcopy(base_cfg or BaseTrainConfig())

    device, rank, world_size, is_ddp = _setup_ddp(distill_cfg.device)
    is_main = rank == 0
    if is_main:
        os.makedirs(distill_cfg.output_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    amp_enabled, amp_dtype, scaler = _resolve_amp(device, distill_cfg.use_amp, distill_cfg.amp_dtype)

    if distill_cfg.stage1_ckpt is not None and os.path.exists(distill_cfg.stage1_ckpt):
        ckpt = torch.load(distill_cfg.stage1_ckpt, map_location="cpu", weights_only=False)
        model_cfg = copy.deepcopy(ckpt.get("model_config", model_cfg))
        encoder = GraniteTurboCTC(model_cfg)
        encoder.load_state_dict(ckpt["model_state_dict"])
        if is_main:
            s1_step = ckpt.get("global_step", "?")
            s1_wer = ckpt.get("best_val_wer")
            s1_wer_str = f"{float(s1_wer):.4f}" if isinstance(s1_wer, (int, float)) and math.isfinite(s1_wer) else "N/A"
            _log(
                f"[Stage 2] Loaded Stage 1 encoder from {distill_cfg.stage1_ckpt} "
                f"(stage1_step={s1_step}, stage1_best_wer={s1_wer_str}, vocab={model_cfg.vocab_size})"
            )
    else:
        encoder = GraniteTurboCTC(model_cfg)
        if is_main:
            if distill_cfg.stage1_ckpt is not None:
                _log(
                    f"[Stage 2 WARNING] Stage 1 checkpoint not found at {distill_cfg.stage1_ckpt}; "
                    f"initializing encoder from scratch."
                )
            else:
                _log("[Stage 2] No stage1_ckpt provided; initializing encoder from scratch.")

    tokenizer: Optional[IndonesianBPETokenizer] = None
    if distill_cfg.tokenizer_path:
        tokenizer = IndonesianBPETokenizer(distill_cfg.tokenizer_path, blank_id=model_cfg.blank_id)
        if tokenizer.vocab_size != model_cfg.vocab_size and distill_cfg.stage1_ckpt is None:
            if is_main:
                _log(
                    f"[Stage 2] Updating model_cfg.vocab_size {model_cfg.vocab_size} -> "
                    f"{tokenizer.vocab_size} to match tokenizer."
                )
            model_cfg.vocab_size = tokenizer.vocab_size
            encoder = GraniteTurboCTC(model_cfg)
        elif is_main:
            _log(f"[Stage 2] Loaded tokenizer from {distill_cfg.tokenizer_path} (vocab_size={tokenizer.vocab_size})")

    if distill_cfg.encoder_dim is None:
        distill_cfg.encoder_dim = model_cfg.hidden_dim

    frozen_weight, frozen_bias, bos_id, pad_id = _load_teacher_head(
        distill_cfg.teacher_head_path, distill_cfg
    )
    if is_main:
        if frozen_weight is not None:
            _log(
                f"[Stage 2] Loaded frozen teacher head from {distill_cfg.teacher_head_path} "
                f"(vocab={distill_cfg.teacher_vocab_size}, hidden={distill_cfg.teacher_hidden_size}, "
                f"bias={frozen_bias is not None}, bos_id={bos_id}, pad_id={pad_id})"
            )
        elif distill_cfg.teacher_head_path:
            _log(
                f"[Stage 2 WARNING] Teacher head not found at {distill_cfg.teacher_head_path}; "
                f"using random frozen lm_head (vocab={distill_cfg.teacher_vocab_size}, "
                f"hidden={distill_cfg.teacher_hidden_size})."
            )
        else:
            _log(
                f"[Stage 2] No teacher_head_path provided; using random frozen lm_head "
                f"(vocab={distill_cfg.teacher_vocab_size}, hidden={distill_cfg.teacher_hidden_size})."
            )

    aed_decoder = AuxiliaryAEDDecoder(
        distill_cfg,
        frozen_output_weight=frozen_weight,
        frozen_output_bias=frozen_bias,
        bos_token_id=bos_id,
        pad_token_id=pad_id,
    )
    raw_wrapper = GraniteDistillationWrapper(encoder, aed_decoder, distill_cfg).to(device)

    spec_aug = SpecAugment(
        freq_mask_max=base_cfg.freq_mask_max,
        freq_mask_num_choices=base_cfg.freq_mask_num_choices,
        freq_mask_skip_prob=base_cfg.freq_mask_skip_prob,
        time_mask_max=base_cfg.time_mask_max,
        time_mask_max_ratio=base_cfg.time_mask_max_ratio,
    )
    frontend = AcousticFrontend(
        sample_rate=model_cfg.sample_rate,
        n_mels=model_cfg.n_mels,
        n_fft=model_cfg.n_fft,
        win_length=model_cfg.win_length,
        hop_length=model_cfg.hop_length,
        frame_stack=model_cfg.frame_stack,
        spec_augment=spec_aug,
        causal=model_cfg.causal,
    ).to(device)

    teacher_store = (
        TeacherTopKStore(distill_cfg.teacher_topk_path, read_only=True)
        if distill_cfg.teacher_topk_path
        else None
    )
    if is_main:
        if teacher_store is not None:
            t_count = teacher_store.count()
            t_meta = teacher_store.get_metadata()
            meta_parts = []
            if t_meta.get("model_name"):
                meta_parts.append(f"model={t_meta['model_name']}")
            if t_meta.get("top_k"):
                meta_parts.append(f"top_k={t_meta['top_k']}")
            meta_suffix = f", {', '.join(meta_parts)}" if meta_parts else ""
            _log(
                f"[Stage 2] Opened teacher top-K DB: {distill_cfg.teacher_topk_path} "
                f"({t_count} utterances{meta_suffix})"
            )
        else:
            _log("[Stage 2] No teacher_topk_path provided (using synthetic/inline teacher targets).")

    loader, sampler_or_ds, is_stream, steps_per_epoch = _build_stage2_train_loader(
        model_cfg=model_cfg,
        distill_cfg=distill_cfg,
        base_cfg=base_cfg,
        tokenizer=tokenizer,
        teacher_store=teacher_store,
        rank=rank,
        world_size=world_size,
    )
    total_steps = max(1, distill_cfg.epochs * steps_per_epoch)

    # Separate parameter groups for Encoder and AED Decoder
    enc_groups = partition_parameters_for_adamw(raw_wrapper.encoder)
    dec_groups = partition_parameters_for_adamw(raw_wrapper.aed_decoder)

    adamw_param_groups = []
    enc_lr_group_idx: Optional[int] = None
    dec_lr_group_idx: Optional[int] = None
    for key, wd in [("decay", distill_cfg.weight_decay), ("no_decay", 0.0)]:
        if enc_groups[key]:
            if enc_lr_group_idx is None:
                enc_lr_group_idx = len(adamw_param_groups)
            adamw_param_groups.append(
                {"params": enc_groups[key], "lr": distill_cfg.encoder_max_lr, "weight_decay": wd}
            )
        if dec_groups[key]:
            if dec_lr_group_idx is None:
                dec_lr_group_idx = len(adamw_param_groups)
            adamw_param_groups.append(
                {"params": dec_groups[key], "lr": distill_cfg.decoder_max_lr, "weight_decay": wd}
            )

    optimizer = AdamW(
        adamw_param_groups,
        lr=distill_cfg.decoder_max_lr,
        betas=distill_cfg.adamw_betas,
        eps=distill_cfg.adamw_eps,
    )
    scheduler = build_plateau_linear_scheduler(
        optimizer,
        initial_lr=1.0,
        final_lr=0.0,
        total_steps=total_steps,
        plateau_fraction=0.0,
    )

    start_epoch = 0
    global_step = 0
    best_val_wer = float("inf")
    last_ckpt_path = os.path.join(distill_cfg.output_dir, "last.pt")
    resume_path: Optional[str] = None
    if distill_cfg.resume_from == "auto":
        if os.path.exists(last_ckpt_path):
            resume_path = last_ckpt_path
    elif distill_cfg.resume_from:
        resume_path = distill_cfg.resume_from

    if resume_path is not None and os.path.exists(resume_path):
        r_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_wrapper.load_state_dict(r_ckpt["wrapper_state_dict"])
        if "optimizer_state_dict" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in r_ckpt:
            scheduler.load_state_dict(r_ckpt["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in r_ckpt:
            scaler.load_state_dict(r_ckpt["scaler_state_dict"])
        global_step = int(r_ckpt.get("global_step", 0))
        start_epoch = int(r_ckpt.get("epoch", 0))
        best_val_wer = float(r_ckpt.get("best_val_wer", float("inf")))
        prev_distill_cfg = r_ckpt.get("distill_config")
        if distill_cfg.comet_experiment_key is None and prev_distill_cfg is not None:
            distill_cfg.comet_experiment_key = getattr(prev_distill_cfg, "comet_experiment_key", None)
        if is_main:
            best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
            _log(
                f"[Stage 2] Resumed from {resume_path} at epoch={start_epoch}/{distill_cfg.epochs}, "
                f"step={global_step}/{total_steps}, best_val_wer={best_wer_str}"
            )
    elif is_main:
        if distill_cfg.resume_from == "auto":
            _log(f"[Stage 2] No resume checkpoint at {last_ckpt_path}; starting fresh.")
        elif distill_cfg.resume_from:
            _log(f"[Stage 2 WARNING] Resume checkpoint not found at {distill_cfg.resume_from}; starting fresh.")

    wrapper: nn.Module = (
        DDP(raw_wrapper, device_ids=[device.index])
        if is_ddp and device.type == "cuda"
        else (DDP(raw_wrapper) if is_ddp else raw_wrapper)
    )

    tb_writer, comet_exp = _init_loggers(distill_cfg, model_cfg, is_main)
    jsonl_path = os.path.join(distill_cfg.output_dir, "metrics.jsonl")
    val_batches = _build_val_batches(model_cfg, distill_cfg, tokenizer) if is_main else []
    best_ckpt_path = os.path.join(distill_cfg.output_dir, "best_wer.pt")

    grad_accum = max(1, distill_cfg.grad_accum_steps)
    if is_main:
        enc_params = sum(p.numel() for p in raw_wrapper.encoder.parameters())
        dec_train_params = sum(p.numel() for p in raw_wrapper.aed_decoder.parameters() if p.requires_grad)
        dec_frozen_params = sum(p.numel() for p in raw_wrapper.aed_decoder.parameters() if not p.requires_grad)
        _log(
            f"[Stage 2] Model: enc={enc_params/1e6:.2f}M, dec_trainable={dec_train_params/1e6:.2f}M, "
            f"dec_frozen={dec_frozen_params/1e6:.2f}M (layers={distill_cfg.decoder_layers}, "
            f"dim={distill_cfg.decoder_dim}, heads={distill_cfg.decoder_heads}, top_k={distill_cfg.top_k_tokens})"
        )
        _log(
            f"[Stage 2] Runtime: device={device}, ddp={is_ddp}(world={world_size}), "
            f"amp={amp_enabled}({amp_dtype}), output_dir={distill_cfg.output_dir}"
        )
        est_tag = " (estimated)" if (is_stream and not distill_cfg.steps_per_epoch) else ""
        _log(
            f"[Stage 2] Optim: epochs={distill_cfg.epochs}, steps_per_epoch={steps_per_epoch}{est_tag}, "
            f"total_steps={total_steps}, grad_accum={grad_accum}, max_batch_dur={distill_cfg.max_batch_duration_sec}s, "
            f"enc_lr={distill_cfg.encoder_max_lr:.2e}, dec_lr={distill_cfg.decoder_max_lr:.2e}, "
            f"weights=(ctc={distill_cfg.ctc_loss_weight}, distill={distill_cfg.distill_loss_weight}), "
            f"grad_clip={distill_cfg.grad_clip_norm}"
        )
        if is_stream:
            n_shards = len(getattr(sampler_or_ds, "shards", []))
            _log(
                f"[Stage 2] Data: WebDatasetTarStream ({n_shards} shards, "
                f"shuffle_buf={distill_cfg.shuffle_buffer_size}, bucket_pool={distill_cfg.bucket_pool_size}, "
                f"num_workers={distill_cfg.num_workers})"
            )
        elif distill_cfg.smoke_test or distill_cfg.manifest_path is None:
            n_utts = len(loader.dataset)
            _log(f"[Stage 2] Data: SyntheticSmokeDataset ({n_utts} samples, num_workers={distill_cfg.num_workers})")
        else:
            n_utts = len(loader.dataset)
            sampler_name = "Bucketed" if distill_cfg.use_bucketed_sampler else "Balanced"
            _log(
                f"[Stage 2] Data: ManifestDataset ({n_utts} utterances, sampler={sampler_name}, "
                f"num_workers={distill_cfg.num_workers})"
            )
        if val_batches:
            val_utts = sum(int(b["waveforms"].shape[0]) for b in val_batches)
            val_audio_sec = sum(float(b["waveform_lengths"].sum().item()) / max(1, model_cfg.sample_rate) for b in val_batches)
            _log(
                f"[Stage 2] Validation: {len(val_batches)} batches ({val_utts} utterances, {val_audio_sec:.1f}s audio), "
                f"eval_every={distill_cfg.eval_every_steps} steps"
            )
        else:
            _log("[Stage 2] Validation: disabled (no val_manifest_path or val_shard_urls)")
        _log(
            f"[Stage 2] Logging: log_every={distill_cfg.log_every_steps} steps, "
            f"save_every={distill_cfg.save_every_steps} steps, jsonl={jsonl_path}, "
            f"tb={tb_writer is not None}, comet={comet_exp is not None}"
        )

    start_step = global_step
    micro_step = 0
    nan_count = 0
    loss_history: List[float] = []
    train_start_t = time.monotonic()
    last_log_t = train_start_t
    last_log_step = start_step

    try:
        wrapper.train()
        frontend.train()
        optimizer.zero_grad(set_to_none=True)

        if is_main and start_epoch >= distill_cfg.epochs:
            _log(
                f"[Stage 2] Already completed {start_epoch}/{distill_cfg.epochs} epochs; "
                f"skipping training loop."
            )

        for epoch in range(start_epoch, distill_cfg.epochs):
            if hasattr(sampler_or_ds, "set_epoch"):
                sampler_or_ds.set_epoch(epoch)
            epoch_start_t = time.monotonic()
            epoch_opt_steps = 0
            epoch_micro = 0
            epoch_skipped = 0
            epoch_total_loss = 0.0
            epoch_ctc_loss = 0.0
            epoch_kl_loss = 0.0
            epoch_utts = 0
            epoch_audio_sec = 0.0

            accum_total = 0.0
            accum_ctc = 0.0
            accum_ctc_final = 0.0
            accum_ctc_inter = 0.0
            accum_kl = 0.0
            accum_blank = 0.0
            accum_micro = 0
            accum_utts = 0
            accum_audio_sec = 0.0

            if is_main:
                best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
                _log(
                    f"[Stage 2] === Starting Epoch {epoch + 1}/{distill_cfg.epochs} "
                    f"(global_step={global_step}/{total_steps}, best_val_wer={best_wer_str}) ==="
                )

            for batch in loader:
                micro_step += 1
                epoch_micro += 1
                wavs = batch["waveforms"].to(device, non_blocking=True)
                wav_lens = batch["waveform_lengths"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                target_lens = batch["target_lengths"].to(device, non_blocking=True)
                teacher_tokens = batch["teacher_tokens"].to(device, non_blocking=True)
                teacher_lens = batch["teacher_lengths"].to(device, non_blocking=True)
                teacher_topk_ids = batch["teacher_topk_ids"].to(device, non_blocking=True)
                teacher_topk_probs = batch["teacher_topk_probs"].to(device, non_blocking=True)

                batch_utts = int(wavs.shape[0])
                batch_audio_sec = float(wav_lens.sum().item()) / max(1, model_cfg.sample_rate)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    feats, feat_lens = frontend(wavs, wav_lens)
                    loss, metrics = wrapper.module.forward_and_loss(
                        features=feats,
                        feature_lengths=feat_lens,
                        ctc_targets=targets,
                        ctc_target_lengths=target_lens,
                        teacher_tokens=teacher_tokens,
                        teacher_lengths=teacher_lens,
                        teacher_topk_ids=teacher_topk_ids,
                        teacher_topk_probs=teacher_topk_probs,
                    ) if is_ddp else raw_wrapper.forward_and_loss(
                        features=feats,
                        feature_lengths=feat_lens,
                        ctc_targets=targets,
                        ctc_target_lengths=target_lens,
                        teacher_tokens=teacher_tokens,
                        teacher_lengths=teacher_lens,
                        teacher_topk_ids=teacher_topk_ids,
                        teacher_topk_probs=teacher_topk_probs,
                    )
                    scaled_loss = loss / grad_accum

                if not torch.isfinite(loss):
                    nan_count += 1
                    epoch_skipped += 1
                    if is_main:
                        wav_fin = bool(torch.isfinite(wavs).all().item())
                        max_wav_s = float(wav_lens.max().item()) / max(1, model_cfg.sample_rate)
                        max_tgt = int(target_lens.max().item())
                        min_t_len = int(teacher_lens.min().item())
                        max_t_len = int(teacher_lens.max().item())
                        _log(
                            f"[Stage 2 WARNING] Non-finite loss at epoch={epoch + 1} micro_step={micro_step} "
                            f"(total={metrics['total_loss']:.4f}, ctc={metrics['ctc_total']:.4f}, "
                            f"ctc_f={metrics['ctc_final']:.4f}, ctc_i={metrics['ctc_inter']:.4f}, "
                            f"kl={metrics['distill_kl']:.4f} | "
                            f"finite: enc={bool(metrics.get('enc_out_finite', 1))}, "
                            f"enc_logits={bool(metrics.get('enc_logits_finite', 1))}, "
                            f"aed_logits={bool(metrics.get('student_logits_finite', 1))}, "
                            f"t_probs={bool(metrics.get('teacher_probs_finite', 1))}, wav={wav_fin} | "
                            f"utts={batch_utts}, max_wav={max_wav_s:.2f}s, max_tgt={max_tgt}, "
                            f"t_len=[{min_t_len},{max_t_len}], nan_count={nan_count}); skipping batch."
                        )
                    accum_total = accum_ctc = accum_ctc_final = accum_ctc_inter = 0.0
                    accum_kl = accum_blank = accum_audio_sec = 0.0
                    accum_micro = accum_utts = 0
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_total += metrics["total_loss"]
                accum_ctc += metrics["ctc_total"]
                accum_ctc_final += metrics["ctc_final"]
                accum_ctc_inter += metrics["ctc_inter"]
                accum_kl += metrics["distill_kl"]
                accum_blank += metrics.get("blank_ratio", 0.0)
                accum_micro += 1
                accum_utts += batch_utts
                accum_audio_sec += batch_audio_sec

                if micro_step % grad_accum != 0:
                    continue

                if scaler is not None:
                    scaler.unscale_(optimizer)
                grad_norm = float(
                    nn.utils.clip_grad_norm_(raw_wrapper.parameters(), max_norm=distill_cfg.grad_clip_norm)
                )
                if not math.isfinite(grad_norm):
                    nan_count += 1
                    epoch_skipped += 1
                    if is_main:
                        scale_info = f", scaler_scale={scaler.get_scale():.0f}" if scaler is not None else ""
                        _log(
                            f"[Stage 2 WARNING] Non-finite grad_norm={grad_norm} at epoch={epoch + 1} "
                            f"step={global_step + 1}{scale_info} (nan_count={nan_count}); skipping optimizer step."
                        )
                    accum_total = accum_ctc = accum_ctc_final = accum_ctc_inter = 0.0
                    accum_kl = accum_blank = accum_audio_sec = 0.0
                    accum_micro = accum_utts = 0
                    if scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                n_acc = max(1, accum_micro)
                step_total = accum_total / n_acc
                step_ctc = accum_ctc / n_acc
                step_ctc_final = accum_ctc_final / n_acc
                step_ctc_inter = accum_ctc_inter / n_acc
                step_kl = accum_kl / n_acc
                step_blank = accum_blank / n_acc
                step_utts = accum_utts
                step_audio_sec = accum_audio_sec

                accum_total = accum_ctc = accum_ctc_final = accum_ctc_inter = 0.0
                accum_kl = accum_blank = accum_audio_sec = 0.0
                accum_micro = accum_utts = 0

                global_step += 1
                epoch_opt_steps += 1
                epoch_total_loss += step_total
                epoch_ctc_loss += step_ctc
                epoch_kl_loss += step_kl
                epoch_utts += step_utts
                epoch_audio_sec += step_audio_sec
                loss_history.append(step_total)

                if is_main and (
                    global_step == 1
                    or global_step == start_step + 1
                    or (distill_cfg.log_every_steps > 0 and global_step % distill_cfg.log_every_steps == 0)
                    or global_step == total_steps
                ):
                    now_t = time.monotonic()
                    elapsed_sec = now_t - train_start_t
                    steps_window = max(1, global_step - last_log_step)
                    sec_per_step = (now_t - last_log_t) / steps_window
                    avg_sec_per_step = elapsed_sec / max(1, global_step - start_step)
                    eta_sec = max(0, total_steps - global_step) * avg_sec_per_step
                    pct = 100.0 * global_step / max(1, total_steps)
                    last_log_t = now_t
                    last_log_step = global_step

                    window_losses = loss_history[-steps_window:]
                    avg_total = sum(window_losses) / max(1, len(window_losses))

                    enc_lr = float(optimizer.param_groups[enc_lr_group_idx]["lr"]) if enc_lr_group_idx is not None else 0.0
                    dec_lr = float(optimizer.param_groups[dec_lr_group_idx]["lr"]) if dec_lr_group_idx is not None else 0.0
                    _log(
                        f"[Stage 2] ep={epoch + 1}/{distill_cfg.epochs} step={global_step}/{total_steps} ({pct:.1f}%) | "
                        f"total={step_total:.4f} (avg={avg_total:.4f}) ctc={step_ctc:.4f} kl={step_kl:.4f} | "
                        f"blank={step_blank:.3f} | lr(enc={enc_lr:.2e}, dec={dec_lr:.2e}) | "
                        f"gnorm={grad_norm:.2f} | utts={step_utts} ({step_audio_sec:.1f}s) | "
                        f"{sec_per_step:.2f}s/step | elapsed={_format_duration(elapsed_sec)} eta={_format_duration(eta_sec)}"
                    )
                    _log_metrics(
                        {
                            "train/total_loss": step_total,
                            "train/avg_loss": avg_total,
                            "train/ctc_total": step_ctc,
                            "train/ctc_final": step_ctc_final,
                            "train/ctc_inter": step_ctc_inter,
                            "train/distill_kl": step_kl,
                            "train/blank_ratio": step_blank,
                            "train/grad_norm": grad_norm,
                            "train/enc_lr": enc_lr,
                            "train/dec_lr": dec_lr,
                            "train/sec_per_step": sec_per_step,
                            "train/epoch": float(epoch + 1),
                        },
                        global_step,
                        jsonl_path,
                        tb_writer,
                        comet_exp,
                    )

                if is_main and val_batches and (
                    (distill_cfg.eval_every_steps > 0 and global_step % distill_cfg.eval_every_steps == 0)
                    or global_step == total_steps
                ):
                    eval_t0 = time.monotonic()
                    eval_res = evaluate_validation(
                        raw_model=raw_wrapper.encoder,
                        frontend=frontend,
                        val_batches=val_batches,
                        device=device,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                        tokenizer=tokenizer,
                        num_fixed_samples=distill_cfg.num_fixed_dev_samples,
                    )
                    eval_dur = _format_duration(time.monotonic() - eval_t0)
                    total_elapsed = _format_duration(time.monotonic() - train_start_t)
                    prev_best_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
                    _log(
                        f"[Stage 2 Eval @step={global_step}] ({eval_dur}, elapsed={total_elapsed}) "
                        f"val_loss={eval_res['val_loss']:.4f} blank={eval_res['val_blank_ratio']:.3f} "
                        f"cer={eval_res['cer']:.4f} wer={eval_res['wer']:.4f} "
                        f"(S={eval_res['wer_sub']:.3f}, D={eval_res['wer_del']:.3f}, "
                        f"I={eval_res['wer_ins']:.3f}, best_wer={prev_best_str})"
                    )
                    for idx_s, (r_txt, h_txt) in enumerate(eval_res.get("fixed_samples", []), start=1):
                        _log(f"  [DEV #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}")
                    if comet_exp is not None and eval_res.get("fixed_samples"):
                        sample_lines = "\n".join(
                            f"[DEV #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}"
                            for idx_s, (r_txt, h_txt) in enumerate(eval_res["fixed_samples"], start=1)
                        )
                        comet_exp.log_text(sample_lines, step=global_step)

                    _log_metrics(
                        {
                            "val/loss": eval_res["val_loss"],
                            "val/blank_ratio": eval_res["val_blank_ratio"],
                            "val/cer": eval_res["cer"],
                            "val/wer": eval_res["wer"],
                            "val/wer_sub": eval_res["wer_sub"],
                            "val/wer_del": eval_res["wer_del"],
                            "val/wer_ins": eval_res["wer_ins"],
                        },
                        global_step,
                        jsonl_path,
                        tb_writer,
                        comet_exp,
                    )
                    if eval_res["wer"] < best_val_wer:
                        best_val_wer = eval_res["wer"]
                        _save_stage2_encoder_checkpoint(
                            best_ckpt_path,
                            raw_wrapper.encoder,
                            model_cfg,
                            distill_cfg,
                            global_step,
                            best_val_wer,
                        )
                        _log(
                            f"[Stage 2] New best val_wer: {prev_best_str} -> {best_val_wer:.4f} "
                            f"(saved to {best_ckpt_path})"
                        )

                if is_main and distill_cfg.save_every_steps > 0 and global_step % distill_cfg.save_every_steps == 0:
                    _save_stage2_resume_checkpoint(
                        last_ckpt_path,
                        raw_wrapper,
                        model_cfg,
                        distill_cfg,
                        optimizer,
                        scheduler,
                        scaler,
                        global_step=global_step,
                        epoch=epoch,
                        best_val_wer=best_val_wer,
                    )
                    _log(f"[Stage 2] Saved periodic resume checkpoint @step={global_step} -> {last_ckpt_path}")

                if is_stream and distill_cfg.steps_per_epoch and epoch_opt_steps >= distill_cfg.steps_per_epoch:
                    if is_main:
                        _log(
                            f"[Stage 2] Reached steps_per_epoch={distill_cfg.steps_per_epoch} "
                            f"for epoch {epoch + 1}."
                        )
                    break

            if is_main:
                epoch_dur = _format_duration(time.monotonic() - epoch_start_t)
                if epoch_opt_steps == 0:
                    _log(
                        f"[Stage 2 WARNING] Epoch {epoch + 1}/{distill_cfg.epochs} ({epoch_dur}) finished with "
                        f"0 optimizer steps (micro_batches={epoch_micro}, skipped={epoch_skipped}). "
                        f"Check dataset and teacher_topk_db matching."
                    )
                else:
                    ep_avg_total = epoch_total_loss / epoch_opt_steps
                    ep_avg_ctc = epoch_ctc_loss / epoch_opt_steps
                    ep_avg_kl = epoch_kl_loss / epoch_opt_steps
                    _log(
                        f"[Stage 2] === Finished Epoch {epoch + 1}/{distill_cfg.epochs} ({epoch_dur}) | "
                        f"epoch_steps={epoch_opt_steps} global_step={global_step} | "
                        f"avg_total={ep_avg_total:.4f} avg_ctc={ep_avg_ctc:.4f} avg_kl={ep_avg_kl:.4f} | "
                        f"utts={epoch_utts} audio={epoch_audio_sec / 3600.0:.2f}h skipped={epoch_skipped} ==="
                    )
                _save_stage2_resume_checkpoint(
                    last_ckpt_path,
                    raw_wrapper,
                    model_cfg,
                    distill_cfg,
                    optimizer,
                    scheduler,
                    scaler,
                    global_step=global_step,
                    epoch=epoch + 1,
                    best_val_wer=best_val_wer,
                )
                _log(f"[Stage 2] Saved epoch {epoch + 1} resume checkpoint @step={global_step} -> {last_ckpt_path}")

        # Discard AED decoder and export only the CTC encoder weights
        ckpt_path = os.path.join(distill_cfg.output_dir, "stage2_distilled.pt")
        if is_main:
            _save_stage2_encoder_checkpoint(
                ckpt_path,
                raw_wrapper.encoder,
                model_cfg,
                distill_cfg,
                global_step,
                best_val_wer,
            )
            total_elapsed = _format_duration(time.monotonic() - train_start_t)
            best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
            _log(
                f"[Stage 2] Training complete in {total_elapsed} | final_step={global_step} | "
                f"best_val_wer={best_wer_str} | nan_skips={nan_count}"
            )
            _log(f"[Stage 2] Saved distilled CTC checkpoint (AED discarded) to {ckpt_path}")
            if tb_writer is not None:
                tb_writer.close()
            if comet_exp is not None:
                comet_exp.end()

        if is_ddp:
            dist.barrier()
        return ckpt_path
    finally:
        if teacher_store is not None:
            teacher_store.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 LLM Knowledge Distillation")
    parser.add_argument("--preset", choices=["default", "indonesian_colab_t4"], default="default")
    parser.add_argument("--stage1_ckpt", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--val_manifest", type=str, default=None)
    parser.add_argument("--shard_urls", type=str, default=None)
    parser.add_argument("--val_shard_urls", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--teacher_topk_db", type=str, default=None)
    parser.add_argument("--teacher_head", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)
    parser.add_argument("--max_batch_duration", type=float, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--encoder_max_lr", type=float, default=None)
    parser.add_argument("--decoder_max_lr", type=float, default=None)
    parser.add_argument("--decoder_dim", type=int, default=None)
    parser.add_argument("--teacher_vocab_size", type=int, default=None)
    parser.add_argument("--teacher_hidden_size", type=int, default=None)
    parser.add_argument("--amp_dtype", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--log_every_steps", type=int, default=None)
    parser.add_argument("--eval_every_steps", type=int, default=None)
    parser.add_argument("--save_every_steps", type=int, default=None)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--comet", action="store_true")
    parser.add_argument("--comet_project", type=str, default=None)
    parser.add_argument("--comet_workspace", type=str, default=None)
    parser.add_argument("--comet_experiment_key", type=str, default=None)
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.preset == "indonesian_colab_t4":
        model_cfg = TurboCTCConfig.indonesian_80m()
        distill_cfg = DistillTrainConfig.indonesian_colab_t4()
        base_cfg = BaseTrainConfig.indonesian_mini_50h()
    else:
        model_cfg = TurboCTCConfig()
        distill_cfg = DistillTrainConfig()
        base_cfg = BaseTrainConfig()

    if args.stage1_ckpt is not None:
        distill_cfg.stage1_ckpt = args.stage1_ckpt
    if args.manifest is not None:
        distill_cfg.manifest_path = args.manifest
    if args.val_manifest is not None:
        distill_cfg.val_manifest_path = args.val_manifest
    if args.shard_urls is not None:
        distill_cfg.shard_urls = args.shard_urls
    if args.val_shard_urls is not None:
        distill_cfg.val_shard_urls = args.val_shard_urls
    if args.tokenizer is not None:
        distill_cfg.tokenizer_path = args.tokenizer
    if args.teacher_topk_db is not None:
        distill_cfg.teacher_topk_path = args.teacher_topk_db
    if args.teacher_head is not None:
        distill_cfg.teacher_head_path = args.teacher_head
    if args.output_dir is not None:
        distill_cfg.output_dir = args.output_dir
    if args.resume is not None:
        distill_cfg.resume_from = args.resume
    if args.epochs is not None:
        distill_cfg.epochs = args.epochs
    if args.steps_per_epoch is not None:
        distill_cfg.steps_per_epoch = args.steps_per_epoch
    if args.max_batch_duration is not None:
        distill_cfg.max_batch_duration_sec = args.max_batch_duration
    if args.grad_accum is not None:
        distill_cfg.grad_accum_steps = args.grad_accum
    if args.encoder_max_lr is not None:
        distill_cfg.encoder_max_lr = args.encoder_max_lr
    if args.decoder_max_lr is not None:
        distill_cfg.decoder_max_lr = args.decoder_max_lr
    if args.decoder_dim is not None:
        distill_cfg.decoder_dim = args.decoder_dim
    if args.teacher_vocab_size is not None:
        distill_cfg.teacher_vocab_size = args.teacher_vocab_size
    if args.teacher_hidden_size is not None:
        distill_cfg.teacher_hidden_size = args.teacher_hidden_size
    if args.amp_dtype is not None:
        distill_cfg.amp_dtype = args.amp_dtype
    if args.num_workers is not None:
        distill_cfg.num_workers = args.num_workers
    if args.log_every_steps is not None:
        distill_cfg.log_every_steps = args.log_every_steps
    if args.eval_every_steps is not None:
        distill_cfg.eval_every_steps = args.eval_every_steps
    if args.save_every_steps is not None:
        distill_cfg.save_every_steps = args.save_every_steps
    if args.tensorboard:
        distill_cfg.use_tensorboard = True
    if args.comet:
        distill_cfg.use_comet = True
    if args.comet_project is not None:
        distill_cfg.comet_project = args.comet_project
    if args.comet_workspace is not None:
        distill_cfg.comet_workspace = args.comet_workspace
    if args.comet_experiment_key is not None:
        distill_cfg.comet_experiment_key = args.comet_experiment_key
    if args.smoke_test:
        distill_cfg.smoke_test = True

    train_stage2(model_cfg=model_cfg, distill_cfg=distill_cfg, base_cfg=base_cfg)


if __name__ == "__main__":
    main()
