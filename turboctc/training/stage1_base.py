"""Stage 1: Base Conformer-CTC training with 4-stage gatekeeping, health monitoring, and resume."""

import argparse
import copy
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import lightning.fabric as lf
import torch
from torch.utils.data import DataLoader

from turboctc.config import BaseTrainConfig, TurboCTCConfig
from turboctc.hydra_config import (
    DEFAULT_CONFIG_DIR,
    is_hydra_argv,
    register_hydra_configs,
    to_dataclass,
)
from turboctc.data import (
    BalancedDurationBatchSampler,
    BucketedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    WebDatasetTarStreamDataset,
    build_lhotse_dataloader,
    collate_ctc_batch,
    has_lhotse_source,
)
from turboctc.models import GraniteTurboCTC
from turboctc.preprocessing.features import AcousticFrontend
from turboctc.preprocessing.text import IndonesianBPETokenizer
from turboctc.training.checkpoint import load_checkpoint, save_checkpoint
from turboctc.training.evaluation import build_val_batches, decode_ids, evaluate_validation
from turboctc.training.logging import init_loggers, log_metrics
from turboctc.training.metrics import compute_blank_ratio
from turboctc.training.optim import build_optimizer_and_scheduler
from turboctc.training.runtime import (
    build_frontend,
    create_fabric,
    enable_line_buffering,
    format_duration,
    launch_fabric,
    log,
    resolve_resume_path,
    unwrap_module,
)


def _build_train_loader(
    model_cfg: TurboCTCConfig,
    train_cfg: BaseTrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    steps_target: int,
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, Any, bool]:
    """Build DataLoader for Lhotse, manifest, streaming tar shards, or synthetic smoke data."""
    if has_lhotse_source(train_cfg, val=False):
        loader, sampler = build_lhotse_dataloader(
            cuts_path=train_cfg.lhotse_cuts_path,
            recordings_path=train_cfg.lhotse_recordings_path,
            supervisions_path=train_cfg.lhotse_supervisions_path,
            shar_dir=train_cfg.lhotse_shar_dir,
            sample_rate=model_cfg.sample_rate,
            max_duration=train_cfg.max_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=train_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=train_cfg.ctc_max_length_ratio,
            tokenizer=tokenizer,
            noise_prob=train_cfg.noise_prob,
            noise_snr_range=train_cfg.noise_snr_range,
            num_buckets=train_cfg.lhotse_num_buckets,
            buffer_size=train_cfg.lhotse_buffer_size,
            shuffle=(train_cfg.mode != "overfit"),
            shuffle_shards=train_cfg.lhotse_shuffle_shards,
            num_workers=train_cfg.num_workers,
            pin_memory=(train_cfg.pin_memory and torch.cuda.is_available()),
            rank=rank,
            world_size=world_size,
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
            balance_alpha=train_cfg.balance_alpha,
            corpus_weights=train_cfg.lhotse_corpus_weights,
        )
        return loader, sampler, True

    if train_cfg.shard_urls:
        stream_ds = WebDatasetTarStreamDataset(
            shard_urls=train_cfg.shard_urls,
            sample_rate=model_cfg.sample_rate,
            max_batch_duration_sec=train_cfg.max_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=train_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=train_cfg.ctc_max_length_ratio,
            tokenizer=tokenizer,
            shuffle_buffer_size=train_cfg.shuffle_buffer_size,
            bucket_pool_size=train_cfg.bucket_pool_size,
            noise_prob=train_cfg.noise_prob,
            noise_snr_range=train_cfg.noise_snr_range,
            rank=rank,
            world_size=world_size,
            infinite=(train_cfg.mode != "overfit"),
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
        )
        loader = DataLoader(
            stream_ds,
            batch_size=None,
            num_workers=train_cfg.num_workers,
            pin_memory=(train_cfg.pin_memory and torch.cuda.is_available()),
        )
        return loader, stream_ds, True

    if train_cfg.smoke_test or train_cfg.manifest_path is None:
        dataset = SyntheticSmokeDataset(
            num_samples=24,
            sample_rate=model_cfg.sample_rate,
            ctc_vocab_size=model_cfg.vocab_size,
            noise_prob=train_cfg.noise_prob,
        )
        max_dur = (
            min(train_cfg.max_batch_duration_sec, 12.0)
            if train_cfg.smoke_test
            else train_cfg.max_batch_duration_sec
        )
    else:
        dataset = ManifestDataset(
            manifest_path=train_cfg.manifest_path,
            sample_rate=model_cfg.sample_rate,
            noise_prob=train_cfg.noise_prob,
            noise_snr_range=train_cfg.noise_snr_range,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=train_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=train_cfg.ctc_max_length_ratio,
            tokenizer=tokenizer,
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
        )
        max_dur = train_cfg.max_batch_duration_sec

    micro_batches_target = steps_target * max(1, train_cfg.grad_accum_steps)
    if train_cfg.use_bucketed_sampler:
        sampler = BucketedDurationBatchSampler(
            records=dataset.records,
            max_batch_duration_sec=max_dur,
            num_batches=micro_batches_target,
            rank=rank,
            world_size=world_size,
        )
    else:
        sampler = BalancedDurationBatchSampler(
            records=dataset.records,
            max_batch_duration_sec=max_dur,
            alpha=train_cfg.balance_alpha,
            num_batches=micro_batches_target,
            rank=rank,
            world_size=world_size,
        )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_ctc_batch,
        num_workers=train_cfg.num_workers,
        pin_memory=(train_cfg.pin_memory and torch.cuda.is_available()),
    )
    return loader, sampler, False


def _run_overfit_gate(
    fabric: lf.Fabric,
    model: Any,
    frontend: AcousticFrontend,
    loader: DataLoader,
    optimizer: Any,
    scheduler: Any,
    train_cfg: BaseTrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    jsonl_path: str,
    tb_writer: Optional[Any],
    comet_exp: Optional[Any],
) -> Dict[str, Any]:
    """Gate 2: Freeze a single batch (dropout=0, SpecAugment=off) and verify loss < 0.05 & exact decode."""
    is_main = fabric.is_global_zero
    raw_model = unwrap_module(model)
    first_batch = next(iter(loader))
    max_items = min(train_cfg.overfit_batch_size, first_batch["waveforms"].shape[0])
    fixed_batch: Dict[str, Any] = {
        "waveforms": first_batch["waveforms"][:max_items],
        "waveform_lengths": first_batch["waveform_lengths"][:max_items],
        "targets": first_batch["targets"][:max_items],
        "target_lengths": first_batch["target_lengths"][:max_items],
    }
    if "texts" in first_batch:
        fixed_batch["texts"] = first_batch["texts"][:max_items]

    wavs = fabric.to_device(fixed_batch["waveforms"])
    wav_lens = fabric.to_device(fixed_batch["waveform_lengths"])
    targets = fabric.to_device(fixed_batch["targets"])
    target_lens = fabric.to_device(fixed_batch["target_lengths"])

    steps_target = train_cfg.total_steps or train_cfg.overfit_steps
    model.train()
    frontend.train()
    last_loss = float("inf")
    t_start = time.monotonic()

    for step in range(1, steps_target + 1):
        optimizer.zero_grad(set_to_none=True)
        with fabric.autocast():
            feats, feat_lens = frontend(wavs, wav_lens)
            outputs = model(feats, feature_lengths=feat_lens)
            loss, metrics = raw_model.compute_ctc_loss(outputs, targets, target_lens)

        fabric.backward(loss)
        grad_norm = float(
            fabric.clip_gradients(
                model,
                optimizer,
                max_norm=train_cfg.grad_clip_norm,
                error_if_nonfinite=False,
            )
        )
        optimizer.step()
        if not hasattr(scheduler, "total_steps") or scheduler.last_epoch < scheduler.total_steps:
            scheduler.step()

        last_loss = metrics["ctc_total"]
        if is_main and (step == 1 or step % train_cfg.log_every_steps == 0 or step == steps_target):
            blank_ratio = compute_blank_ratio(outputs["logits"].detach(), outputs["output_lengths"], raw_model.cfg.blank_id)
            lr_now = optimizer.param_groups[0]["lr"]
            pct = 100.0 * step / max(1, steps_target)
            elapsed = format_duration(time.monotonic() - t_start)
            log(
                f"[Gate 2 Overfit] step={step}/{steps_target} ({pct:.1f}%) | lr={lr_now:.2e} | "
                f"loss={last_loss:.4f} (final={metrics['ctc_final']:.4f}, inter={metrics['ctc_inter']:.4f}) | "
                f"blank={blank_ratio:.3f} | grad_norm={grad_norm:.2f} | elapsed={elapsed}"
            )
            log_metrics(
                {
                    "train/ctc_total": last_loss,
                    "train/blank_ratio": blank_ratio,
                    "train/grad_norm": grad_norm,
                    "train/lr": lr_now,
                },
                step,
                jsonl_path,
                tb_writer,
                comet_exp,
            )

    raw_model.eval()
    frontend.eval()
    with torch.inference_mode():
        with fabric.autocast():
            feats, feat_lens = frontend(wavs, wav_lens)
            decoded_ids = raw_model.greedy_decode(feats, feature_lengths=feat_lens)

    exact_matches = 0
    for b in range(max_items):
        tgt_ids = targets[b, : int(target_lens[b].item())].tolist()
        if decoded_ids[b] == tgt_ids:
            exact_matches += 1
        if is_main and b < 3:
            ref_txt = decode_ids(tgt_ids, tokenizer)
            hyp_txt = decode_ids(decoded_ids[b], tokenizer)
            log(f"  [Overfit Sample {b+1}] REF: {ref_txt!r} | HYP: {hyp_txt!r}")

    passed = (last_loss < 0.05) and (exact_matches == max_items)
    if is_main:
        status = "PASS" if passed else "FAIL"
        log(f"[Gate 2 {status}] final_loss={last_loss:.4f} exact_matches={exact_matches}/{max_items}")
    return {"passed": passed, "final_loss": last_loss, "exact_matches": exact_matches, "batch_size": max_items}


def train_stage1(
    model_cfg: Optional[TurboCTCConfig] = None,
    train_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    """Run Stage 1 CTC training via Lightning Fabric (Gate 2 overfit, Gate 3 mini-run, or Gate 4 full/cooldown)."""
    enable_line_buffering()
    model_cfg = copy.deepcopy(model_cfg or TurboCTCConfig())
    train_cfg = copy.deepcopy(train_cfg or BaseTrainConfig())

    is_overfit = train_cfg.mode == "overfit"
    if is_overfit:
        model_cfg.block_dropout = 0.0
        model_cfg.ffn_hidden_dropout = 0.0
        model_cfg.output_dropout = 0.0
        train_cfg.spec_augment_enabled = False
        train_cfg.noise_prob = 0.0
        train_cfg.grad_accum_steps = 1

    fabric = create_fabric(
        device_arg=train_cfg.device,
        use_amp=train_cfg.use_amp,
        amp_dtype=train_cfg.amp_dtype,
        strategy=train_cfg.strategy,
    )

    def _run_stage1(fabric: lf.Fabric) -> str:
        is_main = fabric.is_global_zero
        rank = fabric.global_rank
        world_size = fabric.world_size
        device = fabric.device

        if is_main:
            os.makedirs(train_cfg.output_dir, exist_ok=True)
        fabric.barrier()

        tokenizer: Optional[IndonesianBPETokenizer] = None
        if train_cfg.tokenizer_path:
            tokenizer = IndonesianBPETokenizer(train_cfg.tokenizer_path, blank_id=model_cfg.blank_id)
            if tokenizer.vocab_size != model_cfg.vocab_size:
                if is_main:
                    log(
                        f"[Stage 1] Updating model_cfg.vocab_size {model_cfg.vocab_size} -> {tokenizer.vocab_size} "
                        f"to match tokenizer."
                    )
                model_cfg.vocab_size = tokenizer.vocab_size

        frontend, spec_aug = build_frontend(
            model_cfg=model_cfg,
            base_cfg=train_cfg,
            device=device,
            include_spec_augment=train_cfg.spec_augment_enabled,
        )
        frontend = fabric.to_device(frontend)
        raw_model = GraniteTurboCTC(model_cfg)

        configured_steps = train_cfg.total_steps or (
            train_cfg.overfit_steps if is_overfit else (4 if train_cfg.smoke_test else None)
        )
        steps_target = configured_steps or (train_cfg.warmup_steps + train_cfg.anneal_steps)
        if configured_steps:
            max_warmup = max(1, steps_target - 1) if steps_target > 2 else 1
            warmup_cap = max(1, steps_target // 2)
            warmup_steps = min(train_cfg.warmup_steps, max_warmup)
            if train_cfg.warmup_steps >= steps_target:
                warmup_steps = min(warmup_cap, max_warmup)
        else:
            warmup_steps = train_cfg.warmup_steps
        anneal_steps = max(1, steps_target - warmup_steps)

        loader, sampler_or_ds, _is_stream = _build_train_loader(
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            tokenizer=tokenizer,
            steps_target=steps_target,
            rank=rank,
            world_size=world_size,
        )

        optimizer, scheduler = build_optimizer_and_scheduler(
            model=raw_model,
            initial_lr=train_cfg.initial_lr,
            max_lr=train_cfg.max_lr,
            final_lr=train_cfg.final_lr,
            warmup_steps=warmup_steps,
            anneal_steps=anneal_steps,
            weight_decay=train_cfg.weight_decay,
            adamw_betas=train_cfg.adamw_betas,
            adamw_eps=train_cfg.adamw_eps,
            anneal_strategy=train_cfg.anneal_strategy,
            warmup_strategy=train_cfg.warmup_strategy,
            optimizer_type=train_cfg.optimizer,
            muon_lr=train_cfg.muon_lr,
            muon_momentum=train_cfg.muon_momentum,
            muon_nesterov=train_cfg.muon_nesterov,
            muon_polar_express_steps=train_cfg.muon_polar_express_steps,
            muon_adjust_lr=train_cfg.muon_adjust_lr,
            muon_weight_decay=train_cfg.muon_weight_decay,
        )

        model, optimizer = fabric.setup(raw_model, optimizer)
        loader = fabric.setup_dataloaders(loader, use_distributed_sampler=False)
        unwrapped_model = unwrap_module(model)

        start_step = 0
        start_epoch = 0
        best_val_wer = float("inf")
        last_ckpt_path = os.path.join(train_cfg.output_dir, "last.pt")
        resume_path = resolve_resume_path(train_cfg.output_dir, train_cfg.resume_from)

        if resume_path is not None and os.path.exists(resume_path):
            if train_cfg.mode == "cooldown":
                load_checkpoint(fabric, resume_path, {"model_state_dict": model}, strict=False)
            else:
                load_state: Dict[str, Any] = {
                    "model_state_dict": model,
                    "optimizer_state_dict": optimizer,
                    "scheduler_state_dict": scheduler,
                    "global_step": 0,
                    "epoch": 0,
                    "best_val_wer": float("inf"),
                }
                precision_plugin = fabric.strategy.precision
                if hasattr(precision_plugin, "state_dict") and precision_plugin.state_dict():
                    load_state["precision_state_dict"] = precision_plugin
                remainder = load_checkpoint(fabric, resume_path, load_state, strict=False)
                if hasattr(scheduler, "total_steps") and steps_target > int(getattr(scheduler, "total_steps", 0)):
                    scheduler.total_steps = steps_target
                    if hasattr(scheduler, "_schedule_phases") and len(scheduler._schedule_phases) >= 2:
                        scheduler._schedule_phases[-1]["end_step"] = steps_target - 1
                if "scaler_state_dict" in remainder and getattr(precision_plugin, "scaler", None) is not None:
                    precision_plugin.scaler.load_state_dict(remainder["scaler_state_dict"])
                start_step = int(load_state["global_step"])
                start_epoch = int(load_state["epoch"])
                best_val_wer = float(load_state["best_val_wer"])
                if "sampler_state_dict" in remainder and hasattr(sampler_or_ds, "load_state_dict"):
                    try:
                        sampler_or_ds.load_state_dict(remainder["sampler_state_dict"])
                    except Exception as exc:
                        if is_main:
                            log(
                                f"[Stage 1 WARNING] Could not restore sampler state ({exc}); "
                                f"continuing from epoch={start_epoch}."
                            )
                prev_train_cfg = remainder.get("train_config")
                if train_cfg.comet_experiment_key is None and prev_train_cfg is not None:
                    train_cfg.comet_experiment_key = getattr(prev_train_cfg, "comet_experiment_key", None)
            if is_main:
                log(
                    f"[Stage 1] Resumed from {resume_path} at step={start_step}, epoch={start_epoch} "
                    f"(best_val_wer={best_val_wer:.4f})"
                )

        if not is_overfit and spec_aug is not None:
            frontend.spec_augment = spec_aug if start_step >= train_cfg.spec_augment_warmup_steps else None
            if is_main and frontend.spec_augment is None and train_cfg.spec_augment_warmup_steps > 0:
                log(
                    f"[Stage 1] Delaying SpecAugment until step={train_cfg.spec_augment_warmup_steps} "
                    f"(current step={start_step})"
                )

        tb_writer, comet_exp = init_loggers(train_cfg, model_cfg, is_main, stage_tag="Stage 1")
        jsonl_path = os.path.join(train_cfg.output_dir, "metrics.jsonl")

        if is_main:
            total_params = sum(p.numel() for p in unwrapped_model.parameters())
            log(
                f"[Stage 1] mode={train_cfg.mode} params={total_params/1e6:.2f}M device={device} "
                f"precision={fabric.strategy.precision.precision} world_size={world_size} "
                f"steps={steps_target} accum={train_cfg.grad_accum_steps}"
            )

        if is_overfit:
            _run_overfit_gate(
                fabric=fabric,
                model=model,
                frontend=frontend,
                loader=loader,
                optimizer=optimizer,
                scheduler=scheduler,
                train_cfg=train_cfg,
                tokenizer=tokenizer,
                jsonl_path=jsonl_path,
                tb_writer=tb_writer,
                comet_exp=comet_exp,
            )
            ckpt_path = os.path.join(train_cfg.output_dir, "stage1_base.pt")
            save_checkpoint(
                ckpt_path,
                model,
                model_cfg,
                train_cfg,
                optimizer,
                scheduler,
                global_step=steps_target,
                sampler=sampler_or_ds,
                fabric=fabric,
            )
            if is_main:
                if tb_writer is not None:
                    tb_writer.close()
                if comet_exp is not None:
                    comet_exp.end()
            fabric.barrier()
            return ckpt_path

        val_batches = build_val_batches(model_cfg, train_cfg, tokenizer) if is_main else []
        has_val = bool(val_batches)
        if world_size > 1:
            has_val = bool(fabric.broadcast(has_val, src=0))

        model.train()
        frontend.train()

        grad_accum = max(1, train_cfg.grad_accum_steps)
        opt_step = start_step
        micro_step = 0
        nan_count = 0
        loss_history: List[float] = []
        blank_history: List[float] = []
        no_improve_evals = 0
        best_ckpt_path = os.path.join(train_cfg.output_dir, "best_wer.pt")

        optimizer.zero_grad(set_to_none=True)
        epoch = start_epoch
        reached_half_peak_lr = (start_step >= warmup_steps) or (
            optimizer.param_groups[0]["lr"] >= 0.5 * train_cfg.max_lr
        )
        train_start_t = time.monotonic()
        last_log_t = train_start_t
        last_log_step = start_step
        while opt_step < steps_target:
            if hasattr(sampler_or_ds, "set_epoch"):
                sampler_or_ds.set_epoch(epoch)
            epoch += 1
            had_batch = False
            for batch in loader:
                had_batch = True
                micro_step += 1
                wavs = batch["waveforms"]
                wav_lens = batch["waveform_lengths"]
                targets = batch["targets"]
                target_lens = batch["target_lengths"]

                is_accumulating = (micro_step % grad_accum != 0)
                with fabric.no_backward_sync(model, enabled=is_accumulating):
                    with fabric.autocast():
                        feats, feat_lens = frontend(wavs, wav_lens)
                        outputs = model(feats, feature_lengths=feat_lens)
                        loss, metrics = unwrapped_model.compute_ctc_loss(outputs, targets, target_lens)
                        scaled_loss = loss / grad_accum

                    is_finite_loss = bool(torch.isfinite(loss).item())
                    if world_size > 1:
                        is_finite_loss = bool(
                            fabric.all_reduce(
                                torch.tensor(1 if is_finite_loss else 0, device=device, dtype=torch.int32),
                                reduce_op="min",
                            ).item()
                        )
                    if not is_finite_loss:
                        nan_count += 1
                        if is_main:
                            log(f"[Stage 1 WARNING] Non-finite CTC loss at micro_step={micro_step} (nan_count={nan_count})")
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    fabric.backward(scaled_loss)

                if is_accumulating:
                    continue

                grad_norm = float(
                    fabric.clip_gradients(
                        model,
                        optimizer,
                        max_norm=train_cfg.grad_clip_norm,
                        error_if_nonfinite=False,
                    )
                )
                if not math.isfinite(grad_norm):
                    nan_count += 1
                    if is_main:
                        log(f"[Stage 1 WARNING] Non-finite grad_norm at step={opt_step + 1}; skipping step.")
                    scaler = getattr(fabric.strategy.precision, "scaler", None)
                    if scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    continue

                optimizer.step()
                if not hasattr(scheduler, "total_steps") or scheduler.last_epoch < scheduler.total_steps:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                opt_step += 1
                lr_now = float(optimizer.param_groups[0]["lr"])
                if lr_now >= 0.5 * train_cfg.max_lr:
                    reached_half_peak_lr = True

                if (
                    spec_aug is not None
                    and frontend.spec_augment is None
                    and opt_step >= train_cfg.spec_augment_warmup_steps
                ):
                    frontend.spec_augment = spec_aug
                    if is_main:
                        log(f"[Stage 1] Enabling SpecAugment at step={opt_step}")

                loss_val = metrics["ctc_total"]
                loss_history.append(loss_val)

                blank_ratio = compute_blank_ratio(
                    outputs["logits"].detach(), outputs["output_lengths"], unwrapped_model.cfg.blank_id
                )
                blank_history.append(blank_ratio)

                if is_main and (
                    opt_step == start_step + 1
                    or opt_step % train_cfg.log_every_steps == 0
                    or opt_step == steps_target
                ):
                    now_t = time.monotonic()
                    elapsed_sec = now_t - train_start_t
                    steps_window = max(1, opt_step - last_log_step)
                    sec_per_step = (now_t - last_log_t) / steps_window
                    avg_sec_per_step = elapsed_sec / max(1, opt_step - start_step)
                    eta_sec = max(0, steps_target - opt_step) * avg_sec_per_step
                    pct = 100.0 * opt_step / max(1, steps_target)
                    last_log_t = now_t
                    last_log_step = opt_step
                    window_losses = loss_history[-steps_window:]
                    avg_loss = sum(window_losses) / max(1, len(window_losses))

                    log(
                        f"[Stage 1] step={opt_step}/{steps_target} ({pct:.1f}%) | lr={lr_now:.2e} | "
                        f"loss={loss_val:.4f} avg_loss={avg_loss:.4f} (final={metrics['ctc_final']:.4f}, inter={metrics['ctc_inter']:.4f}) | "
                        f"blank={blank_ratio:.3f} | grad_norm={grad_norm:.2f} | "
                        f"{sec_per_step:.2f}s/step | elapsed={format_duration(elapsed_sec)} eta={format_duration(eta_sec)}"
                    )
                    log_metrics(
                        {
                            "train/ctc_total": loss_val,
                            "train/avg_loss": avg_loss,
                            "train/ctc_final": metrics["ctc_final"],
                            "train/ctc_inter": metrics["ctc_inter"],
                            "train/blank_ratio": blank_ratio,
                            "train/grad_norm": grad_norm,
                            "train/lr": lr_now,
                            "train/sec_per_step": sec_per_step,
                        },
                        opt_step,
                        jsonl_path,
                        tb_writer,
                        comet_exp,
                    )

                if is_main and opt_step == 500 and len(loss_history) >= 20:
                    early_avg = sum(loss_history[:10]) / 10.0
                    recent_avg = sum(loss_history[-10:]) / 10.0
                    if recent_avg >= early_avg or nan_count > 0:
                        log(
                            f"[Kill-Switch Check @500] Warning: recent_loss={recent_avg:.4f} vs early={early_avg:.4f}, "
                            f"nan_count={nan_count}. Consider halving peak LR if oscillating."
                        )

                collapse_win = max(1, int(train_cfg.blank_collapse_window))
                if (
                    train_cfg.abort_on_blank_collapse_step is not None
                    and train_cfg.abort_on_blank_collapse_step > 0
                    and reached_half_peak_lr
                    and opt_step >= warmup_steps + train_cfg.abort_on_blank_collapse_step
                    and len(blank_history) >= collapse_win
                ):
                    window = blank_history[-collapse_win:]
                    avg_blank = sum(window) / len(window)
                    all_collapsed = all(b > train_cfg.blank_collapse_threshold for b in window)
                    should_abort = is_main and all_collapsed
                    if world_size > 1:
                        should_abort = bool(fabric.broadcast(should_abort, src=0))
                    if should_abort:
                        msg = (
                            f"[Kill-Switch @step={opt_step}] Blank collapse detected "
                            f"(all {len(window)} consecutive steps > {train_cfg.blank_collapse_threshold:.2f}, "
                            f"avg_blank_ratio={avg_blank:.4f}). "
                            f"Lower peak LR 2-3x, lengthen warmup, or verify input_lengths / 8x downsampling."
                        )
                        if is_main:
                            log(msg)
                        save_checkpoint(
                            last_ckpt_path,
                            model,
                            model_cfg,
                            train_cfg,
                            optimizer,
                            scheduler,
                            global_step=opt_step,
                            best_val_wer=best_val_wer,
                            epoch=epoch,
                            sampler=sampler_or_ds,
                            fabric=fabric,
                        )
                        raise RuntimeError(msg)

                if has_val and (opt_step % train_cfg.eval_every_steps == 0 or opt_step == steps_target):
                    is_new_best = False
                    should_early_stop = False
                    if is_main:
                        eval_t0 = time.monotonic()
                        eval_res = evaluate_validation(
                            raw_model=unwrapped_model,
                            frontend=frontend,
                            val_batches=val_batches,
                            tokenizer=tokenizer,
                            num_fixed_samples=train_cfg.num_fixed_dev_samples,
                            fabric=fabric,
                        )
                        eval_dur = format_duration(time.monotonic() - eval_t0)
                        total_elapsed = format_duration(time.monotonic() - train_start_t)
                        log(
                            f"[Eval @step={opt_step}] ({eval_dur}, elapsed={total_elapsed}) "
                            f"val_loss={eval_res['val_loss']:.4f} "
                            f"blank={eval_res['val_blank_ratio']:.3f} cer={eval_res['cer']:.4f} "
                            f"wer={eval_res['wer']:.4f} (S={eval_res['wer_sub']:.3f}, "
                            f"D={eval_res['wer_del']:.3f}, I={eval_res['wer_ins']:.3f})"
                        )
                        for idx_s, (r_txt, h_txt) in enumerate(eval_res["fixed_samples"], start=1):
                            log(f"  [DEV #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}")
                        if comet_exp is not None and eval_res["fixed_samples"]:
                            sample_lines = "\n".join(
                                f"[DEV #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}"
                                for idx_s, (r_txt, h_txt) in enumerate(eval_res["fixed_samples"], start=1)
                            )
                            comet_exp.log_text(sample_lines, step=opt_step)

                        log_metrics(
                            {
                                "val/loss": eval_res["val_loss"],
                                "val/blank_ratio": eval_res["val_blank_ratio"],
                                "val/cer": eval_res["cer"],
                                "val/wer": eval_res["wer"],
                                "val/wer_sub": eval_res["wer_sub"],
                                "val/wer_del": eval_res["wer_del"],
                                "val/wer_ins": eval_res["wer_ins"],
                            },
                            opt_step,
                            jsonl_path,
                            tb_writer,
                            comet_exp,
                        )

                        if eval_res["wer"] < best_val_wer:
                            best_val_wer = eval_res["wer"]
                            no_improve_evals = 0
                            is_new_best = True
                        else:
                            no_improve_evals += 1
                            if train_cfg.early_stop_patience is not None and no_improve_evals >= train_cfg.early_stop_patience:
                                should_early_stop = True

                    if world_size > 1:
                        is_new_best, best_val_wer, should_early_stop = fabric.broadcast(
                            (is_new_best, best_val_wer, should_early_stop), src=0
                        )

                    if is_new_best:
                        save_checkpoint(
                            best_ckpt_path,
                            model,
                            model_cfg,
                            train_cfg,
                            optimizer,
                            scheduler,
                            global_step=opt_step,
                            best_val_wer=best_val_wer,
                            epoch=epoch,
                            sampler=sampler_or_ds,
                            fabric=fabric,
                        )
                        if is_main:
                            log(f"[Stage 1] New best val_wer={best_val_wer:.4f} saved to {best_ckpt_path}")

                    if should_early_stop:
                        if is_main:
                            log(f"[Stage 1] Early stopping triggered after {no_improve_evals} evals without improvement.")
                        break

                if train_cfg.save_every_steps > 0 and (opt_step % train_cfg.save_every_steps == 0):
                    save_checkpoint(
                        last_ckpt_path,
                        model,
                        model_cfg,
                        train_cfg,
                        optimizer,
                        scheduler,
                        global_step=opt_step,
                        best_val_wer=best_val_wer,
                        epoch=epoch,
                        sampler=sampler_or_ds,
                        fabric=fabric,
                    )
                    if is_main:
                        log(f"[Stage 1] Saved periodic checkpoint @step={opt_step} -> {last_ckpt_path}")

                if opt_step >= steps_target:
                    break

            if not had_batch:
                break
            if train_cfg.early_stop_patience is not None and no_improve_evals >= train_cfg.early_stop_patience:
                break

        ckpt_path = os.path.join(train_cfg.output_dir, "stage1_base.pt")
        save_checkpoint(
            last_ckpt_path,
            model,
            model_cfg,
            train_cfg,
            optimizer,
            scheduler,
            global_step=opt_step,
            best_val_wer=best_val_wer,
            epoch=epoch,
            sampler=sampler_or_ds,
            fabric=fabric,
        )
        save_checkpoint(
            ckpt_path,
            model,
            model_cfg,
            train_cfg,
            optimizer,
            scheduler,
            global_step=opt_step,
            best_val_wer=best_val_wer,
            epoch=epoch,
            sampler=sampler_or_ds,
            fabric=fabric,
        )
        if is_main:
            log(f"[Stage 1] Saved base checkpoint to {ckpt_path}")
            if tb_writer is not None:
                tb_writer.close()
            if comet_exp is not None:
                comet_exp.end()

        fabric.barrier()
        return ckpt_path

    return launch_fabric(fabric, _run_stage1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Conformer-CTC Training (Indonesian / Gatekeeping)")
    parser.add_argument(
        "--preset",
        choices=["default", "indonesian_overfit", "indonesian_mini", "indonesian_full", "indonesian_cooldown"],
        default="default",
    )
    parser.add_argument("--vocab_size", type=int, default=2560)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--val_manifest", type=str, default=None)
    parser.add_argument("--shard_urls", type=str, default=None)
    parser.add_argument("--val_shard_urls", type=str, default=None)
    parser.add_argument("--lhotse_cuts", type=str, default=None)
    parser.add_argument("--lhotse_recordings", type=str, default=None)
    parser.add_argument("--lhotse_supervisions", type=str, default=None)
    parser.add_argument("--lhotse_shar_dir", type=str, default=None)
    parser.add_argument("--val_lhotse_cuts", type=str, default=None)
    parser.add_argument("--val_lhotse_shar_dir", type=str, default=None)
    parser.add_argument("--lhotse_corpus_weights", type=str, default=None)
    parser.add_argument("--text_mode", choices=["lowercase", "pnc"], default=None)
    parser.add_argument("--balance_alpha", type=float, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--warmup_strategy", choices=["linear", "onecycle"], default=None)
    parser.add_argument("--max_batch_duration", type=float, default=None)
    parser.add_argument("--bucket_pool_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--grad_clip_norm", type=float, default=None)
    parser.add_argument("--initial_lr", type=float, default=None)
    parser.add_argument("--max_lr", type=float, default=None)
    parser.add_argument("--optimizer", choices=["muonp", "adamw"], default=None)
    parser.add_argument("--spec_augment_warmup_steps", type=int, default=None)
    parser.add_argument("--no_spec_augment", action="store_true")
    parser.add_argument("--abort_on_blank_collapse_step", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--save_every_steps", type=int, default=None)
    parser.add_argument("--amp_dtype", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--strategy", type=str, default=None, help="Lightning Fabric strategy (e.g. auto, ddp)")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--comet", action="store_true")
    parser.add_argument("--comet_project", type=str, default=None)
    parser.add_argument("--comet_workspace", type=str, default=None)
    parser.add_argument("--comet_experiment_key", type=str, default=None)
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args()


def _hydra_main() -> None:
    import hydra

    register_hydra_configs()

    @hydra.main(version_base=None, config_path=DEFAULT_CONFIG_DIR, config_name="stage1")
    def _run(cfg) -> None:
        train_stage1(
            model_cfg=to_dataclass(cfg.model, TurboCTCConfig),
            train_cfg=to_dataclass(cfg.train, BaseTrainConfig),
        )

    _run()


def main() -> None:
    if is_hydra_argv(sys.argv[1:]):
        _hydra_main()
        return

    args = _parse_args()
    if args.preset == "default":
        model_cfg = TurboCTCConfig()
        train_cfg = BaseTrainConfig()
    else:
        model_cfg = TurboCTCConfig.indonesian_41m(vocab_size=args.vocab_size)
        preset_map = {
            "indonesian_overfit": BaseTrainConfig.indonesian_overfit,
            "indonesian_mini": BaseTrainConfig.indonesian_mini_50h,
            "indonesian_full": BaseTrainConfig.indonesian_full,
            "indonesian_cooldown": BaseTrainConfig.indonesian_cooldown,
        }
        train_cfg = preset_map[args.preset]()

    if args.manifest is not None:
        train_cfg.manifest_path = args.manifest
    if args.val_manifest is not None:
        train_cfg.val_manifest_path = args.val_manifest
    if args.shard_urls is not None:
        train_cfg.shard_urls = args.shard_urls
    if args.val_shard_urls is not None:
        train_cfg.val_shard_urls = args.val_shard_urls
    if args.lhotse_cuts is not None:
        train_cfg.lhotse_cuts_path = args.lhotse_cuts
    if args.lhotse_recordings is not None:
        train_cfg.lhotse_recordings_path = args.lhotse_recordings
    if args.lhotse_supervisions is not None:
        train_cfg.lhotse_supervisions_path = args.lhotse_supervisions
    if args.lhotse_shar_dir is not None:
        train_cfg.lhotse_shar_dir = args.lhotse_shar_dir
    if args.val_lhotse_cuts is not None:
        train_cfg.val_lhotse_cuts_path = args.val_lhotse_cuts
    if args.val_lhotse_shar_dir is not None:
        train_cfg.val_lhotse_shar_dir = args.val_lhotse_shar_dir
    if args.lhotse_corpus_weights is not None:
        train_cfg.lhotse_corpus_weights = args.lhotse_corpus_weights
    if args.text_mode is not None:
        train_cfg.text_mode = args.text_mode
    if args.balance_alpha is not None:
        train_cfg.balance_alpha = args.balance_alpha
    if args.tokenizer is not None:
        train_cfg.tokenizer_path = args.tokenizer
    if args.output_dir is not None:
        train_cfg.output_dir = args.output_dir
    if args.resume is not None:
        train_cfg.resume_from = args.resume
    if args.total_steps is not None:
        train_cfg.total_steps = args.total_steps
    if args.warmup_steps is not None:
        train_cfg.warmup_steps = args.warmup_steps
    if args.warmup_strategy is not None:
        train_cfg.warmup_strategy = args.warmup_strategy
    if args.max_batch_duration is not None:
        train_cfg.max_batch_duration_sec = args.max_batch_duration
    if args.bucket_pool_size is not None:
        train_cfg.bucket_pool_size = args.bucket_pool_size
    if args.grad_accum is not None:
        train_cfg.grad_accum_steps = args.grad_accum
    if args.grad_clip_norm is not None:
        train_cfg.grad_clip_norm = args.grad_clip_norm
    if args.initial_lr is not None:
        train_cfg.initial_lr = args.initial_lr
    if args.max_lr is not None:
        train_cfg.max_lr = args.max_lr
    if args.optimizer is not None:
        train_cfg.optimizer = args.optimizer
    if args.spec_augment_warmup_steps is not None:
        train_cfg.spec_augment_warmup_steps = args.spec_augment_warmup_steps
    if args.no_spec_augment:
        train_cfg.spec_augment_enabled = False
    if args.abort_on_blank_collapse_step is not None:
        train_cfg.abort_on_blank_collapse_step = (
            args.abort_on_blank_collapse_step if args.abort_on_blank_collapse_step > 0 else None
        )
    if args.num_workers is not None:
        train_cfg.num_workers = args.num_workers
    if args.save_every_steps is not None:
        train_cfg.save_every_steps = args.save_every_steps
    if args.amp_dtype is not None:
        train_cfg.amp_dtype = args.amp_dtype
    if args.strategy is not None:
        train_cfg.strategy = args.strategy
    if args.tensorboard:
        train_cfg.use_tensorboard = True
    if args.comet:
        train_cfg.use_comet = True
    if args.comet_project is not None:
        train_cfg.comet_project = args.comet_project
    if args.comet_workspace is not None:
        train_cfg.comet_workspace = args.comet_workspace
    if args.comet_experiment_key is not None:
        train_cfg.comet_experiment_key = args.comet_experiment_key
    if args.smoke_test:
        train_cfg.smoke_test = True

    train_stage1(model_cfg=model_cfg, train_cfg=train_cfg)


if __name__ == "__main__":
    main()
