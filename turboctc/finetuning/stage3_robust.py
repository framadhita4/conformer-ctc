"""Stage 3: Multi-Condition Robust Fine-Tuning & Parameter Interpolation (Section 3.3)."""

import copy
import math
import os
import time
from typing import Any, Dict, List, Optional

import lightning.fabric as lf
import torch
from torch.utils.data import DataLoader

from turboctc.augmentation.waveform import RobustDistortionPipeline
from turboctc.config import BaseTrainConfig, RobustTrainConfig, TurboCTCConfig
from turboctc.data import (
    BalancedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    build_lhotse_dataloader,
    collate_robust_pair_batch,
    has_lhotse_source,
)
from turboctc.finetuning.interpolation import interpolate_state_dicts
from turboctc.hydra_config import DEFAULT_CONFIG_DIR, register_hydra_configs, to_dataclass
from turboctc.models import GraniteTurboCTC
from turboctc.preprocessing.audio import load_audio_bank
from turboctc.preprocessing.text import IndonesianBPETokenizer
from turboctc.training.checkpoint import extract_sampler_state_dict, load_checkpoint
from turboctc.training.evaluation import build_val_batches, evaluate_validation
from turboctc.training.logging import init_loggers, log_metrics
from turboctc.training.metrics import compute_blank_ratio
from turboctc.training.optim import (
    build_optimizer,
    build_plateau_linear_scheduler,
)
from turboctc.training.runtime import (
    build_frontend,
    create_fabric,
    enable_line_buffering,
    format_duration,
    launch_fabric,
    log,
    resolve_resume_path,
    resolve_text_mode_from_checkpoint,
    unwrap_module,
)


def _save_stage3_resume_checkpoint(
    fabric: lf.Fabric,
    path: str,
    model: Any,
    theta_0: Dict[str, torch.Tensor],
    model_cfg: TurboCTCConfig,
    robust_cfg: RobustTrainConfig,
    optimizer: Any,
    scheduler: Any,
    global_step: int,
    epoch: int,
    best_val_wer: float,
    sampler: Optional[Any] = None,
) -> None:
    state: Dict[str, Any] = {
        "model_state_dict": model,
        "theta_0_state_dict": theta_0,
        "model_config": model_cfg,
        "robust_config": robust_cfg,
        "optimizer_state_dict": optimizer,
        "scheduler_state_dict": scheduler,
        "global_step": global_step,
        "epoch": epoch,
        "best_val_wer": best_val_wer,
    }
    precision_plugin = fabric.strategy.precision
    if hasattr(precision_plugin, "state_dict") and precision_plugin.state_dict():
        state["precision_state_dict"] = precision_plugin
    sampler_state = extract_sampler_state_dict(sampler, is_main=fabric.is_global_zero)
    if sampler_state is not None:
        state["sampler_state_dict"] = sampler_state
    fabric.save(path, state)


def _save_stage3_model_checkpoint(
    fabric: lf.Fabric,
    path: str,
    model: GraniteTurboCTC,
    model_cfg: TurboCTCConfig,
    robust_cfg: RobustTrainConfig,
    global_step: int,
    best_val_wer: float,
    interpolation_gamma: Optional[float] = None,
) -> None:
    payload: Dict[str, Any] = {
        "model_state_dict": model,
        "model_config": model_cfg,
        "robust_config": robust_cfg,
        "global_step": global_step,
        "best_val_wer": best_val_wer,
    }
    if interpolation_gamma is not None:
        payload["interpolation_gamma"] = float(interpolation_gamma)
    fabric.save(path, payload)


def _evaluate_and_log_stage3(
    *,
    fabric: lf.Fabric,
    unwrapped_model: GraniteTurboCTC,
    frontend: Any,
    val_batches: List[Dict[str, Any]],
    tokenizer: Optional[IndonesianBPETokenizer],
    num_fixed_samples: int,
    step: int,
    train_start_t: float,
    best_val_wer: float,
    jsonl_path: str,
    tb_writer: Optional[Any],
    comet_exp: Optional[Any],
    eval_tag: str = "Eval",
    metric_prefix: str = "val",
    sample_tag: str = "DEV",
) -> Dict[str, Any]:
    eval_t0 = time.monotonic()
    eval_res = evaluate_validation(
        raw_model=unwrapped_model,
        frontend=frontend,
        val_batches=val_batches,
        tokenizer=tokenizer,
        num_fixed_samples=num_fixed_samples,
        fabric=fabric,
    )
    eval_dur = format_duration(time.monotonic() - eval_t0)
    total_elapsed = format_duration(time.monotonic() - train_start_t)
    best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
    log(
        f"[Stage 3 {eval_tag} @step={step}] ({eval_dur}, elapsed={total_elapsed}) "
        f"val_loss={eval_res['val_loss']:.4f} blank={eval_res['val_blank_ratio']:.3f} "
        f"cer={eval_res['cer']:.4f} wer={eval_res['wer']:.4f} "
        f"(S={eval_res['wer_sub']:.3f}, D={eval_res['wer_del']:.3f}, "
        f"I={eval_res['wer_ins']:.3f}, best_wer={best_wer_str})"
    )
    fixed_samples = eval_res.get("fixed_samples", [])
    for idx_s, (r_txt, h_txt) in enumerate(fixed_samples, start=1):
        log(f"  [{sample_tag} #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}")
    if comet_exp is not None and fixed_samples:
        sample_lines = "\n".join(
            f"[{sample_tag} #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}"
            for idx_s, (r_txt, h_txt) in enumerate(fixed_samples, start=1)
        )
        comet_exp.log_text(sample_lines, step=step)

    log_metrics(
        {
            f"{metric_prefix}/loss": eval_res["val_loss"],
            f"{metric_prefix}/blank_ratio": eval_res["val_blank_ratio"],
            f"{metric_prefix}/cer": eval_res["cer"],
            f"{metric_prefix}/wer": eval_res["wer"],
            f"{metric_prefix}/wer_sub": eval_res["wer_sub"],
            f"{metric_prefix}/wer_del": eval_res["wer_del"],
            f"{metric_prefix}/wer_ins": eval_res["wer_ins"],
        },
        step,
        jsonl_path,
        tb_writer,
        comet_exp,
    )
    return eval_res


def train_stage3(
    model_cfg: Optional[TurboCTCConfig] = None,
    robust_cfg: Optional[RobustTrainConfig] = None,
    base_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    """Run Stage 3 paired clean/distorted robust fine-tuning + parameter interpolation via Lightning Fabric."""
    enable_line_buffering()
    model_cfg = copy.deepcopy(model_cfg or TurboCTCConfig())
    robust_cfg = copy.deepcopy(robust_cfg or RobustTrainConfig())
    base_cfg = copy.deepcopy(base_cfg or BaseTrainConfig())

    fabric = create_fabric(
        device_arg=robust_cfg.device,
        use_amp=robust_cfg.use_amp,
        amp_dtype=robust_cfg.amp_dtype,
        strategy=robust_cfg.strategy,
    )

    def _run_stage3(fabric: lf.Fabric) -> str:
        nonlocal model_cfg
        is_main = fabric.is_global_zero
        rank = fabric.global_rank
        world_size = fabric.world_size
        device = fabric.device

        if is_main:
            os.makedirs(robust_cfg.output_dir, exist_ok=True)
        fabric.barrier()

        last_ckpt_path = os.path.join(robust_cfg.output_dir, "last.pt")
        resume_path = resolve_resume_path(robust_cfg.output_dir, robust_cfg.resume_from)

        has_stage2_ckpt = robust_cfg.stage2_ckpt is not None and os.path.exists(robust_cfg.stage2_ckpt)
        upstream_payload = None
        if has_stage2_ckpt:
            upstream_payload = load_checkpoint(fabric, robust_cfg.stage2_ckpt)
            model_cfg = copy.deepcopy(upstream_payload.get("model_config", model_cfg))
            raw_model = GraniteTurboCTC(model_cfg)
            raw_model.load_state_dict(upstream_payload["model_state_dict"])
            if is_main:
                s2_step = upstream_payload.get("global_step", "?")
                s2_wer = upstream_payload.get("best_val_wer")
                s2_wer_str = f"{s2_wer:.4f}" if isinstance(s2_wer, (int, float)) and math.isfinite(s2_wer) else "N/A"
                log(
                    f"[Stage 3] Loaded Stage 2 weights (theta_0) from {robust_cfg.stage2_ckpt} "
                    f"(step={s2_step}, best_wer={s2_wer_str}, vocab={model_cfg.vocab_size})"
                )
        elif resume_path is not None and os.path.exists(resume_path):
            upstream_payload = load_checkpoint(fabric, resume_path)
            model_cfg = copy.deepcopy(upstream_payload.get("model_config", model_cfg))
            raw_model = GraniteTurboCTC(model_cfg)
        else:
            if is_main and robust_cfg.stage2_ckpt is not None:
                log(
                    f"[Stage 3 WARNING] stage2_ckpt not found at {robust_cfg.stage2_ckpt}; "
                    f"initializing from scratch."
                )
            raw_model = GraniteTurboCTC(model_cfg)

        resolve_text_mode_from_checkpoint(
            robust_cfg,
            upstream_payload,
            stage_label="Stage 3",
            is_main=is_main,
        )

        theta_0 = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

        frontend, _ = build_frontend(model_cfg, base_cfg, device, include_spec_augment=True)
        frontend = fabric.to_device(frontend)

        noise_bank = (
            load_audio_bank(robust_cfg.noise_bank_path, target_sr=model_cfg.sample_rate)
            if robust_cfg.noise_bank_path
            else None
        )
        rir_bank = (
            load_audio_bank(robust_cfg.rir_bank_path, target_sr=model_cfg.sample_rate)
            if robust_cfg.rir_bank_path
            else None
        )

        distortion_pipeline = RobustDistortionPipeline(
            sample_rate=model_cfg.sample_rate,
            speed_factors=robust_cfg.speed_factors,
            noise_prob=robust_cfg.noise_prob,
            noise_snr_range=robust_cfg.noise_snr_range,
            reverb_prob=robust_cfg.reverb_prob,
            bandwidth_prob=robust_cfg.bandwidth_prob,
            codec_prob=robust_cfg.codec_prob,
            noise_bank=noise_bank,
            rir_bank=rir_bank,
        )

        configured_steps = robust_cfg.total_steps or (4 if robust_cfg.smoke_test else None)
        tokenizer = (
            IndonesianBPETokenizer(robust_cfg.tokenizer_path, blank_id=model_cfg.blank_id)
            if robust_cfg.tokenizer_path
            else None
        )

        pin_mem = robust_cfg.pin_memory and (device.type == "cuda")
        is_lhotse = not robust_cfg.smoke_test and has_lhotse_source(robust_cfg, val=False)
        if is_lhotse:
            loader, sampler = build_lhotse_dataloader(
                cuts_path=robust_cfg.lhotse_cuts_path,
                recordings_path=robust_cfg.lhotse_recordings_path,
                supervisions_path=robust_cfg.lhotse_supervisions_path,
                shar_dir=robust_cfg.lhotse_shar_dir,
                sample_rate=model_cfg.sample_rate,
                max_duration=robust_cfg.max_batch_duration_sec,
                min_duration_sec=robust_cfg.min_duration_sec,
                max_duration_sec=robust_cfg.max_duration_sec,
                filter_ctc_invalid=robust_cfg.filter_ctc_invalid,
                max_ctc_length_ratio=robust_cfg.ctc_max_length_ratio,
                tokenizer=tokenizer,
                robust_pipeline=distortion_pipeline,
                num_buckets=robust_cfg.lhotse_num_buckets,
                buffer_size=robust_cfg.lhotse_buffer_size,
                shuffle=True,
                shuffle_shards=robust_cfg.lhotse_shuffle_shards,
                num_workers=robust_cfg.num_workers,
                pin_memory=pin_mem,
                rank=rank,
                world_size=world_size,
                text_mode=robust_cfg.text_mode,
                numbers_to_words=robust_cfg.numbers_to_words,
                balance_alpha=robust_cfg.balance_alpha,
                corpus_weights=robust_cfg.lhotse_corpus_weights,
            )
            batches_per_epoch = configured_steps or max(1, sum(1 for _ in sampler))
            steps_target = robust_cfg.epochs * batches_per_epoch
        else:
            if robust_cfg.smoke_test or robust_cfg.manifest_path is None:
                dataset = SyntheticSmokeDataset(
                    num_samples=16,
                    sample_rate=model_cfg.sample_rate,
                    ctc_vocab_size=model_cfg.vocab_size,
                    robust_pipeline=distortion_pipeline,
                )
                max_dur = 10.0
                dl_workers = 0
            else:
                dataset = ManifestDataset(
                    manifest_path=robust_cfg.manifest_path,
                    sample_rate=model_cfg.sample_rate,
                    robust_pipeline=distortion_pipeline,
                    tokenizer=tokenizer,
                    text_mode=robust_cfg.text_mode,
                    numbers_to_words=robust_cfg.numbers_to_words,
                )
                max_dur = robust_cfg.max_batch_duration_sec
                dl_workers = robust_cfg.num_workers

            sampler = BalancedDurationBatchSampler(
                records=dataset.records,
                max_batch_duration_sec=max_dur,
                alpha=robust_cfg.balance_alpha,
                num_batches=configured_steps,
                rank=rank,
                world_size=world_size,
            )
            loader = DataLoader(
                dataset,
                batch_sampler=sampler,
                collate_fn=collate_robust_pair_batch,
                num_workers=dl_workers,
                pin_memory=pin_mem,
            )
            batches_per_epoch = len(sampler)
            steps_target = robust_cfg.epochs * batches_per_epoch

        optimizer = build_optimizer(
            raw_model,
            optimizer_type=robust_cfg.optimizer,
            lr=robust_cfg.initial_lr,
            weight_decay=robust_cfg.weight_decay,
            adamw_betas=robust_cfg.adamw_betas,
            adamw_eps=robust_cfg.adamw_eps,
            muon_lr=robust_cfg.muon_lr,
            muon_momentum=robust_cfg.muon_momentum,
            muon_nesterov=robust_cfg.muon_nesterov,
            muon_polar_express_steps=robust_cfg.muon_polar_express_steps,
            muon_adjust_lr=robust_cfg.muon_adjust_lr,
            muon_weight_decay=robust_cfg.muon_weight_decay,
        )

        scheduler = build_plateau_linear_scheduler(
            optimizer,
            initial_lr=robust_cfg.initial_lr,
            final_lr=robust_cfg.final_lr,
            total_steps=steps_target,
            plateau_fraction=robust_cfg.plateau_fraction,
        )

        model, optimizer = fabric.setup(raw_model, optimizer)
        loader = fabric.setup_dataloaders(loader, use_distributed_sampler=False)
        unwrapped_model = unwrap_module(model)

        start_epoch = 0
        global_step = 0
        best_val_wer = float("inf")

        if resume_path is not None and os.path.exists(resume_path):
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
            if "scaler_state_dict" in remainder and getattr(precision_plugin, "scaler", None) is not None:
                precision_plugin.scaler.load_state_dict(remainder["scaler_state_dict"])
            if not has_stage2_ckpt and "theta_0_state_dict" in remainder:
                theta_0 = {k: v.detach().cpu().clone() for k, v in remainder["theta_0_state_dict"].items()}
            global_step = int(load_state["global_step"])
            start_epoch = int(load_state["epoch"])
            best_val_wer = float(load_state["best_val_wer"])
            if "sampler_state_dict" in remainder and hasattr(sampler, "load_state_dict"):
                try:
                    sampler.load_state_dict(remainder["sampler_state_dict"])
                except Exception as exc:
                    if is_main:
                        log(
                            f"[Stage 3 WARNING] Could not restore sampler state ({exc}); "
                            f"continuing from epoch={start_epoch}."
                        )
            prev_robust_cfg = remainder.get("robust_config")
            if robust_cfg.comet_experiment_key is None and prev_robust_cfg is not None:
                robust_cfg.comet_experiment_key = getattr(prev_robust_cfg, "comet_experiment_key", None)
            if is_main:
                best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
                log(
                    f"[Stage 3] Resumed from {resume_path} at epoch={start_epoch}/{robust_cfg.epochs}, "
                    f"step={global_step}/{steps_target}, best_val_wer={best_wer_str}"
                )
        elif is_main:
            if robust_cfg.resume_from == "auto":
                log(f"[Stage 3] No resume checkpoint at {last_ckpt_path}; starting fresh.")
            elif robust_cfg.resume_from:
                log(f"[Stage 3 WARNING] Resume checkpoint not found at {robust_cfg.resume_from}; starting fresh.")

        tb_writer, comet_exp = init_loggers(robust_cfg, model_cfg, is_main, stage_tag="Stage 3")
        jsonl_path = os.path.join(robust_cfg.output_dir, "metrics.jsonl")
        val_batches = build_val_batches(model_cfg, robust_cfg, tokenizer) if is_main else []
        has_val = bool(val_batches)
        if world_size > 1:
            has_val = bool(fabric.broadcast(has_val, src=0))
        best_ckpt_path = os.path.join(robust_cfg.output_dir, "best_wer.pt")

        if is_main:
            total_params = sum(p.numel() for p in unwrapped_model.parameters())
            log(
                f"[Stage 3] Model: params={total_params / 1e6:.2f}M vocab={model_cfg.vocab_size} "
                f"causal={model_cfg.causal} | w={robust_cfg.distorted_loss_weight} "
                f"gamma={robust_cfg.interpolation_gamma}"
            )
            log(
                f"[Stage 3] Runtime: device={device}, world_size={world_size}, "
                f"precision={fabric.strategy.precision.precision}, text_mode={robust_cfg.text_mode}, "
                f"numbers_to_words={robust_cfg.numbers_to_words}, output_dir={robust_cfg.output_dir}"
            )
            log(
                f"[Stage 3] Optim: epochs={robust_cfg.epochs}, steps_per_epoch={batches_per_epoch}, "
                f"total_steps={steps_target}, max_batch_dur={robust_cfg.max_batch_duration_sec}s, "
                f"lr={robust_cfg.initial_lr:.2e}->{robust_cfg.final_lr:.2e} "
                f"(plateau={robust_cfg.plateau_fraction:.2f}), grad_clip={robust_cfg.grad_clip_norm}"
            )
            log(
                f"[Stage 3] Banks: noise_bank={len(noise_bank) if noise_bank else 0} clips, "
                f"rir_bank={len(rir_bank) if rir_bank else 0} clips"
            )
            if has_val:
                val_utts = sum(int(b["waveforms"].shape[0]) for b in val_batches)
                val_audio_sec = sum(
                    float(b["waveform_lengths"].sum().item()) / max(1, model_cfg.sample_rate)
                    for b in val_batches
                )
                log(
                    f"[Stage 3] Validation: {len(val_batches)} batches ({val_utts} utterances, "
                    f"{val_audio_sec:.1f}s audio), eval_every={robust_cfg.eval_every_steps} steps"
                )
            else:
                log("[Stage 3] Validation: disabled (no val_manifest_path, val_shard_urls, or val_lhotse source)")
            log(
                f"[Stage 3] Logging: log_every={robust_cfg.log_every_steps} steps, "
                f"save_every={robust_cfg.save_every_steps} steps, jsonl={jsonl_path}, "
                f"tb={tb_writer is not None}, comet={comet_exp is not None}"
            )

        start_step = global_step
        nan_count = 0
        loss_history: List[float] = []
        train_start_t = time.monotonic()
        last_log_t = train_start_t
        last_log_step = start_step

        model.train()
        frontend.train()
        w = robust_cfg.distorted_loss_weight

        if is_main and start_epoch >= robust_cfg.epochs:
            log(
                f"[Stage 3] Already completed {start_epoch}/{robust_cfg.epochs} epochs; "
                f"skipping training loop."
            )

        for epoch in range(start_epoch, robust_cfg.epochs):
            if global_step >= steps_target:
                break
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            epoch_start_t = time.monotonic()
            epoch_steps = 0
            epoch_skipped = 0
            epoch_total_loss = 0.0
            epoch_clean_loss = 0.0
            epoch_dist_loss = 0.0
            epoch_utts = 0
            epoch_audio_sec = 0.0

            if is_main:
                best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
                log(
                    f"[Stage 3] === Starting Epoch {epoch + 1}/{robust_cfg.epochs} "
                    f"(global_step={global_step}/{steps_target}, best_val_wer={best_wer_str}) ==="
                )

            for batch in loader:
                if global_step >= steps_target:
                    break

                clean_wavs = batch["clean_waveforms"]
                clean_lens = batch["clean_lengths"]
                dist_wavs = batch["distorted_waveforms"]
                dist_lens = batch["distorted_lengths"]
                targets = batch["targets"]
                target_lens = batch["target_lengths"]

                batch_utts = int(clean_wavs.shape[0])
                batch_audio_sec = float(clean_lens.sum().item()) / max(1, model_cfg.sample_rate)

                optimizer.zero_grad(set_to_none=True)

                with fabric.autocast():
                    clean_feats, clean_feat_lens = frontend(clean_wavs, clean_lens)
                    dist_feats, dist_feat_lens = frontend(dist_wavs, dist_lens)

                    out_clean = model(clean_feats, feature_lengths=clean_feat_lens)
                    out_dist = model(dist_feats, feature_lengths=dist_feat_lens)

                    loss_clean, _ = unwrapped_model.compute_ctc_loss(out_clean, targets, target_lens)
                    loss_dist, _ = unwrapped_model.compute_ctc_loss(out_dist, targets, target_lens)
                    loss = (1.0 - w) * loss_clean + w * loss_dist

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
                    epoch_skipped += 1
                    if is_main:
                        log(
                            f"[Stage 3 WARNING] Non-finite loss at epoch={epoch + 1} "
                            f"step={global_step + 1} (clean={loss_clean.item():.4f}, "
                            f"dist={loss_dist.item():.4f}, nan_count={nan_count}); skipping batch."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue

                fabric.backward(loss)
                grad_norm = float(
                    fabric.clip_gradients(
                        model,
                        optimizer,
                        max_norm=robust_cfg.grad_clip_norm,
                        error_if_nonfinite=False,
                    )
                )
                if not math.isfinite(grad_norm):
                    nan_count += 1
                    epoch_skipped += 1
                    scaler = getattr(fabric.strategy.precision, "scaler", None)
                    if is_main:
                        scale_info = f", scaler_scale={scaler.get_scale():.0f}" if scaler is not None else ""
                        log(
                            f"[Stage 3 WARNING] Non-finite grad_norm={grad_norm} at epoch={epoch + 1} "
                            f"step={global_step + 1}{scale_info} (nan_count={nan_count}); skipping optimizer step."
                        )
                    if scaler is not None:
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    continue

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                loss_val = float(loss.item())
                clean_val = float(loss_clean.item())
                dist_val = float(loss_dist.item())
                blank_clean = compute_blank_ratio(
                    out_clean["logits"].detach(), out_clean["output_lengths"], unwrapped_model.cfg.blank_id
                )
                blank_dist = compute_blank_ratio(
                    out_dist["logits"].detach(), out_dist["output_lengths"], unwrapped_model.cfg.blank_id
                )

                global_step += 1
                epoch_steps += 1
                epoch_total_loss += loss_val
                epoch_clean_loss += clean_val
                epoch_dist_loss += dist_val
                epoch_utts += batch_utts
                epoch_audio_sec += batch_audio_sec
                loss_history.append(loss_val)

                if is_main and (
                    global_step == 1
                    or global_step == start_step + 1
                    or (robust_cfg.log_every_steps > 0 and global_step % robust_cfg.log_every_steps == 0)
                    or global_step == steps_target
                ):
                    now_t = time.monotonic()
                    elapsed_sec = now_t - train_start_t
                    steps_window = max(1, global_step - last_log_step)
                    sec_per_step = (now_t - last_log_t) / steps_window
                    avg_sec_per_step = elapsed_sec / max(1, global_step - start_step)
                    eta_sec = max(0, steps_target - global_step) * avg_sec_per_step
                    pct = 100.0 * global_step / max(1, steps_target)
                    last_log_t = now_t
                    last_log_step = global_step

                    window_losses = loss_history[-steps_window:]
                    avg_loss = sum(window_losses) / max(1, len(window_losses))
                    lr_now = float(optimizer.param_groups[0]["lr"])

                    log(
                        f"[Stage 3] ep={epoch + 1}/{robust_cfg.epochs} step={global_step}/{steps_target} ({pct:.1f}%) | "
                        f"robust={loss_val:.4f} (avg={avg_loss:.4f}) clean={clean_val:.4f} dist={dist_val:.4f} | "
                        f"blank(c={blank_clean:.3f}, d={blank_dist:.3f}) | lr={lr_now:.2e} | "
                        f"gnorm={grad_norm:.2f} | utts={batch_utts} ({batch_audio_sec:.1f}s) | "
                        f"{sec_per_step:.2f}s/step | elapsed={format_duration(elapsed_sec)} eta={format_duration(eta_sec)}"
                    )
                    log_metrics(
                        {
                            "train/robust_loss": loss_val,
                            "train/avg_loss": avg_loss,
                            "train/loss_clean": clean_val,
                            "train/loss_dist": dist_val,
                            "train/blank_ratio_clean": blank_clean,
                            "train/blank_ratio_dist": blank_dist,
                            "train/grad_norm": grad_norm,
                            "train/lr": lr_now,
                            "train/sec_per_step": sec_per_step,
                            "train/epoch": float(epoch + 1),
                        },
                        global_step,
                        jsonl_path,
                        tb_writer,
                        comet_exp,
                    )

                if has_val and (
                    (robust_cfg.eval_every_steps > 0 and global_step % robust_cfg.eval_every_steps == 0)
                    or global_step == steps_target
                ):
                    is_new_best = False
                    prev_best_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
                    if is_main:
                        eval_res = _evaluate_and_log_stage3(
                            fabric=fabric,
                            unwrapped_model=unwrapped_model,
                            frontend=frontend,
                            val_batches=val_batches,
                            tokenizer=tokenizer,
                            num_fixed_samples=robust_cfg.num_fixed_dev_samples,
                            step=global_step,
                            train_start_t=train_start_t,
                            best_val_wer=best_val_wer,
                            jsonl_path=jsonl_path,
                            tb_writer=tb_writer,
                            comet_exp=comet_exp,
                        )
                        if eval_res["wer"] < best_val_wer:
                            best_val_wer = eval_res["wer"]
                            is_new_best = True

                    if world_size > 1:
                        is_new_best, best_val_wer = fabric.broadcast((is_new_best, best_val_wer), src=0)

                    if is_new_best:
                        _save_stage3_model_checkpoint(
                            fabric,
                            best_ckpt_path,
                            unwrapped_model,
                            model_cfg,
                            robust_cfg,
                            global_step=global_step,
                            best_val_wer=best_val_wer,
                        )
                        if is_main:
                            log(
                                f"[Stage 3] New best val_wer: {prev_best_str} -> {best_val_wer:.4f} "
                                f"(saved to {best_ckpt_path})"
                            )

                if robust_cfg.save_every_steps > 0 and global_step % robust_cfg.save_every_steps == 0:
                    _save_stage3_resume_checkpoint(
                        fabric,
                        last_ckpt_path,
                        model,
                        theta_0,
                        model_cfg,
                        robust_cfg,
                        optimizer,
                        scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        best_val_wer=best_val_wer,
                        sampler=sampler,
                    )
                    if is_main:
                        log(f"[Stage 3] Saved periodic resume checkpoint @step={global_step} -> {last_ckpt_path}")

                if global_step >= (epoch + 1) * batches_per_epoch or global_step >= steps_target:
                    break

            if is_main:
                epoch_dur = format_duration(time.monotonic() - epoch_start_t)
                if epoch_steps == 0:
                    log(
                        f"[Stage 3 WARNING] Epoch {epoch + 1}/{robust_cfg.epochs} ({epoch_dur}) finished with "
                        f"0 optimizer steps (skipped={epoch_skipped})."
                    )
                else:
                    ep_avg_total = epoch_total_loss / epoch_steps
                    ep_avg_clean = epoch_clean_loss / epoch_steps
                    ep_avg_dist = epoch_dist_loss / epoch_steps
                    log(
                        f"[Stage 3] === Finished Epoch {epoch + 1}/{robust_cfg.epochs} ({epoch_dur}) | "
                        f"epoch_steps={epoch_steps} global_step={global_step} | "
                        f"avg_robust={ep_avg_total:.4f} avg_clean={ep_avg_clean:.4f} avg_dist={ep_avg_dist:.4f} | "
                        f"utts={epoch_utts} audio={epoch_audio_sec / 3600.0:.2f}h skipped={epoch_skipped} ==="
                    )

            _save_stage3_resume_checkpoint(
                fabric,
                last_ckpt_path,
                model,
                theta_0,
                model_cfg,
                robust_cfg,
                optimizer,
                scheduler,
                global_step=global_step,
                epoch=epoch + 1,
                best_val_wer=best_val_wer,
                sampler=sampler,
            )
            if is_main:
                log(f"[Stage 3] Saved epoch {epoch + 1} resume checkpoint @step={global_step} -> {last_ckpt_path}")

        theta_r = {k: v.detach().cpu().clone() for k, v in unwrapped_model.state_dict().items()}
        raw_ckpt_path = os.path.join(robust_cfg.output_dir, "stage3_robust_raw.pt")
        _save_stage3_model_checkpoint(
            fabric,
            raw_ckpt_path,
            unwrapped_model,
            model_cfg,
            robust_cfg,
            global_step=global_step,
            best_val_wer=best_val_wer,
        )
        if is_main:
            log(f"[Stage 3] Saved raw fine-tuned checkpoint (theta_r) to {raw_ckpt_path}")

        theta_interp = interpolate_state_dicts(theta_0, theta_r, gamma=robust_cfg.interpolation_gamma)
        unwrapped_model.load_state_dict(theta_interp)

        if has_val and is_main:
            _evaluate_and_log_stage3(
                fabric=fabric,
                unwrapped_model=unwrapped_model,
                frontend=frontend,
                val_batches=val_batches,
                tokenizer=tokenizer,
                num_fixed_samples=robust_cfg.num_fixed_dev_samples,
                step=global_step,
                train_start_t=train_start_t,
                best_val_wer=best_val_wer,
                jsonl_path=jsonl_path,
                tb_writer=tb_writer,
                comet_exp=comet_exp,
                eval_tag=f"Interp Eval gamma={robust_cfg.interpolation_gamma}",
                metric_prefix="val_interp",
                sample_tag="DEV INTERP",
            )

        ckpt_path = os.path.join(robust_cfg.output_dir, "stage3_robust_interp.pt")
        _save_stage3_model_checkpoint(
            fabric,
            ckpt_path,
            unwrapped_model,
            model_cfg,
            robust_cfg,
            global_step=global_step,
            best_val_wer=best_val_wer,
            interpolation_gamma=robust_cfg.interpolation_gamma,
        )
        if is_main:
            total_elapsed = format_duration(time.monotonic() - train_start_t)
            best_wer_str = f"{best_val_wer:.4f}" if math.isfinite(best_val_wer) else "N/A"
            log(
                f"[Stage 3] Training complete in {total_elapsed} | final_step={global_step} | "
                f"best_val_wer={best_wer_str} | nan_skips={nan_count}"
            )
            log(f"[Stage 3] Saved interpolated checkpoint (gamma={robust_cfg.interpolation_gamma}) to {ckpt_path}")
            if tb_writer is not None:
                tb_writer.close()
            if comet_exp is not None:
                comet_exp.end()

        fabric.barrier()
        return ckpt_path

    return launch_fabric(fabric, _run_stage3)


def main() -> None:
    import hydra

    register_hydra_configs()

    @hydra.main(version_base=None, config_path=DEFAULT_CONFIG_DIR, config_name="stage3")
    def _run(cfg) -> None:
        train_stage3(
            model_cfg=to_dataclass(cfg.model, TurboCTCConfig),
            robust_cfg=to_dataclass(cfg.robust, RobustTrainConfig),
            base_cfg=to_dataclass(cfg.base, BaseTrainConfig),
        )

    _run()


if __name__ == "__main__":
    main()
