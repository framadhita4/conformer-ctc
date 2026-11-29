"""Stage 1: Base Conformer-CTC training with 4-stage gatekeeping, health monitoring, and Kaggle resume."""

import comet_ml
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from turboctc.config import BaseTrainConfig, TurboCTCConfig
from turboctc.data import (
    BalancedDurationBatchSampler,
    BucketedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    WebDatasetTarStreamDataset,
    collate_ctc_batch,
)
from turboctc.features import AcousticFrontend, SpecAugment
from turboctc.model import GraniteTurboCTC
from turboctc.optim import build_optimizer_and_scheduler
from turboctc.text import (
    IndonesianBPETokenizer,
    compute_cer_wer_breakdown,
    ctc_greedy_collapse,
)


def _enable_line_buffering() -> None:
    """Ensure stdout/stderr flush per line even inside notebook/piped subprocesses."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass


def _log(msg: str) -> None:
    """Print log message with immediate flush for real-time notebook visibility."""
    print(msg, flush=True)


def _format_duration(seconds: float) -> str:
    """Format elapsed/ETA seconds into a compact human-readable string."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _resolve_amp(device: torch.device, use_amp: bool, amp_dtype: str) -> Tuple[bool, torch.dtype, Optional[Any]]:
    """Select bf16 (SM80+) or fp16 + GradScaler (Kaggle T4/P100) safely."""
    if not use_amp or device.type != "cuda" or amp_dtype == "fp32":
        return False, torch.float32, None

    if amp_dtype == "bf16":
        return True, torch.bfloat16, None
    if amp_dtype == "fp16":
        return True, torch.float16, torch.amp.GradScaler("cuda")

    # "auto": bf16 on Ampere+ (SM80+), fp16 + GradScaler on Turing/Pascal (T4/P100)
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return True, torch.bfloat16, None
    return True, torch.float16, torch.amp.GradScaler("cuda")


def _compute_blank_ratio(logits: torch.Tensor, output_lengths: torch.Tensor, blank_id: int = 0) -> float:
    """Fraction of valid encoder output frames whose argmax prediction is `<blank>`."""
    preds = logits.argmax(dim=-1)  # (B, T)
    valid_mask = torch.arange(preds.shape[1], device=preds.device).unsqueeze(0) < output_lengths.unsqueeze(1)
    total_frames = int(valid_mask.sum().item())
    if total_frames == 0:
        return 1.0
    blank_frames = int(((preds == blank_id) & valid_mask).sum().item())
    return blank_frames / float(total_frames)


def _decode_ids(ids: List[int], tokenizer: Optional[IndonesianBPETokenizer]) -> str:
    if tokenizer is not None:
        return tokenizer.decode(ids)
    return " ".join(str(t) for t in ids)


def _extract_texts_from_batch(
    batch: Dict[str, Any],
    tokenizer: Optional[IndonesianBPETokenizer],
) -> List[str]:
    if "texts" in batch and batch["texts"]:
        return [str(t) for t in batch["texts"]]
    targets = batch["targets"]
    tgt_lens = batch["target_lengths"]
    out: List[str] = []
    for i in range(targets.shape[0]):
        tok_ids = targets[i, : int(tgt_lens[i].item())].tolist()
        out.append(_decode_ids(tok_ids, tokenizer))
    return out


def _setup_ddp(device_arg: Optional[str]) -> Tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return device, rank, world_size, True

    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    return device, 0, 1, False


def _build_train_loader(
    model_cfg: TurboCTCConfig,
    train_cfg: BaseTrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    steps_target: int,
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, Any, bool]:
    """Build DataLoader for manifest, streaming tar shards, or synthetic smoke data."""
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
        max_dur = min(train_cfg.max_batch_duration_sec, 12.0) if train_cfg.smoke_test else train_cfg.max_batch_duration_sec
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


def _build_val_batches(
    model_cfg: TurboCTCConfig,
    train_cfg: BaseTrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    max_val_batches: int = 50,
) -> List[Dict[str, Any]]:
    """Pre-materialize validation batches so fixed 3 dev samples remain identical across evals."""
    if train_cfg.val_shard_urls:
        ds = WebDatasetTarStreamDataset(
            shard_urls=train_cfg.val_shard_urls,
            sample_rate=model_cfg.sample_rate,
            max_batch_duration_sec=train_cfg.max_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=train_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=1.0,
            tokenizer=tokenizer,
            shuffle_buffer_size=1,
            bucket_pool_size=64,
            noise_prob=0.0,
            infinite=False,
        )
        batches: List[Dict[str, Any]] = []
        for i, batch in enumerate(ds):
            batches.append(batch)
            if i + 1 >= max_val_batches:
                break
        return batches

    if not train_cfg.val_manifest_path:
        return []

    val_ds = ManifestDataset(
        manifest_path=train_cfg.val_manifest_path,
        sample_rate=model_cfg.sample_rate,
        noise_prob=0.0,
        min_duration_sec=train_cfg.min_duration_sec,
        max_duration_sec=train_cfg.max_duration_sec,
        filter_ctc_invalid=train_cfg.filter_ctc_invalid,
        max_ctc_length_ratio=1.0,
        tokenizer=tokenizer,
    )
    val_sampler = BucketedDurationBatchSampler(
        records=val_ds.records,
        max_batch_duration_sec=train_cfg.max_batch_duration_sec,
        shuffle=False,
    )
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_ctc_batch, num_workers=0)
    batches = []
    for i, batch in enumerate(val_loader):
        batches.append(batch)
        if i + 1 >= max_val_batches:
            break
    return batches


@torch.inference_mode()
def evaluate_validation(
    raw_model: GraniteTurboCTC,
    frontend: AcousticFrontend,
    val_batches: List[Dict[str, Any]],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    tokenizer: Optional[IndonesianBPETokenizer],
    num_fixed_samples: int = 3,
) -> Dict[str, Any]:
    """Evaluate val loss, blank ratio, CER, WER (Sub/Del/Ins), and fixed dev samples."""
    was_model_training = raw_model.training
    was_fe_training = frontend.training
    raw_model.eval()
    frontend.eval()

    total_loss = 0.0
    total_blank_frames = 0
    total_valid_frames = 0
    refs: List[str] = []
    hyps: List[str] = []
    fixed_samples: List[Tuple[str, str]] = []

    for batch in val_batches:
        wavs = batch["waveforms"].to(device)
        wav_lens = batch["waveform_lengths"].to(device)
        targets = batch["targets"].to(device)
        target_lens = batch["target_lengths"].to(device)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            feats, feat_lens = frontend(wavs, wav_lens)
            outputs = raw_model(feats, feature_lengths=feat_lens)
            loss, _ = raw_model.compute_ctc_loss(outputs, targets, target_lens)

        total_loss += float(loss.item())

        logits = outputs["logits"]
        out_lens = outputs["output_lengths"]
        preds = logits.argmax(dim=-1)
        valid_mask = torch.arange(preds.shape[1], device=preds.device).unsqueeze(0) < out_lens.unsqueeze(1)
        total_valid_frames += int(valid_mask.sum().item())
        total_blank_frames += int(((preds == raw_model.cfg.blank_id) & valid_mask).sum().item())

        batch_refs = _extract_texts_from_batch(batch, tokenizer)
        for b in range(preds.shape[0]):
            seq = preds[b, : int(out_lens[b].item())].tolist()
            collapsed = ctc_greedy_collapse(seq, blank_id=raw_model.cfg.blank_id)
            hyp_text = _decode_ids(collapsed, tokenizer)
            ref_text = batch_refs[b]
            refs.append(ref_text)
            hyps.append(hyp_text)
            if len(fixed_samples) < num_fixed_samples:
                fixed_samples.append((ref_text, hyp_text))

    if was_model_training:
        raw_model.train()
    if was_fe_training:
        frontend.train()

    n_batches = max(1, len(val_batches))
    err_metrics = compute_cer_wer_breakdown(refs, hyps)
    return {
        "val_loss": total_loss / n_batches,
        "val_blank_ratio": total_blank_frames / max(1, total_valid_frames),
        "fixed_samples": fixed_samples,
        **err_metrics,
    }


def _save_checkpoint(
    path: str,
    raw_model: GraniteTurboCTC,
    model_cfg: TurboCTCConfig,
    train_cfg: BaseTrainConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    global_step: int = 0,
    best_val_wer: float = float("inf"),
    epoch: int = 0,
) -> None:
    payload: Dict[str, Any] = {
        "model_state_dict": raw_model.state_dict(),
        "model_config": model_cfg,
        "train_config": train_cfg,
        "global_step": global_step,
        "best_val_wer": best_val_wer,
        "epoch": epoch,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _init_loggers(train_cfg: BaseTrainConfig, model_cfg: TurboCTCConfig, is_main: bool):
    tb_writer = None
    comet_exp = None
    if not is_main:
        return tb_writer, comet_exp

    if train_cfg.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=os.path.join(train_cfg.output_dir, "tb"))
        except ImportError:
            _log("[Stage 1] TensorBoard not installed; skipping TensorBoard logging.")

    if train_cfg.use_comet:
        try:
            import comet_ml as _comet_ml

            exp_kwargs: Dict[str, Any] = {
                "project_name": train_cfg.comet_project,
                "auto_metric_logging": False,
            }
            if train_cfg.comet_workspace:
                exp_kwargs["workspace"] = train_cfg.comet_workspace

            if train_cfg.comet_experiment_key:
                comet_exp = _comet_ml.ExistingExperiment(
                    previous_experiment=train_cfg.comet_experiment_key,
                    **exp_kwargs,
                )
            else:
                comet_exp = _comet_ml.Experiment(**exp_kwargs)
                if hasattr(comet_exp, "get_key"):
                    train_cfg.comet_experiment_key = comet_exp.get_key()

            params = {
                **{f"model/{k}": v for k, v in vars(model_cfg).items()},
                **{f"train/{k}": v for k, v in vars(train_cfg).items()},
            }
            comet_exp.log_parameters(params)
        except ImportError:
            _log("[Stage 1] comet_ml not installed; skipping Comet ML logging.")
        except Exception as exc:
            _log(f"[Stage 1] Failed to initialize Comet ML ({exc}); skipping Comet ML logging.")

    return tb_writer, comet_exp


def _log_metrics(
    metrics_dict: Dict[str, float],
    step: int,
    jsonl_path: str,
    tb_writer: Optional[Any],
    comet_exp: Optional[Any],
) -> None:
    record = {"step": step, **metrics_dict}
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    if tb_writer is not None:
        for k, v in metrics_dict.items():
            tb_writer.add_scalar(k, v, step)
    if comet_exp is not None:
        comet_exp.log_metrics(metrics_dict, step=step)


def _run_overfit_gate(
    raw_model: GraniteTurboCTC,
    frontend: AcousticFrontend,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[Any],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    train_cfg: BaseTrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    jsonl_path: str,
    tb_writer: Optional[Any],
    comet_exp: Optional[Any],
) -> Dict[str, Any]:
    """Gate 2: Freeze a single batch (dropout=0, SpecAugment=off) and verify loss < 0.05 & exact decode."""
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

    wavs = fixed_batch["waveforms"].to(device)
    wav_lens = fixed_batch["waveform_lengths"].to(device)
    targets = fixed_batch["targets"].to(device)
    target_lens = fixed_batch["target_lengths"].to(device)

    steps_target = train_cfg.total_steps or train_cfg.overfit_steps
    raw_model.train()
    frontend.train()
    last_loss = float("inf")
    t_start = time.monotonic()

    for step in range(1, steps_target + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            feats, feat_lens = frontend(wavs, wav_lens)
            outputs = raw_model(feats, feature_lengths=feat_lens)
            loss, metrics = raw_model.compute_ctc_loss(outputs, targets, target_lens)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=train_cfg.grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=train_cfg.grad_clip_norm))
            optimizer.step()
        if not hasattr(scheduler, "total_steps") or scheduler.last_epoch < scheduler.total_steps:
            scheduler.step()

        last_loss = metrics["ctc_total"]
        if step == 1 or step % train_cfg.log_every_steps == 0 or step == steps_target:
            blank_ratio = _compute_blank_ratio(outputs["logits"].detach(), outputs["output_lengths"], raw_model.cfg.blank_id)
            lr_now = optimizer.param_groups[0]["lr"]
            pct = 100.0 * step / max(1, steps_target)
            elapsed = _format_duration(time.monotonic() - t_start)
            _log(
                f"[Gate 2 Overfit] step={step}/{steps_target} ({pct:.1f}%) | lr={lr_now:.2e} | "
                f"loss={last_loss:.4f} (final={metrics['ctc_final']:.4f}, inter={metrics['ctc_inter']:.4f}) | "
                f"blank={blank_ratio:.3f} | grad_norm={grad_norm:.2f} | elapsed={elapsed}"
            )
            _log_metrics(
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
        feats, feat_lens = frontend(wavs, wav_lens)
        decoded_ids = raw_model.greedy_decode(feats, feature_lengths=feat_lens)

    exact_matches = 0
    for b in range(max_items):
        tgt_ids = targets[b, : int(target_lens[b].item())].tolist()
        if decoded_ids[b] == tgt_ids:
            exact_matches += 1
        if b < 3:
            ref_txt = _decode_ids(tgt_ids, tokenizer)
            hyp_txt = _decode_ids(decoded_ids[b], tokenizer)
            _log(f"  [Overfit Sample {b+1}] REF: {ref_txt!r} | HYP: {hyp_txt!r}")

    passed = (last_loss < 0.05) and (exact_matches == max_items)
    status = "PASS" if passed else "FAIL"
    _log(
        f"[Gate 2 {status}] final_loss={last_loss:.4f} exact_matches={exact_matches}/{max_items}"
    )
    return {"passed": passed, "final_loss": last_loss, "exact_matches": exact_matches, "batch_size": max_items}


def train_stage1(
    model_cfg: Optional[TurboCTCConfig] = None,
    train_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    """Run Stage 1 CTC training (Gate 2 overfit, Gate 3 mini-run, or Gate 4 full/cooldown)."""
    _enable_line_buffering()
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

    device, rank, world_size, is_ddp = _setup_ddp(train_cfg.device)
    is_main = rank == 0
    if is_main:
        os.makedirs(train_cfg.output_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    amp_enabled, amp_dtype, scaler = _resolve_amp(device, train_cfg.use_amp, train_cfg.amp_dtype)

    tokenizer: Optional[IndonesianBPETokenizer] = None
    if train_cfg.tokenizer_path:
        tokenizer = IndonesianBPETokenizer(train_cfg.tokenizer_path, blank_id=model_cfg.blank_id)
        if tokenizer.vocab_size != model_cfg.vocab_size:
            if is_main:
                _log(
                    f"[Stage 1] Updating model_cfg.vocab_size {model_cfg.vocab_size} -> {tokenizer.vocab_size} "
                    f"to match tokenizer."
                )
            model_cfg.vocab_size = tokenizer.vocab_size

    spec_aug: Optional[SpecAugment] = None
    if train_cfg.spec_augment_enabled:
        spec_aug = SpecAugment(
            freq_mask_max=train_cfg.freq_mask_max,
            freq_mask_num_choices=train_cfg.freq_mask_num_choices,
            freq_mask_skip_prob=train_cfg.freq_mask_skip_prob,
            time_mask_max=train_cfg.time_mask_max,
            time_mask_max_ratio=train_cfg.time_mask_max_ratio,
            time_mask_width_ratio=train_cfg.time_mask_width_ratio,
            time_mask_num_range=train_cfg.time_mask_num_range,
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

    raw_model = GraniteTurboCTC(model_cfg).to(device)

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

    loader, sampler_or_ds, is_stream = _build_train_loader(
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
    )

    start_step = 0
    start_epoch = 0
    best_val_wer = float("inf")
    last_ckpt_path = os.path.join(train_cfg.output_dir, "last.pt")
    resume_path: Optional[str] = None
    if train_cfg.resume_from == "auto":
        if os.path.exists(last_ckpt_path):
            resume_path = last_ckpt_path
    elif train_cfg.resume_from:
        resume_path = train_cfg.resume_from

    if resume_path is not None and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if train_cfg.mode != "cooldown":
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler_state = dict(ckpt["scheduler_state_dict"])
                # Preserve extended total_steps if the resumed run targets more steps
                if hasattr(scheduler, "total_steps") and steps_target > int(scheduler_state.get("total_steps", 0)):
                    scheduler_state["total_steps"] = steps_target
                    if "_schedule_phases" in scheduler_state and len(scheduler_state["_schedule_phases"]) >= 2:
                        scheduler_state["_schedule_phases"][-1]["end_step"] = steps_target - 1
                scheduler.load_state_dict(scheduler_state)
            if scaler is not None and "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_step = int(ckpt.get("global_step", 0))
            start_epoch = int(ckpt.get("epoch", 0))
            best_val_wer = float(ckpt.get("best_val_wer", float("inf")))
            prev_train_cfg = ckpt.get("train_config")
            if train_cfg.comet_experiment_key is None and prev_train_cfg is not None:
                train_cfg.comet_experiment_key = getattr(prev_train_cfg, "comet_experiment_key", None)
        if is_main:
            _log(
                f"[Stage 1] Resumed from {resume_path} at step={start_step}, epoch={start_epoch} "
                f"(best_val_wer={best_val_wer:.4f})"
            )

    if not is_overfit and spec_aug is not None:
        frontend.spec_augment = spec_aug if start_step >= train_cfg.spec_augment_warmup_steps else None
        if is_main and frontend.spec_augment is None and train_cfg.spec_augment_warmup_steps > 0:
            _log(
                f"[Stage 1] Delaying SpecAugment until step={train_cfg.spec_augment_warmup_steps} "
                f"(current step={start_step})"
            )

    model: nn.Module = DDP(raw_model, device_ids=[device.index]) if is_ddp and device.type == "cuda" else (
        DDP(raw_model) if is_ddp else raw_model
    )

    tb_writer, comet_exp = _init_loggers(train_cfg, model_cfg, is_main)
    jsonl_path = os.path.join(train_cfg.output_dir, "metrics.jsonl")

    if is_main:
        total_params = sum(p.numel() for p in raw_model.parameters())
        _log(
            f"[Stage 1] mode={train_cfg.mode} params={total_params/1e6:.2f}M device={device} "
            f"amp={amp_enabled}({amp_dtype}) steps={steps_target} accum={train_cfg.grad_accum_steps}"
        )

    if is_overfit:
        _run_overfit_gate(
            raw_model=raw_model,
            frontend=frontend,
            loader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            train_cfg=train_cfg,
            tokenizer=tokenizer,
            jsonl_path=jsonl_path,
            tb_writer=tb_writer,
            comet_exp=comet_exp,
        )
        ckpt_path = os.path.join(train_cfg.output_dir, "stage1_base.pt")
        if is_main:
            _save_checkpoint(ckpt_path, raw_model, model_cfg, train_cfg, optimizer, scheduler, scaler, steps_target)
            if tb_writer is not None:
                tb_writer.close()
            if comet_exp is not None:
                comet_exp.end()
        if is_ddp:
            dist.barrier()
        return ckpt_path

    val_batches = _build_val_batches(model_cfg, train_cfg, tokenizer) if is_main else []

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
            wavs = batch["waveforms"].to(device, non_blocking=True)
            wav_lens = batch["waveform_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lengths"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                feats, feat_lens = frontend(wavs, wav_lens)
                outputs = model(feats, feature_lengths=feat_lens)
                loss, metrics = raw_model.compute_ctc_loss(outputs, targets, target_lens)
                scaled_loss = loss / grad_accum

            if not torch.isfinite(loss):
                nan_count += 1
                if is_main:
                    _log(f"[Stage 1 WARNING] Non-finite CTC loss at micro_step={micro_step} (nan_count={nan_count})")
                optimizer.zero_grad(set_to_none=True)
                continue

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if micro_step % grad_accum != 0:
                continue

            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=train_cfg.grad_clip_norm))
            if not math.isfinite(grad_norm):
                nan_count += 1
                if is_main:
                    _log(f"[Stage 1 WARNING] Non-finite grad_norm at step={opt_step + 1}; skipping step.")
                if scaler is not None:
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
                continue

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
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
                    _log(f"[Stage 1] Enabling SpecAugment at step={opt_step}")

            loss_val = metrics["ctc_total"]
            loss_history.append(loss_val)

            blank_ratio = _compute_blank_ratio(
                outputs["logits"].detach(), outputs["output_lengths"], raw_model.cfg.blank_id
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

                _log(
                    f"[Stage 1] step={opt_step}/{steps_target} ({pct:.1f}%) | lr={lr_now:.2e} | "
                    f"loss={loss_val:.4f} avg_loss={avg_loss:.4f} (final={metrics['ctc_final']:.4f}, inter={metrics['ctc_inter']:.4f}) | "
                    f"blank={blank_ratio:.3f} | grad_norm={grad_norm:.2f} | "
                    f"{sec_per_step:.2f}s/step | elapsed={_format_duration(elapsed_sec)} eta={_format_duration(eta_sec)}"
                )
                _log_metrics(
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

            # Kill-switch Rule 1: Step 500 health check
            if is_main and opt_step == 500 and len(loss_history) >= 20:
                early_avg = sum(loss_history[:10]) / 10.0
                recent_avg = sum(loss_history[-10:]) / 10.0
                if recent_avg >= early_avg or nan_count > 0:
                    _log(
                        f"[Kill-Switch Check @500] Warning: recent_loss={recent_avg:.4f} vs early={early_avg:.4f}, "
                        f"nan_count={nan_count}. Consider halving peak LR if oscillating."
                    )

            # Kill-switch Rule 2: Post-warmup blank collapse check (consecutive window, DDP-synchronized)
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
                if is_ddp:
                    abort_tensor = torch.tensor([1 if should_abort else 0], device=device, dtype=torch.int32)
                    dist.broadcast(abort_tensor, src=0)
                    should_abort = bool(abort_tensor.item())
                if should_abort:
                    msg = (
                        f"[Kill-Switch @step={opt_step}] Blank collapse detected "
                        f"(all {len(window)} consecutive steps > {train_cfg.blank_collapse_threshold:.2f}, "
                        f"avg_blank_ratio={avg_blank:.4f}). "
                        f"Lower peak LR 2-3x, lengthen warmup, or verify input_lengths / 8x downsampling."
                    )
                    if is_main:
                        _log(msg)
                        _save_checkpoint(
                            last_ckpt_path,
                            raw_model,
                            model_cfg,
                            train_cfg,
                            optimizer,
                            scheduler,
                            scaler,
                            opt_step,
                            best_val_wer,
                            epoch=epoch,
                        )
                    if is_ddp:
                        dist.barrier()
                    raise RuntimeError(msg)

            # Validation evaluation (5 signals: val loss, blank ratio, CER/WER Sub/Del/Ins, 3 fixed samples)
            if is_main and val_batches and (opt_step % train_cfg.eval_every_steps == 0 or opt_step == steps_target):
                eval_t0 = time.monotonic()
                eval_res = evaluate_validation(
                    raw_model=raw_model,
                    frontend=frontend,
                    val_batches=val_batches,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    tokenizer=tokenizer,
                    num_fixed_samples=train_cfg.num_fixed_dev_samples,
                )
                eval_dur = _format_duration(time.monotonic() - eval_t0)
                total_elapsed = _format_duration(time.monotonic() - train_start_t)
                _log(
                    f"[Eval @step={opt_step}] ({eval_dur}, elapsed={total_elapsed}) "
                    f"val_loss={eval_res['val_loss']:.4f} "
                    f"blank={eval_res['val_blank_ratio']:.3f} cer={eval_res['cer']:.4f} "
                    f"wer={eval_res['wer']:.4f} (S={eval_res['wer_sub']:.3f}, "
                    f"D={eval_res['wer_del']:.3f}, I={eval_res['wer_ins']:.3f})"
                )
                for idx_s, (r_txt, h_txt) in enumerate(eval_res["fixed_samples"], start=1):
                    _log(f"  [DEV #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}")
                if comet_exp is not None and eval_res["fixed_samples"]:
                    sample_lines = "\n".join(
                        f"[DEV #{idx_s}] REF: {r_txt!r} | HYP: {h_txt!r}"
                        for idx_s, (r_txt, h_txt) in enumerate(eval_res["fixed_samples"], start=1)
                    )
                    comet_exp.log_text(sample_lines, step=opt_step)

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
                    opt_step,
                    jsonl_path,
                    tb_writer,
                    comet_exp,
                )

                if eval_res["wer"] < best_val_wer:
                    best_val_wer = eval_res["wer"]
                    no_improve_evals = 0
                    _save_checkpoint(
                        best_ckpt_path,
                        raw_model,
                        model_cfg,
                        train_cfg,
                        optimizer,
                        scheduler,
                        scaler,
                        opt_step,
                        best_val_wer,
                        epoch=epoch,
                    )
                    _log(f"[Stage 1] New best val_wer={best_val_wer:.4f} saved to {best_ckpt_path}")
                else:
                    no_improve_evals += 1
                    if train_cfg.early_stop_patience is not None and no_improve_evals >= train_cfg.early_stop_patience:
                        _log(f"[Stage 1] Early stopping triggered after {no_improve_evals} evals without improvement.")
                        break

            # Periodic checkpoint survival
            if is_main and train_cfg.save_every_steps > 0 and (opt_step % train_cfg.save_every_steps == 0):
                _save_checkpoint(
                    last_ckpt_path,
                    raw_model,
                    model_cfg,
                    train_cfg,
                    optimizer,
                    scheduler,
                    scaler,
                    opt_step,
                    best_val_wer,
                    epoch=epoch,
                )
                _log(f"[Stage 1] Saved periodic checkpoint @step={opt_step} -> {last_ckpt_path}")

            if opt_step >= steps_target:
                break

        if not had_batch:
            break
        if train_cfg.early_stop_patience is not None and no_improve_evals >= train_cfg.early_stop_patience:
            break

    ckpt_path = os.path.join(train_cfg.output_dir, "stage1_base.pt")
    if is_main:
        _save_checkpoint(
            last_ckpt_path,
            raw_model,
            model_cfg,
            train_cfg,
            optimizer,
            scheduler,
            scaler,
            opt_step,
            best_val_wer,
            epoch=epoch,
        )
        _save_checkpoint(
            ckpt_path,
            raw_model,
            model_cfg,
            train_cfg,
            optimizer,
            scheduler,
            scaler,
            opt_step,
            best_val_wer,
            epoch=epoch,
        )
        _log(f"[Stage 1] Saved base checkpoint to {ckpt_path}")
        if tb_writer is not None:
            tb_writer.close()
        if comet_exp is not None:
            comet_exp.end()

    if is_ddp:
        dist.barrier()
    return ckpt_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Conformer-CTC Training (Indonesian 70M / Gatekeeping)")
    parser.add_argument(
        "--preset",
        choices=["default", "indonesian_overfit", "indonesian_mini", "indonesian_full", "indonesian_cooldown"],
        default="default",
    )
    parser.add_argument("--vocab_size", type=int, default=2048)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--val_manifest", type=str, default=None)
    parser.add_argument("--shard_urls", type=str, default=None)
    parser.add_argument("--val_shard_urls", type=str, default=None)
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
    parser.add_argument("--spec_augment_warmup_steps", type=int, default=None)
    parser.add_argument("--no_spec_augment", action="store_true")
    parser.add_argument("--non_causal", action="store_true")
    parser.add_argument(
        "--abort_on_blank_collapse_step",
        type=int,
        default=None,
        help="Step at which to abort on blank collapse (<= 0 disables)",
    )
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=None,
        help="Save periodic last.pt checkpoint every N steps (<= 0 disables)",
    )
    parser.add_argument("--amp_dtype", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--comet", action="store_true")
    parser.add_argument("--comet_project", type=str, default=None)
    parser.add_argument("--comet_workspace", type=str, default=None)
    parser.add_argument("--comet_experiment_key", type=str, default=None)
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.preset == "default":
        model_cfg = TurboCTCConfig()
        train_cfg = BaseTrainConfig()
    else:
        model_cfg = TurboCTCConfig.indonesian_80m(vocab_size=args.vocab_size)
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
    if args.spec_augment_warmup_steps is not None:
        train_cfg.spec_augment_warmup_steps = args.spec_augment_warmup_steps
    if args.no_spec_augment:
        train_cfg.spec_augment_enabled = False
    if args.non_causal:
        model_cfg.causal = False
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
