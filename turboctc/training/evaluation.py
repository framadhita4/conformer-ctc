"""Validation batch materialization and CTC evaluation loop."""

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from turboctc.config import TurboCTCConfig
from turboctc.data.collate import collate_ctc_batch
from turboctc.data.datasets import ManifestDataset
from turboctc.data.lhotse import build_lhotse_dataloader, has_lhotse_source
from turboctc.data.samplers import BucketedDurationBatchSampler
from turboctc.data.streaming import WebDatasetTarStreamDataset
from turboctc.models.ctc import GraniteTurboCTC
from turboctc.preprocessing.features import AcousticFrontend
from turboctc.preprocessing.text import IndonesianBPETokenizer
from turboctc.training.metrics import compute_cer_wer_breakdown, ctc_greedy_collapse


def decode_ids(ids: List[int], tokenizer: Optional[IndonesianBPETokenizer]) -> str:
    if tokenizer is not None:
        return tokenizer.decode(ids)
    return " ".join(str(t) for t in ids)


def extract_texts_from_batch(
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
        out.append(decode_ids(tok_ids, tokenizer))
    return out


def build_val_batches(
    model_cfg: TurboCTCConfig,
    train_cfg: Any,
    tokenizer: Optional[IndonesianBPETokenizer],
    max_val_batches: int = 50,
) -> List[Dict[str, Any]]:
    """Pre-materialize validation batches so fixed dev samples remain identical across evals."""
    text_mode = getattr(train_cfg, "text_mode", "lowercase")
    if text_mode == "auto":
        text_mode = "lowercase"
    numbers_to_words = getattr(train_cfg, "numbers_to_words", None)
    if has_lhotse_source(train_cfg, val=True):
        val_loader, _ = build_lhotse_dataloader(
            cuts_path=getattr(train_cfg, "val_lhotse_cuts_path", None),
            shar_dir=getattr(train_cfg, "val_lhotse_shar_dir", None),
            sample_rate=model_cfg.sample_rate,
            max_duration=train_cfg.max_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=train_cfg.filter_ctc_invalid,
            max_ctc_length_ratio=1.0,
            tokenizer=tokenizer,
            noise_prob=0.0,
            num_buckets=getattr(train_cfg, "lhotse_num_buckets", 10),
            buffer_size=getattr(train_cfg, "lhotse_buffer_size", 20000),
            shuffle=False,
            shuffle_shards=False,
            num_workers=0,
            pin_memory=False,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
        batches: List[Dict[str, Any]] = []
        for i, batch in enumerate(val_loader):
            batches.append(batch)
            if i + 1 >= max_val_batches:
                break
        return batches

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
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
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
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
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
    device: Optional[torch.device] = None,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    num_fixed_samples: int = 3,
    fabric: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate val loss, blank ratio, CER, WER (Sub/Del/Ins), and fixed dev samples."""
    was_model_training = raw_model.training
    was_fe_training = frontend.training
    raw_model.eval()
    frontend.eval()

    target_device = fabric.device if fabric is not None else (device or next(raw_model.parameters()).device)

    total_loss = 0.0
    total_blank_frames = 0
    total_valid_frames = 0
    refs: List[str] = []
    hyps: List[str] = []
    fixed_samples: List[Tuple[str, str]] = []

    for batch in val_batches:
        wavs = batch["waveforms"].to(target_device)
        wav_lens = batch["waveform_lengths"].to(target_device)
        targets = batch["targets"].to(target_device)
        target_lens = batch["target_lengths"].to(target_device)

        if fabric is not None:
            with fabric.autocast():
                feats, feat_lens = frontend(wavs, wav_lens)
                outputs = raw_model(feats, feature_lengths=feat_lens)
                loss, _ = raw_model.compute_ctc_loss(outputs, targets, target_lens)
        else:
            with torch.amp.autocast(device_type=target_device.type, dtype=amp_dtype, enabled=amp_enabled):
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

        batch_refs = extract_texts_from_batch(batch, tokenizer)
        for b in range(preds.shape[0]):
            seq = preds[b, : int(out_lens[b].item())].tolist()
            collapsed = ctc_greedy_collapse(seq, blank_id=raw_model.cfg.blank_id)
            hyp_text = decode_ids(collapsed, tokenizer)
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
