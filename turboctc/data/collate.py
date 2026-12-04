"""Batch collation helpers for CTC, distillation, and paired robust fine-tuning."""

from typing import Dict, List

import torch


def collate_ctc_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Collate variable-length waveforms and target CTC token sequences."""
    wavs = [item["waveform"] for item in batch]
    tokens = [item["tokens"] for item in batch]

    wav_lengths = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    max_wav = int(wav_lengths.max().item())
    padded_wavs = torch.zeros((len(wavs), max_wav), dtype=wavs[0].dtype)
    for i, w in enumerate(wavs):
        padded_wavs[i, : w.shape[0]] = w

    target_lengths = torch.tensor([t.shape[0] for t in tokens], dtype=torch.long)
    max_tgt = int(target_lengths.max().item())
    padded_targets = torch.zeros((len(tokens), max_tgt), dtype=torch.long)
    for i, t in enumerate(tokens):
        padded_targets[i, : t.shape[0]] = t

    out: Dict[str, object] = {
        "waveforms": padded_wavs,
        "waveform_lengths": wav_lengths,
        "targets": padded_targets,
        "target_lengths": target_lengths,
    }

    if "text" in batch[0]:
        out["texts"] = [str(item.get("text", "")) for item in batch]

    if "teacher_tokens" in batch[0]:
        t_toks = [item["teacher_tokens"] for item in batch]
        t_lens = torch.tensor([t.shape[0] for t in t_toks], dtype=torch.long)
        max_t_len = int(t_lens.max().item())
        padded_t = torch.zeros((len(t_toks), max_t_len), dtype=torch.long)
        for i, t in enumerate(t_toks):
            padded_t[i, : t.shape[0]] = t
        out["teacher_tokens"] = padded_t
        out["teacher_lengths"] = t_lens

    if "teacher_topk_ids" in batch[0]:
        k = batch[0]["teacher_topk_ids"].shape[-1]
        max_t_len = out["teacher_tokens"].shape[1]
        topk_ids = torch.zeros((len(batch), max_t_len, k), dtype=torch.long)
        topk_probs = torch.zeros((len(batch), max_t_len, k), dtype=torch.float32)
        for i, item in enumerate(batch):
            s = item["teacher_topk_ids"].shape[0]
            topk_ids[i, :s] = item["teacher_topk_ids"]
            topk_probs[i, :s] = item["teacher_topk_probs"]
        out["teacher_topk_ids"] = topk_ids
        out["teacher_topk_probs"] = topk_probs

    return out


def collate_robust_pair_batch(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    """Collate paired clean and distorted waveforms + shared target transcriptions (Stage 3)."""
    clean_wavs = [item["clean_waveform"] for item in batch]
    dist_wavs = [item["distorted_waveform"] for item in batch]
    tokens = [item["tokens"] for item in batch]

    clean_lengths = torch.tensor([w.shape[0] for w in clean_wavs], dtype=torch.long)
    dist_lengths = torch.tensor([w.shape[0] for w in dist_wavs], dtype=torch.long)
    max_clean = int(clean_lengths.max().item())
    max_dist = int(dist_lengths.max().item())

    padded_clean = torch.zeros((len(batch), max_clean), dtype=clean_wavs[0].dtype)
    padded_dist = torch.zeros((len(batch), max_dist), dtype=dist_wavs[0].dtype)
    for i in range(len(batch)):
        padded_clean[i, : clean_wavs[i].shape[0]] = clean_wavs[i]
        padded_dist[i, : dist_wavs[i].shape[0]] = dist_wavs[i]

    target_lengths = torch.tensor([t.shape[0] for t in tokens], dtype=torch.long)
    max_tgt = int(target_lengths.max().item())
    padded_targets = torch.zeros((len(tokens), max_tgt), dtype=torch.long)
    for i, t in enumerate(tokens):
        padded_targets[i, : t.shape[0]] = t

    return {
        "clean_waveforms": padded_clean,
        "clean_lengths": clean_lengths,
        "distorted_waveforms": padded_dist,
        "distorted_lengths": dist_lengths,
        "targets": padded_targets,
        "target_lengths": target_lengths,
    }
