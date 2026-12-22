"""Offline Lhotse Shar-to-Shar basic speech + MUSAN noise augmentation pipeline."""

import os
import random
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from turboctc.augmentation.waveform import add_background_noise
from turboctc.data.lhotse import _extract_cut_text, _extract_cut_utt_id, _require_lhotse
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.noise_sampler import build_noise_sampler, format_noise_utt_id
from turboctc.prepare.lhotse.shar import (
    _SharUploadTracker,
    encode_waveform_bytes,
    make_supervision,
    write_cut_bytes_to_shar,
)
from turboctc.prepare.lhotse.shar_utils import open_augment_pass_cuts, validate_augment_bounds
from turboctc.preprocessing.audio import resample_waveform
from turboctc.preprocessing.text import normalize_text_for_mode


def augment_shar_noise(
    shar_dir: str,
    output_dir: str,
    *,
    musan_dir: Optional[str] = None,
    musan_subsets: Sequence[str] = ("noise", "music"),
    download_musan: bool = False,
    download_dir: Optional[str] = None,
    noise_bank: Optional[str] = None,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    snr_range: Tuple[float, float] = (0.0, 20.0),
    peak_limit: float = 0.99,
    id_prefix: str = "ns",
    sample_rate: int = 16000,
    repeat_source: Optional[bool] = None,
    max_source_passes: int = 100,
    shuffle_shards: bool = True,
    balance_alpha: Optional[float] = 0.8,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    tokenizer: Optional[Any] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    seed: int = 42,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    log_every: int = 500,
) -> Dict[str, Any]:
    """Read existing basic Lhotse Shar shards, mix MUSAN noise/music, and write new Shar shards."""
    clean_prefix = str(id_prefix or "").strip()
    if not clean_prefix:
        raise ValueError("`id_prefix` must be a non-empty string.")
    snr_min, snr_max = float(snr_range[0]), float(snr_range[1])
    if snr_min > snr_max:
        raise ValueError(f"Expected snr_range[0] <= snr_range[1], got {snr_range!r}.")
    if not (0.0 < peak_limit <= 1.0):
        raise ValueError(f"peak_limit must be in (0, 1], got {peak_limit}.")
    eff_max_passes, max_sec = validate_augment_bounds(
        min_duration_sec, max_duration_sec, max_hours, max_samples, repeat_source, max_source_passes
    )

    noise_sampler = build_noise_sampler(
        musan_dir=musan_dir, musan_subsets=musan_subsets, download_musan=download_musan,
        download_dir=download_dir, noise_bank=noise_bank, output_dir=output_dir, sample_rate=sample_rate,
    )
    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(int(seed))
    kept_cuts = source_cuts_seen = passes_completed = 0
    kept_sec = 0.0
    stop_requested = False

    with SharWriter(
        output_dir=output_dir, fields={"recording": audio_format},
        shard_size=shard_size, shard_offset=shard_offset,
    ) as writer:
        tracker = _SharUploadTracker(
            writer=writer, output_dir=output_dir, audio_format=audio_format,
            uploader=uploader, keep_cuts_local=keep_cuts_local, shard_offset=shard_offset,
        )
        for pass_idx in range(eff_max_passes):
            if stop_requested:
                break
            filtered = open_augment_pass_cuts(
                shar_dir=shar_dir, seed=int(seed) + pass_idx, shuffle_shards=shuffle_shards,
                balance_alpha=balance_alpha, corpus_weights=corpus_weights,
                min_duration_sec=min_duration_sec, max_duration_sec=max_duration_sec,
                tokenizer=tokenizer, filter_ctc_invalid=filter_ctc_invalid,
                frame_rate_hz=frame_rate_hz, max_ctc_length_ratio=max_ctc_length_ratio,
                text_mode=text_mode, numbers_to_words=numbers_to_words,
            )
            pass_source_seen = 0
            cuts_before = kept_cuts
            for cut in filtered:
                if stop_requested:
                    break
                pass_source_seen += 1
                source_cuts_seen += 1
                norm_text = normalize_text_for_mode(
                    _extract_cut_text(cut), text_mode=text_mode, numbers_to_words=numbers_to_words
                )
                if not norm_text:
                    continue
                try:
                    raw_arr = cut.load_audio()
                except Exception:
                    continue
                if raw_arr is None:
                    continue
                cut_sr = int(getattr(cut, "sampling_rate", sample_rate) or sample_rate)
                wav_t = resample_waveform(torch.from_numpy(np.asarray(raw_arr, dtype=np.float32)), cut_sr, sample_rate)
                if wav_t.numel() == 0:
                    continue
                dur = float(wav_t.numel() / float(sample_rate))
                if dur < min_duration_sec or dur > max_duration_sec:
                    continue
                if kept_cuts > 0 and kept_sec + dur > max_sec:
                    stop_requested = True
                    break
                if kept_cuts == 0 and dur > max_sec:
                    continue

                noise_clip, noise_tag = noise_sampler.sample(target_sec=dur, rng=rng)
                snr_db = rng.uniform(snr_min, snr_max)
                mixed_t = add_background_noise(wav_t, noise=noise_clip, snr_range=(snr_db, snr_db))
                peak = float(mixed_t.abs().max().item()) if mixed_t.numel() > 0 else 0.0
                if peak > peak_limit and peak > 0.0:
                    mixed_t = mixed_t * (peak_limit / peak)
                mixed_np = np.ascontiguousarray(mixed_t.detach().cpu().numpy(), dtype=np.float32)

                utt_id = format_noise_utt_id(clean_prefix, shard_offset, passes_completed, kept_cuts)
                src_custom = getattr(cut, "custom", None) or {}
                custom: Dict[str, Any] = {
                    "dataset": "musan_augmented",
                    "source_dataset": str(src_custom.get("dataset") or "basic") if isinstance(src_custom, dict) else "basic",
                    "source_id": _extract_cut_utt_id(cut),
                    "noise_source": noise_tag,
                    "snr_db": round(snr_db, 2),
                }
                write_cut_bytes_to_shar(
                    lhotse, writer, utt_id=utt_id, dur=dur,
                    sup=make_supervision(lhotse, utt_id, dur, norm_text), custom=custom,
                    audio_bytes=encode_waveform_bytes(mixed_np, sample_rate=sample_rate, audio_format=audio_format),
                    audio_format=audio_format, sample_rate=sample_rate,
                )
                kept_cuts += 1
                kept_sec += dur
                tracker.enqueue_closed()
                if log_every > 0 and kept_cuts % log_every == 0:
                    print(
                        f"[Lhotse Noise Augment] kept={kept_cuts:,} ({kept_sec / 3600.0:.2f}h) "
                        f"source_seen={source_cuts_seen:,} pass={passes_completed + 1}",
                        flush=True,
                    )
                if max_samples is not None and kept_cuts >= max_samples:
                    stop_requested = True
                    break

            passes_completed += 1
            if pass_source_seen == 0 or kept_cuts == cuts_before:
                break

    final_info = tracker.finalize(kept_cuts=kept_cuts, kept_sec=kept_sec)
    return {
        "output_dir": output_dir,
        "kept_cuts": kept_cuts,
        "kept_hours": round(kept_sec / 3600.0, 4),
        "source_cuts_seen": source_cuts_seen,
        "passes_completed": passes_completed,
        **final_info,
    }
