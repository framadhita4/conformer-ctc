"""Streaming Hugging Face dataset export to Lhotse Shar."""

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

from turboctc.data.lhotse import _require_lhotse
from turboctc.prepare.io import HFShardUploader, encode_sample_audio_to_bytes
from turboctc.prepare.lhotse.export_common import (
    _is_recoverable_stream_error,
    apply_saved_export_stats,
    empty_export_stats,
    iter_prefetched_queue,
    load_resume_state,
    passes_ctc_filter,
    resolve_export_state_paths,
    start_prefetch_thread,
    write_exported_cut,
)
from turboctc.prepare.lhotse.export_gs2_parallel import export_gs2_hf_parallel_to_lhotse_shar
from turboctc.prepare.lhotse.export_gs2_worker import _gs2_shar_worker
from turboctc.prepare.lhotse.export_sources import _build_hf_sample_iterator
from turboctc.prepare.lhotse.pnc import _apply_pnc_to_texts
from turboctc.prepare.lhotse.shar import _SharUploadTracker, save_json_state, write_cut_bytes_to_shar
from turboctc.prepare.pnc import BatchedPunctuationTruecaser, PncCacheStore, has_pnc_formatting
from turboctc.preprocessing.text import IndonesianBPETokenizer

_write_cut_bytes_to_shar = write_cut_bytes_to_shar

__all__ = [
    "_build_hf_sample_iterator",
    "_gs2_shar_worker",
    "_is_recoverable_stream_error",
    "_write_cut_bytes_to_shar",
    "export_gs2_hf_parallel_to_lhotse_shar",
    "export_samples_to_lhotse_shar",
]


def _write_sample_batch_to_shar(
    *,
    lhotse: Any,
    writer: Any,
    batch_buf: List[Tuple[str, Dict[str, Any]]],
    stats: Dict[str, Any],
    kept_sec: float,
    max_sec: float,
    max_samples: Optional[int],
    min_duration_sec: float,
    max_duration_sec: float,
    text_mode: str,
    numbers_to_words: Optional[bool],
    pnc_restorer: Optional[BatchedPunctuationTruecaser],
    pnc_mode: str,
    pnc_cache: Optional[PncCacheStore],
    tokenizer: Optional[IndonesianBPETokenizer],
    filter_ctc_invalid: bool,
    frame_rate_hz: float,
    max_ctc_length_ratio: float,
    default_dataset: str,
    log_every: int,
    tracker: Optional[_SharUploadTracker] = None,
    pool: Optional[ThreadPoolExecutor] = None,
) -> Tuple[float, bool]:
    """Run P&C restoration, audio encoding, filtering, and SharWriter output for one buffered batch."""
    if not batch_buf:
        return kept_sec, False

    def _encode_one(item: Tuple[str, Dict[str, Any], str]):
        uid, smp, n_txt = item
        try:
            audio_bytes, _ = encode_sample_audio_to_bytes(smp, target_sr=16000)
            dur_val = smp.get("duration")
            if dur_val is None:
                dur_val = lhotse.Recording.from_bytes(audio_bytes, recording_id=uid).duration
            return uid, smp, n_txt, audio_bytes, float(dur_val)
        except Exception:
            return uid, smp, n_txt, None, None

    norm_texts = _apply_pnc_to_texts(
        items=[(uid, str(s.get("text") or "")) for uid, s in batch_buf],
        restorer=pnc_restorer, pnc_mode=pnc_mode, text_mode=text_mode,
        numbers_to_words=numbers_to_words, cache_store=pnc_cache,
    )
    valid_items = []
    for (utt_id, sample), norm_text in zip(batch_buf, norm_texts):
        if not norm_text:
            stats["dropped_empty_text"] += 1
        else:
            valid_items.append((utt_id, sample, norm_text))

    encoded = list(pool.map(_encode_one, valid_items)) if (pool is not None and len(valid_items) > 1) else [_encode_one(it) for it in valid_items]
    stop_requested = False
    audio_fmt = next(iter(getattr(writer, "fields", {}).values()), "flac")

    for utt_id, sample, norm_text, audio_bytes, dur in encoded:
        if audio_bytes is None or dur is None:
            stats["dropped_audio"] += 1
            continue
        if dur < min_duration_sec or dur > max_duration_sec:
            stats["dropped_duration"] += 1
            continue
        if not passes_ctc_filter(norm_text, dur, tokenizer, filter_ctc_invalid, frame_rate_hz, max_ctc_length_ratio):
            stats["dropped_ctc_length"] += 1
            continue
        if stats["kept_cuts"] > 0 and kept_sec + dur > max_sec:
            stop_requested = True
            break
        if stats["kept_cuts"] == 0 and dur > max_sec:
            stats["dropped_duration"] += 1
            continue

        kept_sec = write_exported_cut(
            lhotse, writer, utt_id=utt_id, dur=dur, norm_text=norm_text,
            raw_text=str(sample.get("text") or ""),
            dataset_name=str(sample.get("dataset") or default_dataset),
            has_pnc=(text_mode == "pnc") and (pnc_mode != "none" or has_pnc_formatting(norm_text)),
            audio_bytes=audio_bytes, audio_format=audio_fmt,
            stats=stats, kept_sec=kept_sec, log_every=log_every,
        )
        if tracker is not None:
            tracker.enqueue_closed()
        if max_samples is not None and stats["kept_cuts"] >= max_samples:
            stop_requested = True
            break

    batch_buf.clear()
    return kept_sec, stop_requested


def export_samples_to_lhotse_shar(
    samples: Iterable[Dict[str, Any]],
    output_dir: str,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    pnc_restorer: Optional[BatchedPunctuationTruecaser] = None,
    pnc_mode: str = "none",
    pnc_cache: Optional[PncCacheStore] = None,
    pnc_batch_size: int = 128,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    default_dataset: str = "custom",
    log_every: int = 500,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    num_workers: int = 1,
    resume: bool = False,
) -> Dict[str, Any]:
    """Stream speech samples, optionally restore P&C & expand numbers, and write Lhotse Shar shards."""
    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    os.makedirs(output_dir, exist_ok=True)
    state_path, _ = resolve_export_state_paths(output_dir)
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    stats = empty_export_stats(output_dir)
    kept_sec = 0.0
    resume_seen = 0
    eff_shard_offset = int(shard_offset)

    saved = load_resume_state(state_path) if resume else None
    if saved is not None:
        kept_sec, eff_shard_offset = apply_saved_export_stats(stats, saved, eff_shard_offset)
        resume_seen = stats["seen"]
        print(
            f"[Lhotse Shar Export] Resuming from seen={resume_seen:,}, "
            f"kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h), shard_offset={eff_shard_offset}",
            flush=True,
        )

    def _save_state(next_offset: int) -> None:
        save_json_state(state_path, {
            "seen": stats["seen"], "kept_cuts": stats["kept_cuts"], "kept_sec": kept_sec,
            "next_shard_offset": next_offset, "dropped_duration": stats["dropped_duration"],
            "dropped_empty_text": stats["dropped_empty_text"], "dropped_ctc_length": stats["dropped_ctc_length"],
            "dropped_audio": stats["dropped_audio"],
        })

    batch_buf: List[Tuple[str, Dict[str, Any]]] = []
    stop_requested = False
    eff_batch = 128 if pnc_mode == "none" else max(1024, int(pnc_batch_size) * 8)
    eff_workers = max(1, int(num_workers))
    pool = ThreadPoolExecutor(max_workers=eff_workers) if eff_workers > 1 else None
    start_idx = 0
    if resume_seen > 0 and hasattr(samples, "skip_initial"):
        samples.skip_initial(resume_seen)
        start_idx = resume_seen
    sample_queue, stop_prefetch, prefetch_thread = start_prefetch_thread(samples)

    try:
        with SharWriter(
            output_dir=output_dir, fields={"recording": audio_format},
            shard_size=shard_size, shard_offset=eff_shard_offset,
        ) as writer:
            tracker = _SharUploadTracker(
                writer=writer, output_dir=output_dir, audio_format=audio_format,
                uploader=uploader, keep_cuts_local=keep_cuts_local, shard_offset=eff_shard_offset,
            )

            def _flush_batch() -> Tuple[float, bool]:
                return _write_sample_batch_to_shar(
                    lhotse=lhotse, writer=writer, batch_buf=batch_buf, stats=stats,
                    kept_sec=kept_sec, max_sec=max_sec, max_samples=max_samples,
                    min_duration_sec=min_duration_sec, max_duration_sec=max_duration_sec,
                    text_mode=text_mode, numbers_to_words=numbers_to_words,
                    pnc_restorer=pnc_restorer, pnc_mode=pnc_mode, pnc_cache=pnc_cache,
                    tokenizer=tokenizer, filter_ctc_invalid=filter_ctc_invalid,
                    frame_rate_hz=frame_rate_hz, max_ctc_length_ratio=max_ctc_length_ratio,
                    default_dataset=default_dataset, log_every=log_every, tracker=tracker, pool=pool,
                )

            prev_closed_shards = 0
            resume_log_every = max(log_every * 10, 5000) if log_every > 0 else 5000
            for idx, sample in enumerate(iter_prefetched_queue(sample_queue), start=start_idx):
                if idx < resume_seen:
                    if (idx + 1) % resume_log_every == 0 or (idx + 1) == resume_seen:
                        print(f"[Lhotse Shar Export] Resume catch-up: skipped {idx + 1:,}/{resume_seen:,} samples", flush=True)
                    continue
                if stop_requested:
                    stop_prefetch.set()
                    break
                stats["seen"] += 1
                dur = sample.get("duration")
                if dur is not None and (float(dur) < min_duration_sec or float(dur) > max_duration_sec):
                    stats["dropped_duration"] += 1
                    continue
                if not str(sample.get("text") or "").strip():
                    stats["dropped_empty_text"] += 1
                    continue
                batch_buf.append((str(sample.get("id") or f"{default_dataset}_{idx:08d}").replace("/", "_"), sample))
                if len(batch_buf) >= eff_batch:
                    kept_sec, stop_requested = _flush_batch()
                    if len(tracker.cut_names) > prev_closed_shards:
                        prev_closed_shards = len(tracker.cut_names)
                        _save_state(eff_shard_offset + prev_closed_shards)

            if not stop_requested:
                kept_sec, _ = _flush_batch()
                _save_state(eff_shard_offset + len(tracker.cut_names))

        final_info = tracker.finalize(kept_cuts=stats["kept_cuts"], kept_sec=kept_sec)
        _save_state(eff_shard_offset + len(tracker.cut_names))
    finally:
        stop_prefetch.set()
        prefetch_thread.join(timeout=5.0)
        if pool is not None:
            pool.shutdown(wait=True)
    stats["kept_hours"] = round(kept_sec / 3600.0, 4)
    stats.update(final_info)
    return stats
