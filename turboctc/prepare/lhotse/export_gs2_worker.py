"""Worker process for parallel sharded GigaSpeech 2 Hugging Face -> Lhotse Shar export."""

import time
from typing import Any, Dict, FrozenSet, List, Optional

from turboctc.prepare.hf_gs2 import build_sample_from_extracted_audio, put_queue_or_stop
from turboctc.prepare.io import (
    TsvLookup,
    configure_worker_threads,
    encode_sample_audio_to_bytes,
    extract_hf_audio,
    extract_segment_id,
    peek_hf_audio_path,
)
from turboctc.prepare.lhotse.export_common import _is_recoverable_stream_error, passes_ctc_filter
from turboctc.prepare.pnc import has_pnc_formatting
from turboctc.preprocessing.text import IndonesianBPETokenizer, normalize_text_for_mode


def _split_sub_shards(ds_shard: Any) -> List[Any]:
    """Split a sharded HF IterableDataset into single-shard iterables for isolated retries."""
    n_shards = int(getattr(ds_shard, "n_shards", 1) or 1)
    if n_shards <= 1 or not hasattr(ds_shard, "shard"):
        return [ds_shard]
    sub_shards: List[Any] = []
    for s_idx in range(n_shards):
        try:
            sub_shards.append(ds_shard.shard(num_shards=n_shards, index=s_idx, contiguous=False))
        except TypeError:
            sub_shards.append(ds_shard.shard(num_shards=n_shards, index=s_idx))
    return sub_shards


def _sleep_with_stop(backoff: float, stop_event: Any) -> None:
    deadline = time.monotonic() + backoff
    while not stop_event.is_set() and time.monotonic() < deadline:
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))


def _gs2_shar_worker(
    worker_id: int,
    ds_shard: Any,
    split: str,
    tsv_map: Optional[Dict[str, str]],
    tsv_sqlite_path: Optional[str],
    tok_model_path: Optional[str],
    filter_ctc_invalid: bool,
    frame_rate_hz: float,
    max_ctc_length_ratio: float,
    min_duration_sec: float,
    max_duration_sec: float,
    text_mode: str,
    numbers_to_words: Optional[bool],
    result_queue: Any,
    stop_event: Any,
    max_stream_retries: int = 3,
    retry_backoff_base_sec: float = 2.0,
    skip_utt_ids: Optional[FrozenSet[str]] = None,
    completed_sub_shards: Optional[FrozenSet[str]] = None,
) -> None:
    """Stream one GS2 HF shard in a separate process, filter, normalize, and encode 16kHz FLAC."""
    configure_worker_threads()
    tokenizer = IndonesianBPETokenizer(tok_model_path) if (filter_ctc_invalid and tok_model_path) else None
    tsv_lookup = (
        TsvLookup(tsv_map=tsv_map, sqlite_path=tsv_sqlite_path)
        if (tsv_map is not None or tsv_sqlite_path is not None)
        else None
    )
    drop_counts = {"dropped_duration": 0, "dropped_empty_text": 0, "dropped_ctc_length": 0, "dropped_audio": 0}
    pending_drops = seen_local = 0

    def _flush_drops() -> bool:
        nonlocal pending_drops, seen_local
        if pending_drops <= 0 and seen_local <= 0:
            return True
        snapshot, seen_snap = dict(drop_counts), seen_local
        for k in drop_counts:
            drop_counts[k] = 0
        pending_drops = seen_local = 0
        return put_queue_or_stop(result_queue, ("drops", snapshot, seen_snap), stop_event)

    def _record_drop(key: str) -> bool:
        nonlocal pending_drops
        drop_counts[key] += 1
        pending_drops += 1
        return True if pending_drops < 64 else _flush_drops()

    try:
        sub_shards = _split_sub_shards(ds_shard)
        dataset_name = f"gigaspeech2_id_{split}"
        for s_idx, sub_shard in enumerate(sub_shards):
            if stop_event.is_set():
                break
            shard_tag = f"{worker_id}:{s_idx}"
            if completed_sub_shards and shard_tag in completed_sub_shards:
                continue
            skip_until = 0
            shard_completed = False
            for attempt in range(max_stream_retries + 1):
                if stop_event.is_set():
                    break
                try:
                    for i, row in enumerate(sub_shard):
                        if stop_event.is_set():
                            break
                        if i < skip_until:
                            continue
                        skip_until = i + 1

                        has_audio, raw_path = peek_hf_audio_path(row)
                        if not has_audio:
                            drop_counts["dropped_audio"] += 1
                            pending_drops += 1
                            seen_local += 1
                            continue

                        fallback = f"{split}_w{worker_id}_{i:08d}" if len(sub_shards) == 1 else f"{split}_w{worker_id}_s{s_idx}_{i:08d}"
                        seg_id = extract_segment_id(row, raw_path, fallback)
                        if skip_utt_ids and seg_id.replace("/", "_") in skip_utt_ids:
                            seen_local += 1
                            if seen_local >= 256 and not _flush_drops():
                                break
                            continue

                        text = str(row.get("text") or row.get("sentence") or "")
                        if not text and tsv_lookup is not None:
                            text = tsv_lookup.lookup(seg_id, raw_path)
                            if not text:
                                seen_local += 1
                                if seen_local >= 256 and not _flush_drops():
                                    break
                                continue

                        seen_local += 1
                        norm_text = normalize_text_for_mode(text, text_mode=text_mode, numbers_to_words=numbers_to_words)
                        if not norm_text:
                            if not _record_drop("dropped_empty_text"):
                                break
                            continue
                        extracted = extract_hf_audio(row)
                        if extracted is None:
                            if not _record_drop("dropped_audio"):
                                break
                            continue
                        dur = float(extracted["duration"])
                        if dur < min_duration_sec or dur > max_duration_sec:
                            if not _record_drop("dropped_duration"):
                                break
                            continue
                        if not passes_ctc_filter(norm_text, dur, tokenizer, filter_ctc_invalid, frame_rate_hz, max_ctc_length_ratio):
                            if not _record_drop("dropped_ctc_length"):
                                break
                            continue

                        utt_id = extract_segment_id(row, extracted.get("path"), seg_id).replace("/", "_")
                        sample = build_sample_from_extracted_audio(utt_id, dataset_name, text, extracted)
                        try:
                            audio_bytes, _ = encode_sample_audio_to_bytes(sample, target_sr=16000)
                        except Exception:
                            if not _record_drop("dropped_audio"):
                                break
                            continue

                        if not _flush_drops():
                            break
                        payload = (utt_id, norm_text, text, (text_mode == "pnc") and has_pnc_formatting(norm_text), dur, audio_bytes, dataset_name)
                        if not put_queue_or_stop(result_queue, ("kept", payload), stop_event):
                            break
                    shard_completed = not stop_event.is_set()
                    break
                except Exception as exc:
                    if stop_event.is_set() or not _is_recoverable_stream_error(exc):
                        raise
                    if attempt < max_stream_retries:
                        backoff = min(retry_backoff_base_sec * (2.0 ** attempt), 8.0)
                        print(
                            f"[Lhotse Shar Export] Warning: worker {worker_id} shard {s_idx + 1}/{len(sub_shards)} "
                            f"stream error ({exc}); retrying ({attempt + 1}/{max_stream_retries}) in {backoff:.1f}s...",
                            flush=True,
                        )
                        _sleep_with_stop(backoff, stop_event)
                        continue
                    print(
                        f"[Lhotse Shar Export] Warning: worker {worker_id} shard {s_idx + 1}/{len(sub_shards)} "
                        f"failed after {max_stream_retries} retries ({exc}); skipping remainder of shard.",
                        flush=True,
                    )
                    break
            if shard_completed and not stop_event.is_set():
                if not put_queue_or_stop(result_queue, ("shard_done", shard_tag), stop_event):
                    break

        if not stop_event.is_set():
            _flush_drops()
    except Exception as exc:
        if not stop_event.is_set():
            put_queue_or_stop(result_queue, ("error", f"worker {worker_id}: {exc}"), stop_event)
    finally:
        if tsv_lookup is not None:
            tsv_lookup.close()
        try:
            result_queue.put(("done", worker_id), timeout=1.0)
        except Exception:
            pass
