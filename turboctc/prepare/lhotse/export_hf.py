"""Streaming Hugging Face dataset export to Lhotse Shar ."""

from concurrent.futures import ThreadPoolExecutor
import http.client
import io
import json
import multiprocessing as mp
import os
import pickle
import queue as queue_mod
import tarfile
import tempfile
import threading
import time
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple
import zlib

from turboctc.data.lhotse import _require_lhotse
from turboctc.prepare.io import (
    HFShardUploader,
    TsvLookup,
    build_sqlite_tsv_index,
    cast_hf_audio_column,
    configure_worker_threads,
    encode_sample_audio_to_bytes,
    extract_hf_audio,
    extract_segment_id,
    parse_tsv_map_file,
    peek_hf_audio_path,
    resolve_num_workers,
)
from turboctc.prepare.lhotse.pnc import _apply_pnc_to_texts, _build_restorer_and_cache
from turboctc.prepare.lhotse.shar import (
    _SharUploadTracker,
    _maybe_create_uploader,
)
from turboctc.prepare.pnc import BatchedPunctuationTruecaser, PncCacheStore, has_pnc_formatting
from turboctc.preprocessing.text import (
    IndonesianBPETokenizer,
    is_ctc_length_valid,
    normalize_text_for_mode,
)


def _write_cut_bytes_to_shar(
    lhotse: Any,
    writer: Any,
    *,
    utt_id: str,
    dur: float,
    sup: Optional[Any] = None,
    supervisions: Optional[List[Any]] = None,
    custom: Dict[str, Any],
    audio_bytes: bytes,
    audio_format: str,
    sample_rate: int = 16000,
) -> None:
    """Write pre-encoded audio bytes directly to Shar tar+cuts without decode/re-encode."""
    sups = list(supervisions) if supervisions is not None else ([sup] if sup is not None else [])
    fmt = audio_format.strip().lower()
    if fmt == "flac" and "recording" in getattr(writer, "writers", {}):
        from lhotse.shar.utils import to_shar_placeholder
        from lhotse.utils import fastcopy

        rec_stub = lhotse.Recording(
            id=utt_id,
            sampling_rate=sample_rate,
            num_samples=max(1, int(round(dur * sample_rate))),
            duration=dur,
            sources=[lhotse.AudioSource(type="memory", channels=[0], source=b"")],
        )
        cut = lhotse.MonoCut(
            id=utt_id,
            start=0.0,
            duration=dur,
            channel=0,
            recording=rec_stub,
            supervisions=sups,
            custom=custom,
        )
        shar_rec = to_shar_placeholder(rec_stub, cut)
        cut = fastcopy(cut, start=0, recording=shar_rec)
        rec_meta_bytes = json.dumps(shar_rec.to_dict()).encode("utf-8")
        tar_w = writer.writers["recording"].tar_writer
        tar_w.write(f"{utt_id}.{fmt}", io.BytesIO(audio_bytes))
        tar_w.write(f"{utt_id}.json", io.BytesIO(rec_meta_bytes), count=False)
        writer.writers["cuts"].write(cut)
        return

    rec = lhotse.Recording.from_bytes(audio_bytes, recording_id=utt_id)
    cut = lhotse.MonoCut(
        id=utt_id,
        start=0.0,
        duration=dur,
        channel=0,
        recording=rec,
        supervisions=sups,
        custom=custom,
    )
    writer.write(cut)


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

    def _encode_one(item: Tuple[str, Dict[str, Any], str]) -> Tuple[str, Dict[str, Any], str, Optional[bytes], Optional[float]]:
        uid, smp, n_txt = item
        try:
            audio_bytes, _ = encode_sample_audio_to_bytes(smp, target_sr=16000)
            dur_val = smp.get("duration")
            if dur_val is None:
                dur_val = lhotse.Recording.from_bytes(audio_bytes, recording_id=uid).duration
            return uid, smp, n_txt, audio_bytes, float(dur_val)
        except Exception:
            return uid, smp, n_txt, None, None

    text_items = [(uid, str(s.get("text") or "")) for uid, s in batch_buf]
    norm_texts = _apply_pnc_to_texts(
        items=text_items,
        restorer=pnc_restorer,
        pnc_mode=pnc_mode,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
        cache_store=pnc_cache,
    )
    valid_items: List[Tuple[str, Dict[str, Any], str]] = []
    for (utt_id, sample), norm_text in zip(batch_buf, norm_texts):
        if not norm_text:
            stats["dropped_empty_text"] += 1
            continue
        valid_items.append((utt_id, sample, norm_text))

    encoded_results = (
        list(pool.map(_encode_one, valid_items))
        if pool is not None and len(valid_items) > 1
        else [_encode_one(it) for it in valid_items]
    )

    stop_requested = False
    audio_fmt = next(iter(getattr(writer, "fields", {}).values()), "flac")
    for utt_id, sample, norm_text, audio_bytes, dur in encoded_results:
        if stop_requested:
            break
        if audio_bytes is None or dur is None:
            stats["dropped_audio"] += 1
            continue

        if dur < min_duration_sec or dur > max_duration_sec:
            stats["dropped_duration"] += 1
            continue

        if filter_ctc_invalid and tokenizer is not None:
            tok_ids = tokenizer.encode(norm_text)
            if not is_ctc_length_valid(
                dur, tok_ids, frame_rate_hz=frame_rate_hz, max_length_ratio=max_ctc_length_ratio
            ):
                stats["dropped_ctc_length"] += 1
                continue

        if stats["kept_cuts"] > 0 and kept_sec + dur > max_sec:
            stop_requested = True
            break
        if stats["kept_cuts"] == 0 and dur > max_sec:
            stats["dropped_duration"] += 1
            continue

        sup = lhotse.SupervisionSegment(
            id=utt_id,
            recording_id=utt_id,
            start=0.0,
            duration=dur,
            channel=0,
            language="id",
            text=norm_text,
        )
        custom: Dict[str, Any] = {
            "dataset": str(sample.get("dataset") or default_dataset),
            "raw_text": str(sample.get("text") or ""),
            "has_pnc": (text_mode == "pnc") and (pnc_mode != "none" or has_pnc_formatting(norm_text)),
        }
        _write_cut_bytes_to_shar(
            lhotse,
            writer,
            utt_id=utt_id,
            dur=dur,
            sup=sup,
            custom=custom,
            audio_bytes=audio_bytes,
            audio_format=audio_fmt,
        )
        stats["kept_cuts"] += 1
        kept_sec += dur
        if tracker is not None:
            tracker.enqueue_closed()
        if log_every > 0 and stats["kept_cuts"] % log_every == 0:
            print(
                f"[Lhotse Shar Export] kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h) "
                f"seen={stats['seen']:,}",
                flush=True,
            )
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
    state_path = os.path.join(output_dir, "export_state.json")
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    stats: Dict[str, Any] = {
        "output_dir": output_dir,
        "seen": 0,
        "kept_cuts": 0,
        "kept_hours": 0.0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
    }
    kept_sec = 0.0
    resume_seen = 0
    effective_shard_offset = int(shard_offset)

    if resume and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                saved = json.load(sf)
            resume_seen = int(saved.get("seen", 0))
            stats["seen"] = resume_seen
            stats["kept_cuts"] = int(saved.get("kept_cuts", 0))
            kept_sec = float(saved.get("kept_sec", 0.0))
            stats["dropped_duration"] = int(saved.get("dropped_duration", 0))
            stats["dropped_empty_text"] = int(saved.get("dropped_empty_text", 0))
            stats["dropped_ctc_length"] = int(saved.get("dropped_ctc_length", 0))
            stats["dropped_audio"] = int(saved.get("dropped_audio", 0))
            effective_shard_offset = max(effective_shard_offset, int(saved.get("next_shard_offset", 0)))
            print(
                f"[Lhotse Shar Export] Resuming from seen={resume_seen:,}, "
                f"kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h), "
                f"shard_offset={effective_shard_offset}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Lhotse Shar Export] Warning: failed to load {state_path}: {exc}", flush=True)

    def _save_state(next_offset: int) -> None:
        tmp_path = f"{state_path}.tmp"
        payload = {
            "seen": stats["seen"],
            "kept_cuts": stats["kept_cuts"],
            "kept_sec": kept_sec,
            "next_shard_offset": next_offset,
            "dropped_duration": stats["dropped_duration"],
            "dropped_empty_text": stats["dropped_empty_text"],
            "dropped_ctc_length": stats["dropped_ctc_length"],
            "dropped_audio": stats["dropped_audio"],
        }
        with open(tmp_path, "w", encoding="utf-8") as sf:
            json.dump(payload, sf)
        os.replace(tmp_path, state_path)

    batch_buf: List[Tuple[str, Dict[str, Any]]] = []
    stop_requested = False

    def _flush_buffer(
        writer: SharWriter,
        tracker: Optional[_SharUploadTracker] = None,
        pool: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        nonlocal kept_sec, stop_requested
        kept_sec, stop_requested = _write_sample_batch_to_shar(
            lhotse=lhotse,
            writer=writer,
            batch_buf=batch_buf,
            stats=stats,
            kept_sec=kept_sec,
            max_sec=max_sec,
            max_samples=max_samples,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
            pnc_restorer=pnc_restorer,
            pnc_mode=pnc_mode,
            pnc_cache=pnc_cache,
            tokenizer=tokenizer,
            filter_ctc_invalid=filter_ctc_invalid,
            frame_rate_hz=frame_rate_hz,
            max_ctc_length_ratio=max_ctc_length_ratio,
            default_dataset=default_dataset,
            log_every=log_every,
            tracker=tracker,
            pool=pool,
        )

    eff_batch = 128 if pnc_mode == "none" else max(1024, int(pnc_batch_size) * 8)
    eff_workers = max(1, int(num_workers))
    pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=eff_workers) if eff_workers > 1 else None
    stop_prefetch = threading.Event()
    sample_queue: queue_mod.Queue = queue_mod.Queue(maxsize=2048)

    def _prefetch_samples() -> None:
        try:
            for item in samples:
                while not stop_prefetch.is_set():
                    try:
                        sample_queue.put((True, item), timeout=0.5)
                        break
                    except queue_mod.Full:
                        continue
                if stop_prefetch.is_set():
                    break
            if not stop_prefetch.is_set():
                sample_queue.put((False, None))
        except BaseException as exc:
            while not stop_prefetch.is_set():
                try:
                    sample_queue.put((False, exc), timeout=0.5)
                    break
                except queue_mod.Full:
                    continue

    def _iter_prefetched() -> Iterator[Dict[str, Any]]:
        while True:
            ok, payload = sample_queue.get()
            if not ok:
                if payload is not None:
                    raise payload
                break
            yield payload

    prefetch_thread = threading.Thread(target=_prefetch_samples, name="lhotse-sample-prefetch", daemon=True)
    prefetch_thread.start()
    try:
        with SharWriter(
            output_dir=output_dir,
            fields={"recording": audio_format},
            shard_size=shard_size,
            shard_offset=effective_shard_offset,
        ) as writer:
            tracker = _SharUploadTracker(
                writer=writer,
                output_dir=output_dir,
                audio_format=audio_format,
                uploader=uploader,
                keep_cuts_local=keep_cuts_local,
                shard_offset=effective_shard_offset,
            )
            prev_closed_shards = 0
            for idx, sample in enumerate(_iter_prefetched()):
                if idx < resume_seen:
                    continue
                if stop_requested:
                    stop_prefetch.set()
                    break
                stats["seen"] += 1
                dur = sample.get("duration")
                if dur is not None and (float(dur) < min_duration_sec or float(dur) > max_duration_sec):
                    stats["dropped_duration"] += 1
                    continue
                raw_txt = str(sample.get("text") or "").strip()
                if not raw_txt:
                    stats["dropped_empty_text"] += 1
                    continue

                utt_id = str(sample.get("id") or f"{default_dataset}_{idx:08d}").replace("/", "_")
                batch_buf.append((utt_id, sample))
                if len(batch_buf) >= eff_batch:
                    _flush_buffer(writer, tracker, pool)
                    if len(tracker.cut_names) > prev_closed_shards:
                        prev_closed_shards = len(tracker.cut_names)
                        _save_state(effective_shard_offset + prev_closed_shards)

            if not stop_requested:
                _flush_buffer(writer, tracker, pool)
                _save_state(effective_shard_offset + len(tracker.cut_names))

        final_info = tracker.finalize(kept_cuts=stats["kept_cuts"], kept_sec=kept_sec)
        _save_state(effective_shard_offset + len(tracker.cut_names))
    finally:
        stop_prefetch.set()
        prefetch_thread.join(timeout=5.0)
        if pool is not None:
            pool.shutdown(wait=True)
    stats["kept_hours"] = round(kept_sec / 3600.0, 4)
    stats.update(final_info)
    return stats


def _build_hf_sample_iterator(
    source: str,
    split: Optional[str] = None,
    max_samples: Optional[int] = None,
    hf_slice_spec: Optional[str] = None,
    yodas_config: str = "id000",
    yodas_require_pnc: bool = False,
    cv_source: str = "hf",
    cv_dir: Optional[str] = None,
    cv_tsv: str = "validated.tsv",
    cv_hf_repo: str = "fsicoli/common_voice_17_0",
    cv_hf_config: str = "id",
    cv_min_up_votes: int = 1,
    cv_max_down_votes: int = 0,
) -> Tuple[Iterable[Dict[str, Any]], str]:
    from turboctc.prepare.gigaspeech2 import _iter_hf_gigaspeech2_id, parse_hf_slice
    from turboctc.prepare.sources import iter_common_voice_hf, iter_common_voice_tsv, iter_yodas_hf

    hf_slice = parse_hf_slice(hf_slice_spec)
    src = source.strip().lower()
    if src == "gs2":
        resolved_split = split or "train"
        return (
            _iter_hf_gigaspeech2_id(split=resolved_split, max_samples=max_samples, hf_slice=hf_slice),
            f"gigaspeech2_id_{resolved_split}",
        )
    if src == "cv":
        resolved_split = split or "validated"
        if cv_source == "tsv":
            if not cv_dir:
                raise ValueError("--cv_dir is required when --cv_source tsv")
            return (
                iter_common_voice_tsv(
                    cv_dir=cv_dir,
                    tsv_name=cv_tsv,
                    min_up_votes=cv_min_up_votes,
                    max_down_votes=cv_max_down_votes,
                    max_samples=max_samples,
                ),
                "common_voice_id",
            )
        return (
            iter_common_voice_hf(
                repo_id=cv_hf_repo,
                config_name=cv_hf_config,
                split=resolved_split,
                min_up_votes=cv_min_up_votes,
                max_down_votes=cv_max_down_votes,
                max_samples=max_samples,
                hf_slice=hf_slice,
            ),
            "common_voice_id",
        )
    if src == "yodas":
        resolved_split = split or "train"
        return (
            iter_yodas_hf(
                config_names=yodas_config,
                split=resolved_split,
                require_pnc=yodas_require_pnc,
                max_samples=max_samples,
                hf_slice=hf_slice,
            ),
            f"yodas_{yodas_config.split(',')[0].strip()}",
        )
    raise ValueError(f"Unsupported source {source!r}; expected 'gs2', 'cv', or 'yodas'.")


def _put_queue_or_stop(result_queue: Any, item: Any, stop_event: Any) -> bool:
    while not stop_event.is_set():
        try:
            result_queue.put(item, timeout=0.5)
            return True
        except queue_mod.Full:
            continue
    return False


_RECOVERABLE_STREAM_MSG_SUBSTRINGS = (
    "unexpected end of data",
    "incomplete read",
    "incompleteread",
    "timed out",
    "timeout",
    "connection",
    "chunkedencoding",
    "bad gzip",
    "truncated",
    "eof",
)


def _is_recoverable_stream_error(exc: Exception) -> bool:
    """Return True for transient network or archive stream truncation errors."""
    cur: Optional[BaseException] = exc
    for _ in range(5):
        if cur is None:
            break
        if isinstance(cur, (tarfile.TarError, EOFError, http.client.HTTPException, zlib.error)):
            return True
        if isinstance(cur, OSError) and not isinstance(cur, (FileNotFoundError, PermissionError)):
            return True
        msg = str(cur).lower()
        if any(tok in msg for tok in _RECOVERABLE_STREAM_MSG_SUBSTRINGS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _split_sub_shards(ds_shard: Any) -> List[Any]:
    """Split a sharded HF IterableDataset into single-shard iterables for isolated retries."""
    n_shards = int(getattr(ds_shard, "n_shards", 1) or 1)
    if n_shards > 1 and hasattr(ds_shard, "shard"):
        sub_shards: List[Any] = []
        for s_idx in range(n_shards):
            try:
                sub_shards.append(ds_shard.shard(num_shards=n_shards, index=s_idx, contiguous=False))
            except TypeError:
                sub_shards.append(ds_shard.shard(num_shards=n_shards, index=s_idx))
        return sub_shards
    return [ds_shard]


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
    tsv_lookup: Optional[TsvLookup] = (
        TsvLookup(tsv_map=tsv_map, sqlite_path=tsv_sqlite_path)
        if (tsv_map is not None or tsv_sqlite_path is not None)
        else None
    )

    drop_counts = {
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
    }
    pending_drops = 0
    seen_local = 0

    def _flush_drops() -> bool:
        nonlocal pending_drops, seen_local
        if pending_drops <= 0 and seen_local <= 0:
            return True
        snapshot = dict(drop_counts)
        seen_snap = seen_local
        for k in drop_counts:
            drop_counts[k] = 0
        pending_drops = 0
        seen_local = 0
        return _put_queue_or_stop(result_queue, ("drops", snapshot, seen_snap), stop_event)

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

                        fallback_seg_id = (
                            f"{split}_w{worker_id}_{i:08d}"
                            if len(sub_shards) == 1
                            else f"{split}_w{worker_id}_s{s_idx}_{i:08d}"
                        )
                        seg_id = extract_segment_id(row, raw_path, fallback_seg_id)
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
                        norm_text = normalize_text_for_mode(
                            text, text_mode=text_mode, numbers_to_words=numbers_to_words
                        )
                        if not norm_text:
                            drop_counts["dropped_empty_text"] += 1
                            pending_drops += 1
                            if pending_drops >= 64 and not _flush_drops():
                                break
                            continue

                        extracted = extract_hf_audio(row)
                        if extracted is None:
                            drop_counts["dropped_audio"] += 1
                            pending_drops += 1
                            if pending_drops >= 64 and not _flush_drops():
                                break
                            continue

                        dur = float(extracted["duration"])
                        if dur < min_duration_sec or dur > max_duration_sec:
                            drop_counts["dropped_duration"] += 1
                            pending_drops += 1
                            if pending_drops >= 64 and not _flush_drops():
                                break
                            continue

                        if tokenizer is not None:
                            tok_ids = tokenizer.encode(norm_text)
                            if not is_ctc_length_valid(
                                dur, tok_ids, frame_rate_hz=frame_rate_hz, max_length_ratio=max_ctc_length_ratio
                            ):
                                drop_counts["dropped_ctc_length"] += 1
                                pending_drops += 1
                                if pending_drops >= 64 and not _flush_drops():
                                    break
                                continue

                        audio_path = extracted.get("path")
                        utt_id = extract_segment_id(row, audio_path, seg_id).replace("/", "_")
                        sample: Dict[str, Any] = {
                            "id": utt_id,
                            "sample_rate": extracted["sample_rate"],
                            "duration": dur,
                            "text": text,
                            "dataset": dataset_name,
                        }
                        if "audio_array" in extracted:
                            sample["audio_array"] = extracted["audio_array"]
                        else:
                            sample["audio_bytes"] = extracted["audio_bytes"]
                            sample["audio_ext"] = extracted["audio_ext"]
                            sample["channels"] = extracted.get("channels", 1)

                        try:
                            audio_bytes, _ = encode_sample_audio_to_bytes(sample, target_sr=16000)
                        except Exception:
                            drop_counts["dropped_audio"] += 1
                            pending_drops += 1
                            if pending_drops >= 64 and not _flush_drops():
                                break
                            continue

                        if not _flush_drops():
                            break
                        has_pnc = (text_mode == "pnc") and has_pnc_formatting(norm_text)
                        payload = (utt_id, norm_text, text, has_pnc, dur, audio_bytes, dataset_name)
                        if not _put_queue_or_stop(result_queue, ("kept", payload), stop_event):
                            break
                    shard_completed = not stop_event.is_set()
                    break
                except Exception as exc:
                    if stop_event.is_set() or not _is_recoverable_stream_error(exc):
                        raise
                    if attempt < max_stream_retries:
                        backoff = min(retry_backoff_base_sec * (2.0 ** attempt), 8.0)
                        print(
                            f"[Lhotse Shar Export] Warning: worker {worker_id} shard "
                            f"{s_idx + 1}/{len(sub_shards)} stream error ({exc}); "
                            f"retrying ({attempt + 1}/{max_stream_retries}) in {backoff:.1f}s...",
                            flush=True,
                        )
                        deadline = time.monotonic() + backoff
                        while not stop_event.is_set() and time.monotonic() < deadline:
                            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
                        continue
                    print(
                        f"[Lhotse Shar Export] Warning: worker {worker_id} shard "
                        f"{s_idx + 1}/{len(sub_shards)} failed after {max_stream_retries} retries "
                        f"({exc}); skipping remainder of shard.",
                        flush=True,
                    )
                    break
            if shard_completed and not stop_event.is_set():
                if not _put_queue_or_stop(result_queue, ("shard_done", shard_tag), stop_event):
                    break

        if not stop_event.is_set():
            _flush_drops()
    except Exception as exc:
        if not stop_event.is_set():
            _put_queue_or_stop(result_queue, ("error", f"worker {worker_id}: {exc}"), stop_event)
    finally:
        if tsv_lookup is not None:
            tsv_lookup.close()
        try:
            result_queue.put(("done", worker_id), timeout=1.0)
        except Exception:
            pass


def export_gs2_hf_parallel_to_lhotse_shar(
    *,
    split: str = "train",
    output_dir: str,
    hf_slice_spec: Optional[str] = None,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    tokenizer_model_path: Optional[str] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    log_every: int = 500,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    num_workers: Optional[int] = None,
    resume: bool = False,
) -> Optional[Dict[str, Any]]:
    """Multi-process sharded HF streaming + FLAC encoding for GS2 (`pnc_mode='none'`).

    Returns `None` if `num_workers <= 1`, `n_shards < 2`, `resume` points to a
    non-parallel `export_state.json`, or the dataset cannot be pickled for `spawn` workers.
    """
    workers = resolve_num_workers(num_workers)
    if workers <= 1:
        return None

    state_path = os.path.join(output_dir, "export_state.json")
    kept_ids_path = os.path.join(output_dir, "export_kept_ids.txt")
    saved_state: Optional[Dict[str, Any]] = None
    if resume and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                loaded_state = json.load(sf)
            if int(loaded_state.get("seen", 0)) > 0:
                if loaded_state.get("mode") != "gs2_parallel":
                    return None
                saved_state = loaded_state
        except Exception:
            pass

    from datasets import load_dataset
    from lhotse.shar import SharWriter
    from turboctc.prepare.gigaspeech2 import (
        _SQLITE_TSV_THRESHOLD_BYTES,
        _resolve_hf_split_and_tsv,
        _slice_hf_dataset,
        parse_hf_slice,
    )

    lhotse, _ = _require_lhotse()
    hf_slice = parse_hf_slice(hf_slice_spec)
    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = cast_hf_audio_column(ds, decode=False)
    ds, row_mod, _ = _slice_hf_dataset(ds, hf_slice)
    if row_mod > 1:
        return None

    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    if n_shards < 2 or not hasattr(ds, "shard"):
        return None

    effective_workers = min(workers, n_shards)
    sharded_datasets = []
    for wid in range(effective_workers):
        try:
            sharded = ds.shard(num_shards=effective_workers, index=wid, contiguous=False)
        except TypeError:
            sharded = ds.shard(num_shards=effective_workers, index=wid)
        sharded_datasets.append(sharded)

    try:
        pickle.dumps(sharded_datasets[0])
    except Exception:
        return None

    os.makedirs(output_dir, exist_ok=True)
    tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    tsv_map: Optional[Dict[str, str]] = None
    tsv_sqlite_path: Optional[str] = None
    try:
        if tsv_filename is not None:
            try:
                from huggingface_hub import hf_hub_download

                print(f"[Lhotse Shar Export] Loading HF transcript table `{tsv_filename}`...", flush=True)
                local_tsv = hf_hub_download(
                    repo_id="speechcolab/gigaspeech2",
                    filename=tsv_filename,
                    repo_type="dataset",
                )
                tsv_size = os.path.getsize(local_tsv)
                if tsv_size >= _SQLITE_TSV_THRESHOLD_BYTES:
                    tmp_dir = tempfile.TemporaryDirectory(prefix="gs2_tsv_", dir=output_dir)
                    tsv_sqlite_path = os.path.join(tmp_dir.name, "tsv_index.sqlite")
                    n_entries = build_sqlite_tsv_index(local_tsv, tsv_sqlite_path)
                    print(
                        f"[Lhotse Shar Export] Indexed {n_entries:,} transcripts into shared SQLite cache "
                        f"for {effective_workers} workers.",
                        flush=True,
                    )
                else:
                    tsv_map = parse_tsv_map_file(local_tsv)
                    print(
                        f"[Lhotse Shar Export] Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[Lhotse Shar Export] Warning: failed to load `{tsv_filename}` ({exc}).",
                    flush=True,
                )

        print(
            f"[Lhotse Shar Export] Parallel GS2 HF streaming across {effective_workers} CPU workers "
            f"({n_shards} dataset shards, max_hours={max_hours})...",
            flush=True,
        )

        max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
        stats: Dict[str, Any] = {
            "output_dir": output_dir,
            "seen": 0,
            "kept_cuts": 0,
            "kept_hours": 0.0,
            "dropped_duration": 0,
            "dropped_empty_text": 0,
            "dropped_ctc_length": 0,
            "dropped_audio": 0,
        }
        kept_sec = 0.0
        effective_shard_offset = int(shard_offset)
        completed_shards: Set[str] = set()
        skip_utt_ids: Set[str] = set()

        if saved_state is not None:
            stats["seen"] = int(saved_state.get("seen", 0))
            stats["kept_cuts"] = int(saved_state.get("kept_cuts", 0))
            kept_sec = float(saved_state.get("kept_sec", 0.0))
            stats["dropped_duration"] = int(saved_state.get("dropped_duration", 0))
            stats["dropped_empty_text"] = int(saved_state.get("dropped_empty_text", 0))
            stats["dropped_ctc_length"] = int(saved_state.get("dropped_ctc_length", 0))
            stats["dropped_audio"] = int(saved_state.get("dropped_audio", 0))
            effective_shard_offset = max(effective_shard_offset, int(saved_state.get("next_shard_offset", 0)))
            if int(saved_state.get("effective_workers", 0)) == effective_workers:
                completed_shards = set(saved_state.get("completed_shards") or [])
            if os.path.exists(kept_ids_path):
                with open(kept_ids_path, "r", encoding="utf-8") as kf:
                    skip_utt_ids = {line.strip() for line in kf if line.strip()}
            print(
                f"[Lhotse Shar Export] Resuming parallel GS2 from seen={stats['seen']:,}, "
                f"kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h), "
                f"shard_offset={effective_shard_offset}, completed_shards={len(completed_shards)}, "
                f"skip_ids={len(skip_utt_ids):,}",
                flush=True,
            )

        closed_kept_cuts = stats["kept_cuts"]
        closed_kept_sec = kept_sec

        def _append_kept_ids(ids_to_write: List[str]) -> None:
            if not ids_to_write:
                return
            with open(kept_ids_path, "a", encoding="utf-8") as kf:
                kf.write("\n".join(ids_to_write) + "\n")
                kf.flush()

        def _save_parallel_state(next_offset: int, saved_kept_cuts: int, saved_kept_sec: float) -> None:
            tmp_path = f"{state_path}.tmp"
            payload = {
                "mode": "gs2_parallel",
                "effective_workers": effective_workers,
                "seen": stats["seen"],
                "kept_cuts": saved_kept_cuts,
                "kept_sec": saved_kept_sec,
                "next_shard_offset": next_offset,
                "dropped_duration": stats["dropped_duration"],
                "dropped_empty_text": stats["dropped_empty_text"],
                "dropped_ctc_length": stats["dropped_ctc_length"],
                "dropped_audio": stats["dropped_audio"],
                "completed_shards": sorted(completed_shards),
            }
            with open(tmp_path, "w", encoding="utf-8") as sf:
                json.dump(payload, sf)
            os.replace(tmp_path, state_path)

        frozen_skip_ids = frozenset(skip_utt_ids) if skip_utt_ids else None
        mp_ctx = mp.get_context("spawn")
        result_queue = mp_ctx.Queue(maxsize=effective_workers * 8)
        stop_event = mp_ctx.Event()
        procs: List[mp.Process] = []
        for wid, ds_shard in enumerate(sharded_datasets):
            worker_completed = (
                frozenset(s for s in completed_shards if s.startswith(f"{wid}:"))
                if completed_shards
                else None
            )
            p = mp_ctx.Process(
                target=_gs2_shar_worker,
                args=(
                    wid,
                    ds_shard,
                    split,
                    tsv_map,
                    tsv_sqlite_path,
                    tokenizer_model_path,
                    filter_ctc_invalid,
                    frame_rate_hz,
                    max_ctc_length_ratio,
                    min_duration_sec,
                    max_duration_sec,
                    text_mode,
                    numbers_to_words,
                    result_queue,
                    stop_event,
                    3,
                    2.0,
                    frozen_skip_ids,
                    worker_completed,
                ),
            )
            p.start()
            procs.append(p)

        done_workers = 0
        final_info: Dict[str, Any] = {}
        pending_shard_ids: List[str] = []
        pending_shard_durs: List[float] = []
        prev_closed_shards = 0
        try:
            with SharWriter(
                output_dir=output_dir,
                fields={"recording": audio_format},
                shard_size=shard_size,
                shard_offset=effective_shard_offset,
            ) as writer:
                tracker = _SharUploadTracker(
                    writer=writer,
                    output_dir=output_dir,
                    audio_format=audio_format,
                    uploader=uploader,
                    keep_cuts_local=keep_cuts_local,
                    shard_offset=effective_shard_offset,
                )
                while done_workers < effective_workers:
                    try:
                        msg = result_queue.get(timeout=1.0)
                    except queue_mod.Empty:
                        if not any(p.is_alive() for p in procs):
                            break
                        continue

                    kind = msg[0]
                    if kind == "kept":
                        utt_id, norm_text, raw_text, has_pnc, dur, audio_bytes, dataset_name = msg[1]
                        stats["seen"] += 1
                        if stats["kept_cuts"] > 0 and kept_sec + dur > max_sec:
                            stop_event.set()
                            break
                        if stats["kept_cuts"] == 0 and dur > max_sec:
                            stats["dropped_duration"] += 1
                            continue
                        sup = lhotse.SupervisionSegment(
                            id=utt_id,
                            recording_id=utt_id,
                            start=0.0,
                            duration=dur,
                            channel=0,
                            language="id",
                            text=norm_text,
                        )
                        custom = {
                            "dataset": dataset_name,
                            "raw_text": raw_text,
                            "has_pnc": has_pnc,
                        }
                        _write_cut_bytes_to_shar(
                            lhotse,
                            writer,
                            utt_id=utt_id,
                            dur=dur,
                            sup=sup,
                            custom=custom,
                            audio_bytes=audio_bytes,
                            audio_format=audio_format,
                        )
                        stats["kept_cuts"] += 1
                        kept_sec += dur
                        pending_shard_ids.append(utt_id)
                        pending_shard_durs.append(dur)
                        tracker.enqueue_closed()
                        if len(tracker.cut_names) > prev_closed_shards:
                            prev_closed_shards = len(tracker.cut_names)
                            flushed_ids = pending_shard_ids[:-1]
                            flushed_durs = pending_shard_durs[:-1]
                            pending_shard_ids = pending_shard_ids[-1:]
                            pending_shard_durs = pending_shard_durs[-1:]
                            _append_kept_ids(flushed_ids)
                            closed_kept_cuts += len(flushed_ids)
                            closed_kept_sec += sum(flushed_durs)
                            _save_parallel_state(
                                effective_shard_offset + prev_closed_shards,
                                closed_kept_cuts,
                                closed_kept_sec,
                            )
                        if log_every > 0 and stats["kept_cuts"] % log_every == 0:
                            print(
                                f"[Lhotse Shar Export] kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h) "
                                f"seen={stats['seen']:,}",
                                flush=True,
                            )
                    elif kind == "drops":
                        drop_dict, seen_cnt = msg[1], msg[2]
                        stats["seen"] += seen_cnt
                        for dk, cnt in drop_dict.items():
                            stats[dk] += cnt
                    elif kind == "shard_done":
                        completed_shards.add(str(msg[1]))
                    elif kind == "done":
                        done_workers += 1
                    elif kind == "error":
                        stop_event.set()
                        raise RuntimeError(msg[1])

            final_info = tracker.finalize(kept_cuts=stats["kept_cuts"], kept_sec=kept_sec)
            _append_kept_ids(pending_shard_ids)
            _save_parallel_state(
                effective_shard_offset + len(tracker.cut_names),
                stats["kept_cuts"],
                kept_sec,
            )
        finally:
            stop_event.set()
            deadline = time.monotonic() + 5.0
            while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
                while True:
                    try:
                        result_queue.get_nowait()
                    except queue_mod.Empty:
                        break
                for p in procs:
                    p.join(timeout=0.05)
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)
            result_queue.close()
            result_queue.join_thread()

        stats["kept_hours"] = round(kept_sec / 3600.0, 4)
        stats.update(final_info)
        return stats
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
