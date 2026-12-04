"""Streaming Hugging Face dataset export to Lhotse Shar (single-worker and persistent GPU pool)."""

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
import queue as queue_mod
import tempfile
import threading
import traceback
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from turboctc.data.lhotse import _require_lhotse
from turboctc.prepare.io import HFShardUploader, encode_sample_audio_to_bytes
from turboctc.prepare.lhotse_pnc import _apply_pnc_to_texts, _build_restorer_and_cache
from turboctc.prepare.lhotse_shar import (
    _SharUploadTracker,
    _maybe_create_uploader,
    _write_shar_index_file,
)
from turboctc.prepare.pnc import DEFAULT_PNC_MODEL, BatchedPunctuationTruecaser, PncCacheStore
from turboctc.preprocessing.text import IndonesianBPETokenizer, is_ctc_length_valid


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

    def _encode_one(item: Tuple[str, Dict[str, Any], str]) -> Tuple[str, Dict[str, Any], str, Optional[Any]]:
        uid, smp, n_txt = item
        try:
            audio_bytes, _ = encode_sample_audio_to_bytes(smp, target_sr=16000)
            rec = lhotse.Recording.from_bytes(audio_bytes, recording_id=uid)
            return uid, smp, n_txt, rec
        except Exception:
            return uid, smp, n_txt, None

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
    for utt_id, sample, norm_text, rec in encoded_results:
        if stop_requested:
            break
        if rec is None:
            stats["dropped_audio"] += 1
            continue

        dur = float(sample.get("duration") or rec.duration)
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
            "has_pnc": (text_mode == "pnc"),
        }
        cut = lhotse.MonoCut(
            id=utt_id,
            start=0.0,
            duration=dur,
            channel=0,
            recording=rec,
            supervisions=[sup],
            custom=custom,
        )
        writer.write(cut)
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

    eff_batch = max(4096, int(pnc_batch_size) * 8)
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
                    _save_state(effective_shard_offset + len(tracker.cut_names))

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


def _process_one_shar_batch(
    *,
    lhotse: Any,
    SharWriter: Any,
    batch_samples: List[Tuple[int, Dict[str, Any]]],
    output_dir: str,
    task_offset: int,
    shard_size: Optional[int],
    audio_format: str,
    min_duration_sec: float,
    max_duration_sec: float,
    text_mode: str,
    numbers_to_words: Optional[bool],
    pnc_restorer: Optional[BatchedPunctuationTruecaser],
    pnc_mode: str,
    pnc_cache: Optional[PncCacheStore],
    pnc_batch_size: int,
    tokenizer: Optional[IndonesianBPETokenizer],
    filter_ctc_invalid: bool,
    default_dataset: str,
    pool: Optional[ThreadPoolExecutor],
    uploader: Optional[HFShardUploader],
    keep_cuts_local: bool,
    worker_label: Optional[str] = None,
    shard_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Process one shard-sized batch of samples into Lhotse Shar files at `task_offset`."""
    stats: Dict[str, Any] = {
        "seen": 0,
        "kept_cuts": 0,
        "kept_sec": 0.0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
        "cut_names": [],
        "rec_names": [],
    }
    if not batch_samples:
        return stats

    kept_sec = 0.0
    eff_batch = max(4096, int(pnc_batch_size) * 8)
    batch_buf: List[Tuple[str, Dict[str, Any]]] = []
    cut_paths: List[str] = []
    rec_paths: List[str] = []

    with SharWriter(
        output_dir=output_dir,
        fields={"recording": audio_format},
        shard_size=shard_size,
        shard_offset=task_offset,
    ) as writer:
        for global_idx, sample in batch_samples:
            stats["seen"] += 1
            dur = sample.get("duration")
            if dur is not None and (float(dur) < min_duration_sec or float(dur) > max_duration_sec):
                stats["dropped_duration"] += 1
                continue
            raw_txt = str(sample.get("text") or "").strip()
            if not raw_txt:
                stats["dropped_empty_text"] += 1
                continue
            utt_id = str(sample.get("id") or f"{default_dataset}_{global_idx:08d}").replace("/", "_")
            batch_buf.append((utt_id, sample))
            if len(batch_buf) >= eff_batch:
                kept_sec, _ = _write_sample_batch_to_shar(
                    lhotse=lhotse,
                    writer=writer,
                    batch_buf=batch_buf,
                    stats=stats,
                    kept_sec=kept_sec,
                    max_sec=float("inf"),
                    max_samples=None,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    text_mode=text_mode,
                    numbers_to_words=numbers_to_words,
                    pnc_restorer=pnc_restorer,
                    pnc_mode=pnc_mode,
                    pnc_cache=pnc_cache,
                    tokenizer=tokenizer,
                    filter_ctc_invalid=filter_ctc_invalid,
                    frame_rate_hz=12.5,
                    max_ctc_length_ratio=0.75,
                    default_dataset=default_dataset,
                    log_every=0,
                    tracker=None,
                    pool=pool,
                )
                if worker_label is not None:
                    print(
                        f"{worker_label} Shard {shard_idx} progress: "
                        f"seen={stats['seen']:,}/{len(batch_samples):,}, "
                        f"kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h)",
                        flush=True,
                    )

        if batch_buf:
            kept_sec, _ = _write_sample_batch_to_shar(
                lhotse=lhotse,
                writer=writer,
                batch_buf=batch_buf,
                stats=stats,
                kept_sec=kept_sec,
                max_sec=float("inf"),
                max_samples=None,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                text_mode=text_mode,
                numbers_to_words=numbers_to_words,
                pnc_restorer=pnc_restorer,
                pnc_mode=pnc_mode,
                pnc_cache=pnc_cache,
                tokenizer=tokenizer,
                filter_ctc_invalid=filter_ctc_invalid,
                frame_rate_hz=12.5,
                max_ctc_length_ratio=0.75,
                default_dataset=default_dataset,
                log_every=0,
                tracker=None,
                pool=pool,
            )

        cuts_writer = writer.writers.get("cuts")
        rec_writer = writer.writers.get("recording")
        if cuts_writer is not None and rec_writer is not None:
            cut_paths = list(cuts_writer.output_paths)
            rec_paths = list(rec_writer.output_paths)

    pair_limit = min(len(cut_paths), len(rec_paths))
    for i in range(pair_limit):
        cut_p = cut_paths[i]
        rec_p = rec_paths[i]
        if os.path.exists(cut_p) and os.path.exists(rec_p):
            stats["cut_names"].append(os.path.basename(cut_p))
            stats["rec_names"].append(os.path.basename(rec_p))
            if uploader is not None:
                uploader.enqueue(rec_p, allow_delete=True)
                uploader.enqueue(cut_p, allow_delete=(not keep_cuts_local))

    stats["kept_sec"] = kept_sec
    return stats


def _parallel_export_worker_main(
    worker_idx: int,
    n_workers: int,
    task_queue: Any,
    result_queue: Any,
    cfg: Dict[str, Any],
) -> None:
    """Persistent GPU worker: loads PNC model once, then pulls shard batches from `task_queue`."""
    pool: Optional[ThreadPoolExecutor] = None
    uploader: Optional[HFShardUploader] = None
    try:
        lhotse, _ = _require_lhotse()
        from lhotse.shar import SharWriter

        tok = IndonesianBPETokenizer(cfg["tokenizer"]) if cfg["tokenizer"] else None
        restorer, cache_store = _build_restorer_and_cache(
            pnc_mode=cfg["pnc_mode"],
            pnc_model=cfg["pnc_model"],
            pnc_cache_db=cfg["pnc_cache_db"],
            pnc_batch_size=cfg["pnc_batch_size"],
            pnc_device=cfg["pnc_device"],
            pnc_dtype=cfg["pnc_dtype"],
            numbers_to_words=(not cfg["no_numbers_to_words"]),
        )
        uploader = _maybe_create_uploader(
            hf_repo=cfg["hf_repo"],
            output_dir=cfg["output_dir"],
            hf_path_prefix=cfg["hf_path_prefix"],
            delete_after_upload=(not cfg["no_delete_after_upload"]),
            max_pending_uploads=cfg["max_pending_uploads"],
        )
        per_worker_threads = max(1, int(cfg["num_workers"]) // max(1, n_workers))
        pool = ThreadPoolExecutor(max_workers=per_worker_threads) if per_worker_threads > 1 else None
        base_offset = int(cfg["shard_offset"])

        print(f"[GPU Worker {worker_idx}/{n_workers}] Model ready, waiting for shard batches...", flush=True)
        while True:
            task = task_queue.get()
            if task is None:
                break
            shard_idx, batch_samples = task
            task_offset = base_offset + int(shard_idx)
            print(
                f"[GPU Worker {worker_idx}/{n_workers}] Processing shard {shard_idx} "
                f"({len(batch_samples):,} samples, offset={task_offset})...",
                flush=True,
            )
            shard_stats = _process_one_shar_batch(
                lhotse=lhotse,
                SharWriter=SharWriter,
                batch_samples=batch_samples,
                output_dir=cfg["output_dir"],
                task_offset=task_offset,
                shard_size=cfg["shard_size"],
                audio_format=cfg["audio_format"],
                min_duration_sec=cfg["min_duration"],
                max_duration_sec=cfg["max_duration"],
                text_mode=cfg["text_mode"],
                numbers_to_words=(not cfg["no_numbers_to_words"]),
                pnc_restorer=restorer,
                pnc_mode=cfg["pnc_mode"],
                pnc_cache=cache_store,
                pnc_batch_size=cfg["pnc_batch_size"],
                tokenizer=tok,
                filter_ctc_invalid=cfg["filter_ctc_invalid"],
                default_dataset=cfg["default_dataset"],
                pool=pool,
                uploader=uploader,
                keep_cuts_local=cfg["keep_cuts_local"],
                worker_label=f"[GPU Worker {worker_idx}/{n_workers}]",
                shard_idx=int(shard_idx),
            )
            print(
                f"[GPU Worker {worker_idx}/{n_workers}] Finished shard {shard_idx}: "
                f"kept={shard_stats['kept_cuts']:,} ({shard_stats['kept_sec']/3600.0:.2f}h)",
                flush=True,
            )
            result_queue.put(("ok", int(shard_idx), shard_stats))
    except BaseException:
        result_queue.put(("error", worker_idx, traceback.format_exc()))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if uploader is not None:
            uploader.close()
            result_queue.put(("uploaded", worker_idx, len(uploader.uploaded_files)))


def _run_parallel_export_hf_shar(
    *,
    num_gpu_workers: int,
    shard_stride: int,
    hf_slice: Optional[str],
    output_dir: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run N persistent GPU worker processes pulling shard-sized batches from a shared dynamic queue."""
    del shard_stride  # Sequential per-shard offsets (shard_offset + shard_idx) avoid gaps across dynamic workers.
    n_workers = int(num_gpu_workers)
    if n_workers < 1:
        raise ValueError(f"--num_gpu_workers must be >= 1, got {num_gpu_workers}")

    os.makedirs(output_dir, exist_ok=True)
    shard_size = kwargs.get("shard_size")
    batch_chunk_size = int(shard_size) if (shard_size is not None and int(shard_size) > 0) else 1000
    base_offset = int(kwargs.get("shard_offset", 0))
    max_hours = kwargs.get("max_hours")
    max_samples = kwargs.get("max_samples")
    resume = bool(kwargs.get("resume", False))

    samples, default_ds = _build_hf_sample_iterator(
        source=kwargs["source"],
        split=kwargs.get("split"),
        max_samples=max_samples,
        hf_slice_spec=hf_slice,
        yodas_config=kwargs.get("yodas_config", "id000"),
        yodas_require_pnc=bool(kwargs.get("yodas_require_pnc", False)),
        cv_source=kwargs.get("cv_source", "hf"),
        cv_dir=kwargs.get("cv_dir"),
        cv_tsv=kwargs.get("cv_tsv", "validated.tsv"),
        cv_hf_repo=kwargs.get("cv_hf_repo", "fsicoli/common_voice_17_0"),
        cv_hf_config=kwargs.get("cv_hf_config", "id"),
        cv_min_up_votes=int(kwargs.get("cv_min_up_votes", 1)),
        cv_max_down_votes=int(kwargs.get("cv_max_down_votes", 0)),
    )

    state_path = os.path.join(output_dir, "export_state.json")
    completed_shards: Dict[str, Dict[str, Any]] = {}
    if resume and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                saved = json.load(sf)
            completed_shards = dict(saved.get("completed_shards") or {})
            print(
                f"[Lhotse Parallel Export] Resuming with {len(completed_shards)} completed shard(s) from {state_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Lhotse Parallel Export] Warning: failed to load {state_path}: {exc}", flush=True)

    agg: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_gpu_workers": n_workers,
        "seen": 0,
        "kept_cuts": 0,
        "kept_hours": 0.0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
        "uploaded_files": 0,
    }
    total_kept_sec = 0.0
    all_cut_names: List[str] = []
    all_rec_names: List[str] = []

    def _accumulate_shard(st: Dict[str, Any]) -> None:
        nonlocal total_kept_sec
        for key in ("seen", "kept_cuts", "dropped_duration", "dropped_empty_text", "dropped_ctc_length", "dropped_audio"):
            agg[key] += int(st.get(key, 0) or 0)
        total_kept_sec += float(st.get("kept_sec", 0.0) or 0.0)
        agg["kept_hours"] = round(total_kept_sec / 3600.0, 4)
        all_cut_names.extend(st.get("cut_names") or [])
        all_rec_names.extend(st.get("rec_names") or [])

    for st in completed_shards.values():
        _accumulate_shard(st)

    def _save_parallel_state() -> None:
        tmp_path = f"{state_path}.tmp"
        payload = {
            "completed_shards": completed_shards,
            "seen": agg["seen"],
            "kept_cuts": agg["kept_cuts"],
            "kept_sec": total_kept_sec,
        }
        with open(tmp_path, "w", encoding="utf-8") as sf:
            json.dump(payload, sf)
        os.replace(tmp_path, state_path)

    print(
        f"[Lhotse Parallel Export] Starting {n_workers} persistent GPU workers "
        f"(batch_chunk_size={batch_chunk_size:,}, output_dir={output_dir})...",
        flush=True,
    )

    mp_ctx = mp.get_context("spawn")
    task_queue = mp_ctx.Queue(maxsize=max(2, n_workers))
    result_queue = mp_ctx.Queue()
    stop_event = threading.Event()
    worker_errors: List[Tuple[int, str]] = []
    state_lock = threading.Lock()

    worker_cfg: Dict[str, Any] = {
        "output_dir": output_dir,
        "shard_offset": base_offset,
        "shard_size": shard_size,
        "audio_format": kwargs.get("audio_format", "flac"),
        "min_duration": float(kwargs.get("min_duration", 0.5)),
        "max_duration": float(kwargs.get("max_duration", 25.0)),
        "text_mode": kwargs.get("text_mode", "pnc"),
        "no_numbers_to_words": bool(kwargs.get("no_numbers_to_words", False)),
        "pnc_model": kwargs.get("pnc_model", DEFAULT_PNC_MODEL),
        "pnc_mode": kwargs.get("pnc_mode", "none"),
        "pnc_cache_db": kwargs.get("pnc_cache_db"),
        "pnc_batch_size": int(kwargs.get("pnc_batch_size", 128)),
        "pnc_device": kwargs.get("pnc_device"),
        "pnc_dtype": kwargs.get("pnc_dtype", "float32"),
        "tokenizer": kwargs.get("tokenizer"),
        "filter_ctc_invalid": bool(kwargs.get("filter_ctc_invalid", False)),
        "num_workers": int(kwargs.get("num_workers", 1)),
        "hf_repo": kwargs.get("hf_repo"),
        "hf_path_prefix": kwargs.get("hf_path_prefix"),
        "no_delete_after_upload": bool(kwargs.get("no_delete_after_upload", False)),
        "keep_cuts_local": bool(kwargs.get("keep_cuts_local", False)),
        "max_pending_uploads": int(kwargs.get("max_pending_uploads", 2)),
        "default_dataset": default_ds,
    }

    def _collect_results() -> None:
        while True:
            msg = result_queue.get()
            if msg is None:
                break
            kind = msg[0]
            if kind == "ok":
                _, s_idx, s_stats = msg
                with state_lock:
                    completed_shards[str(s_idx)] = s_stats
                    _accumulate_shard(s_stats)
                    _save_parallel_state()
                    print(
                        f"[Lhotse Parallel Export] Completed shard {s_idx} | "
                        f"shards_done={len(completed_shards)} | "
                        f"kept={agg['kept_cuts']:,} ({agg['kept_hours']:.2f}h) | "
                        f"seen={agg['seen']:,}",
                        flush=True,
                    )
                    if max_hours is not None and total_kept_sec >= float(max_hours) * 3600.0:
                        stop_event.set()
                    if max_samples is not None and agg["kept_cuts"] >= int(max_samples):
                        stop_event.set()
            elif kind == "uploaded":
                _, _w_idx, n_up = msg
                with state_lock:
                    agg["uploaded_files"] += int(n_up)
            elif kind == "error":
                _, w_idx, tb = msg
                with state_lock:
                    worker_errors.append((w_idx, tb))
                stop_event.set()

    procs: List[Any] = []
    collector = threading.Thread(target=_collect_results, name="lhotse-parallel-collector", daemon=True)
    collector.start()

    def _put_task(item: Any) -> bool:
        while not stop_event.is_set():
            try:
                task_queue.put(item, timeout=0.5)
                return True
            except queue_mod.Full:
                if not any(p.is_alive() for p in procs):
                    return False
                continue
        return False

    try:
        for idx in range(n_workers):
            p = mp_ctx.Process(
                target=_parallel_export_worker_main,
                args=(idx, n_workers, task_queue, result_queue, worker_cfg),
                daemon=False,
            )
            p.start()
            procs.append(p)

        shard_idx = 0
        dispatched_shards = 0
        stream_log_every = min(2000, max(250, batch_chunk_size // 10))
        current_batch: List[Tuple[int, Dict[str, Any]]] = []
        print("[Lhotse Parallel Export] Opening sample stream...", flush=True)
        for global_idx, sample in enumerate(samples):
            if stop_event.is_set():
                break
            current_batch.append((global_idx, sample))
            if len(current_batch) % stream_log_every == 0 and len(current_batch) < batch_chunk_size:
                print(
                    f"[Lhotse Parallel Export] Streaming shard {shard_idx}: "
                    f"{len(current_batch):,}/{batch_chunk_size:,} samples buffered...",
                    flush=True,
                )
            if len(current_batch) >= batch_chunk_size:
                if str(shard_idx) not in completed_shards:
                    if not _put_task((shard_idx, current_batch)):
                        current_batch = []
                        break
                    dispatched_shards += 1
                    print(
                        f"[Lhotse Parallel Export] Dispatched shard {shard_idx} "
                        f"({len(current_batch):,} samples) to worker queue",
                        flush=True,
                    )
                else:
                    print(
                        f"[Lhotse Parallel Export] Skipping already-completed shard {shard_idx}",
                        flush=True,
                    )
                shard_idx += 1
                current_batch = []

        if current_batch and not stop_event.is_set():
            if str(shard_idx) not in completed_shards:
                if _put_task((shard_idx, current_batch)):
                    dispatched_shards += 1
                    print(
                        f"[Lhotse Parallel Export] Dispatched final shard {shard_idx} "
                        f"({len(current_batch):,} samples) to worker queue",
                        flush=True,
                    )

        print(
            f"[Lhotse Parallel Export] Sample stream finished "
            f"(dispatched={dispatched_shards} shard(s)); waiting for workers to finish...",
            flush=True,
        )

        for _ in range(n_workers):
            while any(p.is_alive() for p in procs):
                try:
                    task_queue.put(None, timeout=0.5)
                    break
                except queue_mod.Full:
                    if worker_errors:
                        break
                    continue

        for p in procs:
            p.join()
    except KeyboardInterrupt:
        stop_event.set()
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join()
        raise
    finally:
        result_queue.put(None)
        collector.join(timeout=10.0)

    if worker_errors:
        w_idx, tb = worker_errors[0]
        raise RuntimeError(f"Parallel export worker {w_idx} failed:\n{tb}")

    failed_rcs = [(idx, p.exitcode) for idx, p in enumerate(procs) if p.exitcode not in (0, None)]
    if failed_rcs:
        raise RuntimeError(f"Parallel export worker(s) exited with non-zero code: {failed_rcs}")

    hf_repo = kwargs.get("hf_repo")
    if hf_repo and all_cut_names:
        uploader = _maybe_create_uploader(
            hf_repo=hf_repo,
            output_dir=output_dir,
            hf_path_prefix=kwargs.get("hf_path_prefix"),
            delete_after_upload=False,
            max_pending_uploads=1,
        )
        if uploader is not None:
            with tempfile.TemporaryDirectory() as meta_tmp:
                index_path = _write_shar_index_file(
                    output_dir=meta_tmp,
                    audio_format=kwargs.get("audio_format", "flac"),
                    kept_cuts=agg["kept_cuts"],
                    kept_sec=total_kept_sec,
                    cut_names=sorted(all_cut_names),
                    rec_names=sorted(all_rec_names),
                    shard_offset=base_offset,
                )
                uploader.close(extra_files=[index_path])
                agg["uploaded_files"] += len(uploader.uploaded_files)

    return agg
