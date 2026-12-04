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


def _detect_hf_num_slices(
    *,
    source: str,
    split: Optional[str],
    yodas_config: str,
    cv_source: str,
    cv_hf_repo: str,
    cv_hf_config: str,
    n_workers: int,
) -> int:
    """Detect HF dataset shard count so `task_queue` dispatches exact disjoint shards when possible."""
    fallback = max(n_workers * 4, n_workers)
    try:
        from datasets import load_dataset

        src = source.strip().lower()
        if src == "gs2":
            from turboctc.prepare.gigaspeech2 import _resolve_hf_split_and_tsv

            hf_split, _ = _resolve_hf_split_and_tsv(split or "train")
            ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
            n_shards = int(getattr(ds, "n_shards", 0) or 0)
            return n_shards if n_shards >= n_workers else fallback
        if src == "cv" and cv_source == "hf":
            ds = load_dataset(cv_hf_repo, cv_hf_config, split=(split or "validated"), streaming=True)
            n_shards = int(getattr(ds, "n_shards", 0) or 0)
            return n_shards if n_shards >= n_workers else fallback
        if src == "yodas":
            first_cfg = yodas_config.split(",")[0].strip()
            ds = load_dataset("espnet/yodas", first_cfg, split=(split or "train"), streaming=True)
            n_shards = int(getattr(ds, "n_shards", 0) or 0)
            return n_shards if n_shards >= n_workers else fallback
    except Exception:
        pass
    return fallback


def _parallel_export_worker_main(
    worker_idx: int,
    n_workers: int,
    task_queue: Any,
    result_queue: Any,
    cfg: Dict[str, Any],
) -> None:
    """Persistent GPU worker: loads PNC model once, then pulls `(slice_idx, num_slices)` tasks."""
    cache_store: Optional[PncCacheStore] = None
    try:
        tok = IndonesianBPETokenizer(cfg["tokenizer"]) if cfg["tokenizer"] else None
        num_to_words = not cfg["no_numbers_to_words"]
        restorer, cache_store = _build_restorer_and_cache(
            pnc_mode=cfg["pnc_mode"],
            pnc_model=cfg["pnc_model"],
            pnc_cache_db=cfg["pnc_cache_db"],
            pnc_batch_size=cfg["pnc_batch_size"],
            pnc_device=cfg["pnc_device"],
            pnc_dtype=cfg["pnc_dtype"],
            numbers_to_words=num_to_words,
        )
        per_worker_threads = max(1, int(cfg["num_workers"]) // max(1, n_workers))
        base_offset = int(cfg["shard_offset"])
        shard_stride = int(cfg["shard_stride"])

        print(f"[GPU Worker {worker_idx}/{n_workers}] Model ready, waiting for slice tasks...", flush=True)
        while True:
            task = task_queue.get()
            if task is None:
                break
            slice_idx, num_slices = task
            task_offset = base_offset + int(slice_idx) * shard_stride
            slice_out_dir = os.path.join(cfg["output_dir"], f"slice_{slice_idx:04d}")
            print(
                f"[GPU Worker {worker_idx}/{n_workers}] Starting slice {slice_idx}/{num_slices} "
                f"(shard_offset={task_offset}, threads={per_worker_threads})...",
                flush=True,
            )
            samples, default_ds = _build_hf_sample_iterator(
                source=cfg["source"],
                split=cfg["split"],
                max_samples=cfg["max_samples"],
                hf_slice_spec=f"{slice_idx}/{num_slices}",
                yodas_config=cfg["yodas_config"],
                yodas_require_pnc=cfg["yodas_require_pnc"],
                cv_source=cfg["cv_source"],
                cv_dir=cfg["cv_dir"],
                cv_tsv=cfg["cv_tsv"],
                cv_hf_repo=cfg["cv_hf_repo"],
                cv_hf_config=cfg["cv_hf_config"],
                cv_min_up_votes=cfg["cv_min_up_votes"],
                cv_max_down_votes=cfg["cv_max_down_votes"],
            )
            uploader = _maybe_create_uploader(
                hf_repo=cfg["hf_repo"],
                output_dir=slice_out_dir,
                hf_path_prefix=cfg["hf_path_prefix"],
                delete_after_upload=(not cfg["no_delete_after_upload"]),
                max_pending_uploads=cfg["max_pending_uploads"],
            )
            slice_stats = export_samples_to_lhotse_shar(
                samples=samples,
                output_dir=slice_out_dir,
                audio_format=cfg["audio_format"],
                shard_size=cfg["shard_size"],
                max_hours=cfg["max_hours"],
                max_samples=cfg["max_samples"],
                min_duration_sec=cfg["min_duration"],
                max_duration_sec=cfg["max_duration"],
                text_mode=cfg["text_mode"],
                numbers_to_words=num_to_words,
                pnc_restorer=restorer,
                pnc_mode=cfg["pnc_mode"],
                pnc_cache=cache_store,
                pnc_batch_size=cfg["pnc_batch_size"],
                tokenizer=tok,
                filter_ctc_invalid=cfg["filter_ctc_invalid"],
                default_dataset=default_ds,
                log_every=500,
                uploader=uploader,
                keep_cuts_local=cfg["keep_cuts_local"],
                shard_offset=task_offset,
                num_workers=per_worker_threads,
                resume=cfg["resume"],
            )
            print(
                f"[GPU Worker {worker_idx}/{n_workers}] Finished slice {slice_idx}/{num_slices}: "
                f"kept={slice_stats.get('kept_cuts', 0):,} ({slice_stats.get('kept_hours', 0.0):.2f}h)",
                flush=True,
            )
            result_queue.put(("ok", int(slice_idx), slice_stats))
    except BaseException:
        result_queue.put(("error", worker_idx, traceback.format_exc()))
    finally:
        if cache_store is not None:
            cache_store.close()


def _run_parallel_export_hf_shar(
    *,
    num_gpu_workers: int,
    shard_stride: int,
    hf_slice: Optional[str],
    output_dir: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run N persistent GPU worker processes pulling HF dataset slices from a shared dynamic queue."""
    n_workers = int(num_gpu_workers)
    if n_workers < 1:
        raise ValueError(f"--num_gpu_workers must be >= 1, got {num_gpu_workers}")
    if hf_slice is not None:
        raise ValueError(
            "--num_gpu_workers > 1 cannot be combined with --hf_slice; slices 0/M..M-1/M are assigned automatically."
        )
    if int(shard_stride) < 1:
        raise ValueError(f"--shard_stride must be >= 1, got {shard_stride}")

    os.makedirs(output_dir, exist_ok=True)
    base_offset = int(kwargs.get("shard_offset", 0))
    max_hours = kwargs.get("max_hours")
    max_samples = kwargs.get("max_samples")
    resume = bool(kwargs.get("resume", False))

    num_slices = _detect_hf_num_slices(
        source=kwargs["source"],
        split=kwargs.get("split"),
        yodas_config=kwargs.get("yodas_config", "id000"),
        cv_source=kwargs.get("cv_source", "hf"),
        cv_hf_repo=kwargs.get("cv_hf_repo", "fsicoli/common_voice_17_0"),
        cv_hf_config=kwargs.get("cv_hf_config", "id"),
        n_workers=n_workers,
    )

    state_path = os.path.join(output_dir, "export_state.json")
    completed_slices: Dict[str, Dict[str, Any]] = {}
    if resume and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                saved = json.load(sf)
            completed_slices = dict(saved.get("completed_slices") or {})
            print(
                f"[Lhotse Parallel Export] Resuming with {len(completed_slices)}/{num_slices} completed slice(s) from {state_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Lhotse Parallel Export] Warning: failed to load {state_path}: {exc}", flush=True)

    agg: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_gpu_workers": n_workers,
        "num_slices": num_slices,
        "seen": 0,
        "kept_cuts": 0,
        "kept_hours": 0.0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
        "uploaded_files": 0,
    }
    total_kept_hours = 0.0

    def _accumulate_slice(st: Dict[str, Any]) -> None:
        nonlocal total_kept_hours
        for key in (
            "seen",
            "kept_cuts",
            "dropped_duration",
            "dropped_empty_text",
            "dropped_ctc_length",
            "dropped_audio",
            "uploaded_files",
        ):
            agg[key] += int(st.get(key, 0) or 0)
        total_kept_hours += float(st.get("kept_hours", 0.0) or 0.0)
        agg["kept_hours"] = round(total_kept_hours, 4)

    for st in completed_slices.values():
        _accumulate_slice(st)

    def _save_parallel_state() -> None:
        tmp_path = f"{state_path}.tmp"
        payload = {
            "num_slices": num_slices,
            "completed_slices": completed_slices,
            "seen": agg["seen"],
            "kept_cuts": agg["kept_cuts"],
            "kept_hours": agg["kept_hours"],
        }
        with open(tmp_path, "w", encoding="utf-8") as sf:
            json.dump(payload, sf)
        os.replace(tmp_path, state_path)

    print(
        f"[Lhotse Parallel Export] Starting {n_workers} persistent GPU workers across {num_slices} HF slices "
        f"(shard_stride={shard_stride}, output_dir={output_dir})...",
        flush=True,
    )

    mp_ctx = mp.get_context("spawn")
    task_queue = mp_ctx.Queue()
    result_queue = mp_ctx.Queue()
    stop_event = threading.Event()
    worker_errors: List[Tuple[int, str]] = []
    state_lock = threading.Lock()

    worker_cfg: Dict[str, Any] = {
        "source": kwargs["source"],
        "split": kwargs.get("split"),
        "yodas_config": kwargs.get("yodas_config", "id000"),
        "yodas_require_pnc": bool(kwargs.get("yodas_require_pnc", False)),
        "cv_source": kwargs.get("cv_source", "hf"),
        "cv_dir": kwargs.get("cv_dir"),
        "cv_tsv": kwargs.get("cv_tsv", "validated.tsv"),
        "cv_hf_repo": kwargs.get("cv_hf_repo", "fsicoli/common_voice_17_0"),
        "cv_hf_config": kwargs.get("cv_hf_config", "id"),
        "cv_min_up_votes": int(kwargs.get("cv_min_up_votes", 1)),
        "cv_max_down_votes": int(kwargs.get("cv_max_down_votes", 0)),
        "output_dir": output_dir,
        "shard_offset": base_offset,
        "shard_stride": int(shard_stride),
        "shard_size": kwargs.get("shard_size"),
        "max_hours": (float(max_hours) / n_workers if max_hours is not None else None),
        "max_samples": (max(1, int(max_samples) // num_slices) if max_samples is not None else None),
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
        "resume": resume,
        "hf_repo": kwargs.get("hf_repo"),
        "hf_path_prefix": kwargs.get("hf_path_prefix"),
        "no_delete_after_upload": bool(kwargs.get("no_delete_after_upload", False)),
        "keep_cuts_local": bool(kwargs.get("keep_cuts_local", False)),
        "max_pending_uploads": int(kwargs.get("max_pending_uploads", 2)),
    }

    for s_idx in range(num_slices):
        if str(s_idx) not in completed_slices:
            task_queue.put((s_idx, num_slices))
    for _ in range(n_workers):
        task_queue.put(None)

    def _collect_results() -> None:
        while True:
            msg = result_queue.get()
            if msg is None:
                break
            kind = msg[0]
            if kind == "ok":
                _, s_idx, s_stats = msg
                with state_lock:
                    completed_slices[str(s_idx)] = s_stats
                    _accumulate_slice(s_stats)
                    _save_parallel_state()
                    print(
                        f"[Lhotse Parallel Export] Completed slice {s_idx}/{num_slices} | "
                        f"slices_done={len(completed_slices)}/{num_slices} | "
                        f"kept={agg['kept_cuts']:,} ({agg['kept_hours']:.2f}h) | "
                        f"seen={agg['seen']:,}",
                        flush=True,
                    )
            elif kind == "error":
                _, w_idx, tb = msg
                with state_lock:
                    worker_errors.append((w_idx, tb))
                stop_event.set()

    procs: List[Any] = []
    collector = threading.Thread(target=_collect_results, name="lhotse-parallel-collector", daemon=True)
    collector.start()

    try:
        for idx in range(n_workers):
            p = mp_ctx.Process(
                target=_parallel_export_worker_main,
                args=(idx, n_workers, task_queue, result_queue, worker_cfg),
                daemon=False,
            )
            p.start()
            procs.append(p)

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

    return agg
