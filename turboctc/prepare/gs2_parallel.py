"""Parallel sharded Hugging Face GigaSpeech 2 streaming & CPU preparation."""

import multiprocessing as mp
import queue as queue_mod
from typing import Callable, Dict, Optional, Tuple

from turboctc.prepare.hf_gs2 import (
    build_sample_from_extracted_audio,
    open_sharded_gs2_hf_stream,
    put_queue_or_stop,
    shutdown_mp_workers,
)
from turboctc.prepare.io import (
    TarAndManifestWriter,
    TsvLookup,
    configure_worker_threads,
    extract_hf_audio,
    extract_segment_id,
    peek_hf_audio_path,
    prepare_single_sample,
)
from turboctc.prepare.tsv import open_gs2_tsv_lookup
from turboctc.preprocessing.text import IndonesianBPETokenizer


def _hf_shard_worker(
    worker_id: int,
    ds_shard,
    split: str,
    tsv_map: Optional[Dict[str, str]],
    tsv_sqlite_path: Optional[str],
    tok_model_path: str,
    min_duration_sec: float,
    max_duration_sec: float,
    frame_rate_hz: float,
    write_tar_shards: bool,
    result_queue,
    stop_event,
) -> None:
    configure_worker_threads()
    tokenizer = IndonesianBPETokenizer(tok_model_path)
    tsv_lookup = (
        TsvLookup(tsv_map=tsv_map, sqlite_path=tsv_sqlite_path)
        if (tsv_map is not None or tsv_sqlite_path is not None)
        else None
    )
    drop_counts = {"dropped_duration": 0, "dropped_empty_text": 0, "dropped_ctc_length": 0}
    pending_drops = pending_unmatched = skipped_audio = matched_tsv = 0

    def _flush_drops() -> bool:
        nonlocal pending_drops, pending_unmatched
        if pending_drops <= 0 and pending_unmatched <= 0:
            return True
        snapshot, unmatched = dict(drop_counts), pending_unmatched
        for k in drop_counts:
            drop_counts[k] = 0
        pending_drops = pending_unmatched = 0
        return put_queue_or_stop(result_queue, ("drops", snapshot, unmatched), stop_event)

    try:
        for i, row in enumerate(ds_shard):
            if stop_event.is_set():
                break
            has_audio, raw_path = peek_hf_audio_path(row)
            if not has_audio:
                skipped_audio += 1
                continue
            seg_id = extract_segment_id(row, raw_path, f"{split}_w{worker_id}_{i:08d}")
            text = row.get("text") or row.get("sentence") or ""
            if not text and tsv_lookup is not None:
                text = tsv_lookup.lookup(seg_id, raw_path)
                if text:
                    matched_tsv += 1
                else:
                    pending_unmatched += 1
                    if pending_unmatched >= 256 and not _flush_drops():
                        break
                    continue

            extracted = extract_hf_audio(row)
            if extracted is None:
                skipped_audio += 1
                continue
            seg_id = extract_segment_id(row, extracted.get("path"), seg_id)
            sample = build_sample_from_extracted_audio(
                seg_id.replace("/", "_"), f"gigaspeech2_id_{split}", text, extracted
            )
            status, payload = prepare_single_sample(
                sample=sample,
                tokenizer=tokenizer,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                frame_rate_hz=frame_rate_hz,
                write_tar_shards=write_tar_shards,
                split_name=split,
                fallback_idx=i,
            )
            if status == "kept":
                if not _flush_drops() or not put_queue_or_stop(result_queue, ("kept", payload), stop_event):
                    break
            else:
                drop_counts[status] += 1
                pending_drops += 1
                if pending_drops >= 64 and not _flush_drops():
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
            result_queue.put(("done", worker_id, skipped_audio, matched_tsv), timeout=1.0)
        except Exception:
            pass


def _try_prepare_hf_parallel(
    split: str,
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    min_duration_sec: float,
    max_duration_sec: float,
    max_hours: Optional[float],
    write_tar_shards: bool,
    shard_size_mb: int,
    frame_rate_hz: float,
    log_every: int,
    num_workers: int,
    hf_slice: Optional[Tuple[int, int]] = None,
    shard_subdir: Optional[str] = None,
    manifest_name: Optional[str] = None,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Optional[Dict[str, float]]:
    if num_workers <= 1 or not getattr(tokenizer, "model_path", None):
        return None
    opened = open_sharded_gs2_hf_stream(split=split, num_workers=num_workers, hf_slice=hf_slice)
    if opened is None:
        return None
    sharded_datasets, tsv_filename, n_shards = opened
    effective_workers = len(sharded_datasets)

    with open_gs2_tsv_lookup(
        tsv_filename, temp_parent_dir=output_dir, num_workers=effective_workers, log_prefix="[Gate 1]"
    ) as (tsv_map, tsv_sqlite_path):
        print(
            f"[Gate 1] Parallel HF streaming & preparing `{split}` across {effective_workers} CPU workers "
            f"({n_shards} dataset shards, write_tar_shards={write_tar_shards}, max_hours={max_hours})...",
            flush=True,
        )
        mp_ctx = mp.get_context("spawn")
        result_queue = mp_ctx.Queue(maxsize=effective_workers * 8)
        stop_event = mp_ctx.Event()
        procs = [
            mp_ctx.Process(
                target=_hf_shard_worker,
                args=(
                    wid, ds_shard, split, tsv_map, tsv_sqlite_path, tokenizer.model_path,
                    min_duration_sec, max_duration_sec, frame_rate_hz, write_tar_shards,
                    result_queue, stop_event,
                ),
            )
            for wid, ds_shard in enumerate(sharded_datasets)
        ]
        for p in procs:
            p.start()

        total_skipped_audio = total_matched_tsv = done_workers = 0
        try:
            with TarAndManifestWriter(
                output_dir=output_dir,
                split_name=split,
                write_tar_shards=write_tar_shards,
                shard_size_mb=shard_size_mb,
                max_hours=max_hours,
                log_every=log_every,
                shard_subdir=shard_subdir,
                manifest_name=manifest_name,
                on_shard_closed=on_shard_closed,
            ) as writer:
                while done_workers < effective_workers:
                    try:
                        msg = result_queue.get(timeout=1.0)
                    except queue_mod.Empty:
                        if not any(p.is_alive() for p in procs):
                            break
                        continue
                    kind = msg[0]
                    if kind == "kept":
                        if not writer.try_add_kept(msg[1]):
                            stop_event.set()
                            break
                    elif kind == "drops":
                        for drop_key, cnt in msg[1].items():
                            if cnt > 0:
                                writer.add_drop(drop_key, count=cnt)
                        unmatched_cnt = msg[2] if len(msg) > 2 else 0
                        if unmatched_cnt > 0:
                            writer.add_scanned(unmatched_cnt)
                    elif kind == "done":
                        _, _wid, sk, mt = msg
                        done_workers += 1
                        total_skipped_audio += sk
                        total_matched_tsv += mt
                    elif kind == "error":
                        stop_event.set()
                        raise RuntimeError(msg[1])
                writer.maybe_log_progress(force=True)
                stats = writer.stats
        finally:
            shutdown_mp_workers(procs, result_queue, stop_event)

        if total_skipped_audio > 0:
            print(f"[Gate 1] Skipped {total_skipped_audio} HuggingFace rows with missing/corrupt audio.", flush=True)
        if tsv_filename is not None and total_matched_tsv == 0 and stats["kept"] == 0:
            print(f"[Gate 1] Warning: 0 rows matched `{tsv_filename}` across {effective_workers} workers.", flush=True)
        return stats
