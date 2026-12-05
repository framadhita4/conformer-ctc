"""Gate 1 (CPU-only): Prepare, normalize, tokenize, and filter GigaSpeech 2 Indonesian."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
import pickle
import queue as queue_mod
import tempfile
import time
from typing import Callable, Dict, Iterable, Iterator, Optional, Tuple

from turboctc.prepare.io import (
    HFShardUploader,
    TarAndManifestWriter,
    TsvLookup,
    build_sqlite_tsv_index,
    cast_hf_audio_column,
    configure_worker_threads,
    extract_hf_audio,
    extract_segment_id,
    make_progress_bar,
    parse_tsv_map_file,
    peek_hf_audio_path,
    prepare_single_sample,
    resolve_num_workers,
)
from turboctc.preprocessing.text import IndonesianBPETokenizer, normalize_indonesian_text

_HF_SPLIT_TO_TSV: Dict[str, Tuple[str, str]] = {
    "train": ("train", "data/id/train_refined.tsv"),
    "train_refined": ("train", "data/id/train_refined.tsv"),
    "train_raw": ("train", "data/id/train_raw.tsv"),
    "dev": ("dev", "data/id/dev.tsv"),
    "test": ("test", "data/id/test.tsv"),
}

_SQLITE_TSV_THRESHOLD_BYTES = 10 * 1024 * 1024
_WORKER_TOKENIZER: Optional[IndonesianBPETokenizer] = None


def _init_cpu_worker(tokenizer_model_path: str) -> None:
    global _WORKER_TOKENIZER
    configure_worker_threads()
    _WORKER_TOKENIZER = IndonesianBPETokenizer(tokenizer_model_path)


def _resolve_hf_split_and_tsv(split: str) -> Tuple[str, Optional[str]]:
    if split in _HF_SPLIT_TO_TSV:
        return _HF_SPLIT_TO_TSV[split]
    return split, None


def _load_hf_tsv_map(tsv_filename: str) -> Dict[str, str]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id="speechcolab/gigaspeech2",
        filename=tsv_filename,
        repo_type="dataset",
    )
    return parse_tsv_map_file(local_path)


def _iter_hf_gigaspeech2_texts(split: str = "train", max_samples: Optional[int] = None) -> Iterator[str]:
    """Stream transcripts for tokenizer training without downloading/decoding audio when TSV is available."""
    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    if tsv_filename is not None:
        try:
            from huggingface_hub import hf_hub_download

            local_path = hf_hub_download(
                repo_id="speechcolab/gigaspeech2",
                filename=tsv_filename,
                repo_type="dataset",
            )
            yielded = 0
            with open(local_path, "r", encoding="utf-8") as f:
                for line in f:
                    if max_samples is not None and yielded >= max_samples:
                        break
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t", 1)
                    if len(parts) < 2:
                        continue
                    yield parts[1].strip()
                    yielded += 1
            return
        except Exception as exc:
            print(f"[Gate 1] Warning: could not read HF TSV `{tsv_filename}` ({exc}); falling back to dataset stream.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = cast_hf_audio_column(ds, decode=False)
    for i, row in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break
        yield str(row.get("text") or row.get("sentence") or "")


def parse_hf_slice(slice_spec: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse `--hf_slice K/N` (0-indexed part K of N total slices)."""
    if not slice_spec:
        return None
    parts = slice_spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --hf_slice {slice_spec!r}; expected K/N (e.g. 0/4).")
    slice_idx, num_slices = int(parts[0]), int(parts[1])
    if num_slices < 1 or slice_idx < 0 or slice_idx >= num_slices:
        raise ValueError(f"Invalid --hf_slice {slice_spec!r}: require 0 <= K < N and N >= 1.")
    return slice_idx, num_slices


def _slice_hf_dataset(ds, hf_slice: Optional[Tuple[int, int]]) -> Tuple[object, int, int]:
    if hf_slice is None or hf_slice[1] <= 1:
        return ds, 1, 0
    slice_idx, num_slices = hf_slice
    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    if n_shards >= num_slices and hasattr(ds, "shard"):
        try:
            ds = ds.shard(num_shards=num_slices, index=slice_idx, contiguous=True)
        except TypeError:
            ds = ds.shard(num_shards=num_slices, index=slice_idx)
        return ds, 1, 0
    return ds, num_slices, slice_idx


def _iter_hf_gigaspeech2_id(
    split: str = "train",
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
    tsv_lookup: Optional[TsvLookup] = None,
) -> Iterator[Dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = cast_hf_audio_column(ds, decode=False)
    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    ds, row_mod, row_rem = _slice_hf_dataset(ds, hf_slice)

    tsv_load_failed = False
    if tsv_lookup is None and tsv_filename is not None:
        try:
            print(f"[Gate 1] Loading HF transcript table `{tsv_filename}`...", flush=True)
            tsv_map = _load_hf_tsv_map(tsv_filename)
            tsv_lookup = TsvLookup(tsv_map=tsv_map)
            print(f"[Gate 1] Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.", flush=True)
        except Exception as exc:
            tsv_load_failed = True
            print(f"[Gate 1] Warning: failed to load `{tsv_filename}` from HuggingFace Hub ({exc}).", flush=True)

    yielded = 0
    skipped_audio = 0
    matched_tsv = 0
    unmatched_tsv = 0
    warned_no_tsv_match = False

    slice_info = (
        f" slice={hf_slice[0]}/{hf_slice[1]} (n_shards={n_shards}, mode={'ds.shard' if row_mod == 1 else f'row%{row_mod}=={row_rem}'})"
        if hf_slice is not None
        else ""
    )
    print(f"[Gate 1] Opening HuggingFace stream `speechcolab/gigaspeech2` (id/{hf_split}){slice_info}...", flush=True)
    for i, row in enumerate(ds):
        if row_mod > 1 and (i % row_mod) != row_rem:
            continue
        if max_samples is not None and yielded >= max_samples:
            break

        has_audio, raw_path = peek_hf_audio_path(row)
        if not has_audio:
            skipped_audio += 1
            continue

        seg_id = extract_segment_id(row, raw_path, f"{split}_{i:08d}")
        text = row.get("text") or row.get("sentence") or ""
        if not text and tsv_lookup is not None and not tsv_load_failed:
            text = tsv_lookup.lookup(seg_id, raw_path)
            if text:
                matched_tsv += 1
            else:
                unmatched_tsv += 1
                if (
                    not warned_no_tsv_match
                    and (matched_tsv + unmatched_tsv) >= 200
                    and matched_tsv == 0
                    and tsv_lookup.is_available
                ):
                    print(
                        f"[Gate 1] Warning: 0/{unmatched_tsv} rows matched `{tsv_filename}` "
                        f"(last seg_id={seg_id!r}, audio_path={raw_path!r}, "
                        f"sample_tsv_keys={tsv_lookup.sample_keys(3)!r}).",
                        flush=True,
                    )
                    warned_no_tsv_match = True
                continue

        extracted = extract_hf_audio(row)
        if extracted is None:
            skipped_audio += 1
            continue

        audio_path = extracted.get("path")
        dur = float(extracted["duration"])
        seg_id = extract_segment_id(row, audio_path, seg_id)

        sample: Dict = {
            "id": seg_id.replace("/", "_"),
            "sample_rate": extracted["sample_rate"],
            "duration": dur,
            "text": text,
            "dataset": f"gigaspeech2_id_{split}",
        }
        if "audio_array" in extracted:
            sample["audio_array"] = extracted["audio_array"]
        else:
            sample["audio_bytes"] = extracted["audio_bytes"]
            sample["audio_ext"] = extracted["audio_ext"]
            sample["channels"] = extracted.get("channels", 1)

        yield sample
        yielded += 1

    if skipped_audio > 0:
        print(f"[Gate 1] Skipped {skipped_audio} HuggingFace rows with missing/corrupt audio.", flush=True)


def _iter_tsv_samples(
    tsv_path: str,
    dataset_name: str = "gigaspeech2_id",
    defer_audio_info: bool = False,
) -> Iterator[Dict]:
    """Read tab-separated manifest: `audio_path<TAB>text[<TAB>duration_sec]`."""
    with open(tsv_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            audio_path = parts[0].strip()
            text = parts[1].strip()
            if len(parts) >= 3:
                dur: Optional[float] = float(parts[2])
            elif defer_audio_info:
                dur = None
            else:
                import soundfile as sf

                info = sf.info(audio_path)
                dur = float(info.frames / float(info.samplerate))
            yield {
                "id": f"utt_{idx:08d}",
                "audio_path": audio_path,
                "duration": dur,
                "text": text,
                "dataset": dataset_name,
            }


def _cpu_worker_task(
    task: Tuple[Dict, float, float, float, bool, str, int],
) -> Tuple[str, Optional[Tuple[str, float, str, Optional[bytes], Optional[str]]]]:
    sample, min_dur, max_dur, frame_rate_hz, write_tar_shards, split_name, fallback_idx = task
    assert _WORKER_TOKENIZER is not None
    return prepare_single_sample(
        sample=sample,
        tokenizer=_WORKER_TOKENIZER,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        frame_rate_hz=frame_rate_hz,
        write_tar_shards=write_tar_shards,
        split_name=split_name,
        fallback_idx=fallback_idx,
    )


def filter_and_prepare_records(
    samples: Iterable[Dict],
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    split_name: str = "train",
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    max_hours: Optional[float] = None,
    write_tar_shards: bool = False,
    shard_size_mb: int = 1024,
    frame_rate_hz: float = 12.5,
    log_every: int = 1000,
    num_workers: Optional[int] = None,
    shard_subdir: Optional[str] = None,
    manifest_name: Optional[str] = None,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    """Filter samples on CPU and export either JSONL manifest or WebDataset `.tar` shards."""
    workers = resolve_num_workers(num_workers)
    tok_model_path = getattr(tokenizer, "model_path", None)
    can_parallelize = (
        workers > 1
        and isinstance(tok_model_path, str)
        and os.path.exists(tok_model_path)
        and not (hasattr(samples, "__len__") and len(samples) < 32)  # type: ignore[arg-type]
    )
    active_workers = workers if can_parallelize else 1

    print(
        f"[Gate 1] Filtering & preparing `{split_name}` "
        f"(write_tar_shards={write_tar_shards}, max_hours={max_hours}, workers={active_workers})...",
        flush=True,
    )

    with TarAndManifestWriter(
        output_dir=output_dir,
        split_name=split_name,
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        max_hours=max_hours,
        log_every=log_every,
        shard_subdir=shard_subdir,
        manifest_name=manifest_name,
        on_shard_closed=on_shard_closed,
    ) as writer:
        if not can_parallelize:
            for idx, sample in enumerate(samples):
                status, payload = prepare_single_sample(
                    sample=sample,
                    tokenizer=tokenizer,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    frame_rate_hz=frame_rate_hz,
                    write_tar_shards=write_tar_shards,
                    split_name=split_name,
                    fallback_idx=idx,
                )
                if status == "kept":
                    assert payload is not None
                    if not writer.try_add_kept(payload):
                        break
                else:
                    writer.add_drop(status)
            writer.maybe_log_progress(force=True)
            return writer.stats

        assert tok_model_path is not None
        max_in_flight = active_workers * 4
        pending = deque()
        mp_ctx = mp.get_context("spawn")
        sample_iter = iter(samples)
        exhausted = False
        idx = 0

        executor = ProcessPoolExecutor(
            max_workers=active_workers,
            mp_context=mp_ctx,
            initializer=_init_cpu_worker,
            initargs=(tok_model_path,),
        )
        try:
            while not exhausted or pending:
                while not exhausted and len(pending) < max_in_flight:
                    try:
                        sample = next(sample_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    fut = executor.submit(
                        _cpu_worker_task,
                        (
                            sample,
                            min_duration_sec,
                            max_duration_sec,
                            frame_rate_hz,
                            write_tar_shards,
                            split_name,
                            idx,
                        ),
                    )
                    pending.append(fut)
                    idx += 1

                if not pending:
                    break

                fut = pending.popleft()
                status, payload = fut.result()
                if status == "kept":
                    assert payload is not None
                    if not writer.try_add_kept(payload):
                        exhausted = True
                        for rem in pending:
                            rem.cancel()
                        pending.clear()
                        break
                else:
                    writer.add_drop(status)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        writer.maybe_log_progress(force=True)
        return writer.stats


def _put_queue_or_stop(result_queue, item, stop_event) -> bool:
    while not stop_event.is_set():
        try:
            result_queue.put(item, timeout=0.5)
            return True
        except queue_mod.Full:
            continue
    return False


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
    tsv_lookup: Optional[TsvLookup] = (
        TsvLookup(tsv_map=tsv_map, sqlite_path=tsv_sqlite_path)
        if (tsv_map is not None or tsv_sqlite_path is not None)
        else None
    )

    drop_counts = {"dropped_duration": 0, "dropped_empty_text": 0, "dropped_ctc_length": 0}
    pending_drops = 0
    pending_unmatched = 0
    skipped_audio = 0
    matched_tsv = 0

    def _flush_drops() -> bool:
        nonlocal pending_drops, pending_unmatched
        if pending_drops <= 0 and pending_unmatched <= 0:
            return True
        snapshot = dict(drop_counts)
        unmatched = pending_unmatched
        drop_counts["dropped_duration"] = 0
        drop_counts["dropped_empty_text"] = 0
        drop_counts["dropped_ctc_length"] = 0
        pending_drops = 0
        pending_unmatched = 0
        return _put_queue_or_stop(result_queue, ("drops", snapshot, unmatched), stop_event)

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

            audio_path = extracted.get("path")
            seg_id = extract_segment_id(row, audio_path, seg_id)
            sample: Dict = {
                "id": seg_id.replace("/", "_"),
                "sample_rate": extracted["sample_rate"],
                "duration": float(extracted["duration"]),
                "text": text,
                "dataset": f"gigaspeech2_id_{split}",
            }
            if "audio_array" in extracted:
                sample["audio_array"] = extracted["audio_array"]
            else:
                sample["audio_bytes"] = extracted["audio_bytes"]
                sample["audio_ext"] = extracted["audio_ext"]
                sample["channels"] = extracted.get("channels", 1)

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
                if not _flush_drops():
                    break
                if not _put_queue_or_stop(result_queue, ("kept", payload), stop_event):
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
            _put_queue_or_stop(result_queue, ("error", f"worker {worker_id}: {exc}"), stop_event)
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

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    slice_info = (
        f" slice={hf_slice[0]}/{hf_slice[1]} (n_shards={n_shards}, mode={'ds.shard' if row_mod == 1 else f'row%{row_mod}=={row_rem}'})"
        if hf_slice is not None
        else ""
    )
    print(f"[Gate 1] Opening HuggingFace stream `speechcolab/gigaspeech2` (id/{hf_split}){slice_info}...", flush=True)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = cast_hf_audio_column(ds, decode=False)
    ds, row_mod, _ = _slice_hf_dataset(ds, hf_slice)
    if row_mod > 1:
        return None

    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    if n_shards < 2 or not hasattr(ds, "shard"):
        return None

    effective_workers = min(num_workers, n_shards)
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

    tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    tsv_map: Optional[Dict[str, str]] = None
    tsv_sqlite_path: Optional[str] = None
    try:
        if tsv_filename is not None:
            try:
                from huggingface_hub import hf_hub_download

                print(f"[Gate 1] Loading HF transcript table `{tsv_filename}`...", flush=True)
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
                        f"[Gate 1] Indexed {n_entries:,} transcripts into shared SQLite cache for {effective_workers} workers.",
                        flush=True,
                    )
                else:
                    tsv_map = parse_tsv_map_file(local_tsv)
                    print(f"[Gate 1] Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.", flush=True)
            except Exception as exc:
                print(f"[Gate 1] Warning: failed to load `{tsv_filename}` from HuggingFace Hub ({exc}).", flush=True)

        print(
            f"[Gate 1] Parallel HF streaming & preparing `{split}` across {effective_workers} CPU workers "
            f"({n_shards} dataset shards, write_tar_shards={write_tar_shards}, max_hours={max_hours})...",
            flush=True,
        )

        mp_ctx = mp.get_context("spawn")
        result_queue = mp_ctx.Queue(maxsize=effective_workers * 8)
        stop_event = mp_ctx.Event()
        procs = []
        for wid, ds_shard in enumerate(sharded_datasets):
            p = mp_ctx.Process(
                target=_hf_shard_worker,
                args=(
                    wid,
                    ds_shard,
                    split,
                    tsv_map,
                    tsv_sqlite_path,
                    tokenizer.model_path,
                    min_duration_sec,
                    max_duration_sec,
                    frame_rate_hz,
                    write_tar_shards,
                    result_queue,
                    stop_event,
                ),
            )
            p.start()
            procs.append(p)

        total_skipped_audio = 0
        total_matched_tsv = 0
        done_workers = 0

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
                        drop_dict = msg[1]
                        unmatched_cnt = msg[2] if len(msg) > 2 else 0
                        for drop_key, cnt in drop_dict.items():
                            if cnt > 0:
                                writer.add_drop(drop_key, count=cnt)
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

        if total_skipped_audio > 0:
            print(f"[Gate 1] Skipped {total_skipped_audio} HuggingFace rows with missing/corrupt audio.", flush=True)
        if tsv_filename is not None and total_matched_tsv == 0 and stats["kept"] == 0:
            print(
                f"[Gate 1] Warning: 0 rows matched `{tsv_filename}` across {effective_workers} workers.",
                flush=True,
            )
        return stats
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def train_tokenizer_from_texts(
    texts: Iterable[str],
    output_prefix: str,
    vocab_size: int = 2048,
    max_lines: int = 2_000_000,
    num_threads: Optional[int] = None,
) -> str:
    """Normalize transcripts to a temporary corpus file and train SentencePiece BPE."""
    out_dir = os.path.dirname(output_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    corpus_path = f"{output_prefix}.corpus.txt"
    count = 0
    seen_raw = 0
    pbar = make_progress_bar("[Gate 1] Normalizing corpus", total=max_lines, unit="lines")
    pending_pbar = 0
    try:
        with open(corpus_path, "w", encoding="utf-8") as f:
            for raw in texts:
                seen_raw += 1
                norm = normalize_indonesian_text(str(raw))
                if norm:
                    f.write(norm + "\n")
                    count += 1
                    pending_pbar += 1
                    if pbar is not None and pending_pbar >= 2000:
                        pbar.update(pending_pbar)
                        pending_pbar = 0
                    elif pbar is None and seen_raw % 250_000 == 0:
                        print(f"[Gate 1] Corpus normalization progress: {count:,}/{max_lines:,} lines...", flush=True)
                    if count >= max_lines:
                        break
        if pbar is not None and pending_pbar > 0:
            pbar.update(pending_pbar)
    finally:
        if pbar is not None:
            pbar.close()
    if count == 0:
        raise ValueError("No non-empty normalized transcripts were found to train the tokenizer.")
    return IndonesianBPETokenizer.train(
        input_txt_path=corpus_path,
        model_prefix=output_prefix,
        vocab_size=vocab_size,
        input_sentence_size=min(count, max_lines),
        num_threads=num_threads,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1: Prepare GigaSpeech 2 Indonesian (CPU-only)")
    parser.add_argument("--source", choices=["hf", "tsv"], required=True)
    parser.add_argument("--tsv_path", type=str, default=None, help="Input TSV for --source tsv")
    parser.add_argument("--split", type=str, default="train", help="Split name (e.g., train, dev, refined)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tokenizer_model", type=str, default=None, help="Existing .model path")
    parser.add_argument("--train_tokenizer", action="store_true", help="Train SentencePiece BPE first")
    parser.add_argument("--vocab_size", type=int, default=2048)
    parser.add_argument("--min_duration", type=float, default=0.5)
    parser.add_argument("--max_duration", type=float, default=25.0)
    parser.add_argument("--max_hours", type=float, default=None, help="Cap exported hours (e.g., 50 for Gate 3)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--write_tar_shards", action="store_true")
    parser.add_argument("--shard_size_mb", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--hf_repo", type=str, default=None)
    parser.add_argument("--no_delete_after_upload", action="store_true")
    parser.add_argument("--max_pending_uploads", type=int, default=2)
    parser.add_argument("--hf_slice", type=str, default=None)
    args = parser.parse_args()

    num_workers = resolve_num_workers(args.num_workers)
    hf_slice = parse_hf_slice(args.hf_slice)
    shard_subdir = (
        f"{args.split}_shards/part{hf_slice[0]}"
        if hf_slice is not None
        else f"{args.split}_shards"
    )
    manifest_name = f"{args.split}_part{hf_slice[0]}.jsonl" if hf_slice is not None else f"{args.split}.jsonl"

    def _get_iter(defer_audio_info: bool = False) -> Iterator[Dict]:
        if args.source == "hf":
            return _iter_hf_gigaspeech2_id(split=args.split, max_samples=args.max_samples, hf_slice=hf_slice)
        if not args.tsv_path:
            raise ValueError("--tsv_path is required when --source tsv")
        return _iter_tsv_samples(
            args.tsv_path,
            dataset_name=f"gigaspeech2_id_{args.split}",
            defer_audio_info=defer_audio_info,
        )

    tok_path = args.tokenizer_model
    if args.train_tokenizer or tok_path is None:
        prefix = os.path.join(args.output_dir, f"spm_id_bpe{args.vocab_size}")
        print(
            f"[Gate 1] Training Indonesian BPE tokenizer (vocab_size={args.vocab_size}, blank_id=0, threads={num_workers})..."
        )
        text_iter = (
            _iter_hf_gigaspeech2_texts(split=args.split, max_samples=args.max_samples)
            if args.source == "hf"
            else (row["text"] for row in _get_iter(defer_audio_info=True))
        )
        tok_path = train_tokenizer_from_texts(
            text_iter,
            output_prefix=prefix,
            vocab_size=args.vocab_size,
            num_threads=num_workers,
        )
        print(f"[Gate 1] Tokenizer saved to {tok_path}")

    tokenizer = IndonesianBPETokenizer(tok_path)

    uploader: Optional[HFShardUploader] = None
    if args.hf_repo:
        if not args.write_tar_shards:
            raise ValueError("--hf_repo requires --write_tar_shards.")
        uploader = HFShardUploader(
            repo_id=args.hf_repo,
            base_dir=args.output_dir,
            delete_after_upload=not args.no_delete_after_upload,
            max_pending=args.max_pending_uploads,
        )

    on_shard_closed = uploader.enqueue if uploader is not None else None
    try:
        stats: Optional[Dict[str, float]] = None
        if args.source == "hf" and num_workers > 1 and args.max_samples is None:
            os.makedirs(args.output_dir, exist_ok=True)
            stats = _try_prepare_hf_parallel(
                split=args.split,
                tokenizer=tokenizer,
                output_dir=args.output_dir,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                max_hours=args.max_hours,
                write_tar_shards=args.write_tar_shards,
                shard_size_mb=args.shard_size_mb,
                frame_rate_hz=12.5,
                log_every=1000,
                num_workers=num_workers,
                hf_slice=hf_slice,
                shard_subdir=shard_subdir,
                manifest_name=manifest_name,
                on_shard_closed=on_shard_closed,
            )

        if stats is None:
            stats = filter_and_prepare_records(
                samples=_get_iter(defer_audio_info=(args.source == "tsv" and num_workers > 1)),
                tokenizer=tokenizer,
                output_dir=args.output_dir,
                split_name=args.split,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                max_hours=args.max_hours,
                write_tar_shards=args.write_tar_shards,
                shard_size_mb=args.shard_size_mb,
                num_workers=num_workers,
                shard_subdir=shard_subdir,
                manifest_name=manifest_name,
                on_shard_closed=on_shard_closed,
            )
        if uploader is not None:
            uploader.close(extra_files=[os.path.join(args.output_dir, manifest_name), tok_path])
            uploader = None
    finally:
        if uploader is not None:
            uploader.close()

    print(f"[Gate 1] Finished `{args.split}`: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
