"""Shared Hugging Face GigaSpeech 2 streaming, slicing, sharding, and worker helpers."""

import pickle
import queue as queue_mod
import time
from typing import Any, Dict, List, Optional, Tuple

from turboctc.prepare.io import cast_hf_audio_column

GS2_HF_SPLIT_TO_TSV: Dict[str, Tuple[str, str]] = {
    "train": ("train", "data/id/train_refined.tsv"),
    "train_refined": ("train", "data/id/train_refined.tsv"),
    "train_raw": ("train", "data/id/train_raw.tsv"),
    "dev": ("dev", "data/id/dev.tsv"),
    "test": ("test", "data/id/test.tsv"),
}


def resolve_gs2_hf_split_and_tsv(split: str) -> Tuple[str, Optional[str]]:
    """Map a logical GS2 split name to `(hf_split, tsv_filename)`."""
    if split in GS2_HF_SPLIT_TO_TSV:
        return GS2_HF_SPLIT_TO_TSV[split]
    return split, None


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


def slice_hf_dataset(ds: Any, hf_slice: Optional[Tuple[int, int]]) -> Tuple[Any, int, int]:
    """Slice an HF streaming dataset using shard-level sharding when available, else row modulo."""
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


def shard_dataset_for_workers(ds: Any, num_workers: int) -> Optional[List[Any]]:
    """Split an HF dataset into `min(num_workers, n_shards)` picklable worker shards."""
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
    return sharded_datasets


def open_sharded_gs2_hf_stream(
    split: str,
    num_workers: int,
    hf_slice: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[List[Any], Optional[str], int]]:
    """Load GS2 HF stream, apply `--hf_slice`, and split into picklable worker shards."""
    if num_workers <= 1:
        return None

    from datasets import load_dataset

    hf_split, tsv_filename = resolve_gs2_hf_split_and_tsv(split)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = cast_hf_audio_column(ds, decode=False)
    ds, row_mod, _ = slice_hf_dataset(ds, hf_slice)
    if row_mod > 1:
        return None

    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    sharded = shard_dataset_for_workers(ds, num_workers)
    if sharded is None:
        return None
    return sharded, tsv_filename, n_shards


def build_sample_from_extracted_audio(
    sample_id: str,
    dataset_name: str,
    text: str,
    audio_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a canonical sample dict from `extract_hf_audio()` output."""
    sample: Dict[str, Any] = {
        "id": sample_id,
        "dataset": dataset_name,
        "text": text,
        "duration": float(audio_info["duration"]),
        "sample_rate": int(audio_info["sample_rate"]),
    }
    if "audio_array" in audio_info:
        sample["audio_array"] = audio_info["audio_array"]
    else:
        sample["audio_bytes"] = audio_info["audio_bytes"]
        sample["audio_ext"] = audio_info["audio_ext"]
        sample["channels"] = int(audio_info.get("channels", 1))
    return sample


def put_queue_or_stop(result_queue: Any, item: Any, stop_event: Any) -> bool:
    """Put `item` on `result_queue` unless `stop_event` is set."""
    while not stop_event.is_set():
        try:
            result_queue.put(item, timeout=0.5)
            return True
        except queue_mod.Full:
            continue
    return False


def shutdown_mp_workers(procs: List[Any], result_queue: Any, stop_event: Any) -> None:
    """Gracefully stop, drain, join, and terminate multiprocessing workers."""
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
