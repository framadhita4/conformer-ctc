"""Gate 1 (CPU-only): Prepare, normalize, tokenize, and filter GigaSpeech 2 Indonesian.

Supports:
  1. Training a SentencePiece BPE tokenizer (2,048 - 4,096 tokens, ID 0 reserved for <blank>).
  2. Strict filtering:
       - Drop audio < min_duration_sec (0.5 s) or > max_duration_sec (25.0 s).
       - Drop empty transcripts after Indonesian text normalization.
       - Drop samples where token_count + adjacent_repeats >= floor(duration_sec * 12.5).
  3. Multi-CPU parallel processing (`--num_workers`, defaulting to all available CPUs):
       - Shards HuggingFace streaming tar archives across parallel worker processes.
       - Runs audio decoding, resampling, 16 kHz mono FLAC encoding, text normalization,
         and BPE tokenization in parallel across all CPU cores.
  4. Writing filtered JSONL manifests (`train.jsonl`, `dev.jsonl`) or WebDataset `.tar` shards
     for disk-safe streaming on Kaggle.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import multiprocessing as mp
import os
import pickle
import queue as queue_mod
import sqlite3
import sys
import tarfile
import tempfile
import threading
import time
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from turboctc.text import (
    IndonesianBPETokenizer,
    is_ctc_length_valid,
    normalize_indonesian_text,
)


_HF_SPLIT_TO_TSV: Dict[str, Tuple[str, str]] = {
    "train": ("train", "data/id/train_refined.tsv"),
    "train_refined": ("train", "data/id/train_refined.tsv"),
    "train_raw": ("train", "data/id/train_raw.tsv"),
    "dev": ("dev", "data/id/dev.tsv"),
    "test": ("test", "data/id/test.tsv"),
}

_SQLITE_TSV_THRESHOLD_BYTES = 10 * 1024 * 1024  # 10 MiB

_WORKER_TOKENIZER: Optional[IndonesianBPETokenizer] = None


def _resolve_num_workers(num_workers: Optional[int]) -> int:
    if num_workers is None:
        return max(1, os.cpu_count() or 1)
    return max(1, int(num_workers))


def _configure_worker_threads() -> None:
    """Prevent BLAS/OpenMP/PyTorch thread oversubscription inside worker processes."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    import sys

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "set_num_threads"):
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass


def _init_cpu_worker(tokenizer_model_path: str) -> None:
    global _WORKER_TOKENIZER
    _configure_worker_threads()
    _WORKER_TOKENIZER = IndonesianBPETokenizer(tokenizer_model_path)


def _resolve_hf_split_and_tsv(split: str) -> Tuple[str, Optional[str]]:
    if split in _HF_SPLIT_TO_TSV:
        return _HF_SPLIT_TO_TSV[split]
    return split, None


def _parse_tsv_map_file(local_path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(local_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            seg_id = parts[0].strip()
            text = parts[1].strip()
            if seg_id:
                mapping[seg_id] = text
    return mapping


def _load_hf_tsv_map(tsv_filename: str) -> Dict[str, str]:
    """Download and parse `<segment_id>\\t<text>` TSV from `speechcolab/gigaspeech2`."""
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id="speechcolab/gigaspeech2",
        filename=tsv_filename,
        repo_type="dataset",
    )
    return _parse_tsv_map_file(local_path)


def _make_progress_bar(
    desc: str,
    total: Optional[float] = None,
    unit: str = "it",
    unit_scale: bool = False,
):
    """Create a `tqdm` progress bar when available on an interactive stream, else `None`."""
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    if not sys.stderr.isatty():
        return None
    return tqdm(
        total=total,
        desc=desc,
        unit=unit,
        unit_scale=unit_scale,
        dynamic_ncols=True,
        mininterval=0.25,
        leave=True,
    )


def _build_sqlite_tsv_index(tsv_local_path: str, db_path: str) -> int:
    """Index a large `<segment_id>\\t<text>` TSV into a compact read-only SQLite file."""
    conn = sqlite3.connect(db_path)
    count = 0
    file_size = os.path.getsize(tsv_local_path) if os.path.exists(tsv_local_path) else None
    pbar = _make_progress_bar("[Gate 1] Indexing TSV", total=file_size, unit="B", unit_scale=True)
    bytes_since_update = 0
    try:
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("CREATE TABLE tsv (id TEXT PRIMARY KEY, text TEXT)")
        batch: List[Tuple[str, str]] = []
        with open(tsv_local_path, "r", encoding="utf-8") as f:
            for line in f:
                bytes_since_update += len(line.encode("utf-8"))
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) < 2:
                    continue
                seg_id = parts[0].strip()
                text = parts[1].strip()
                if seg_id:
                    batch.append((seg_id, text))
                    count += 1
                    if len(batch) >= 50_000:
                        conn.executemany("INSERT OR REPLACE INTO tsv (id, text) VALUES (?, ?)", batch)
                        batch.clear()
                        if pbar is not None:
                            pbar.update(bytes_since_update)
                            pbar.set_postfix(rows=f"{count:,}", refresh=False)
                            bytes_since_update = 0
            if batch:
                conn.executemany("INSERT OR REPLACE INTO tsv (id, text) VALUES (?, ?)", batch)
            if pbar is not None and bytes_since_update > 0:
                pbar.update(bytes_since_update)
                pbar.set_postfix(rows=f"{count:,}", refresh=False)
        conn.commit()
    finally:
        if pbar is not None:
            pbar.close()
        conn.close()
    return count


class _TsvLookup:
    """Low-memory TSV transcript lookup supporting either an in-memory dict or shared SQLite index."""

    def __init__(
        self,
        tsv_map: Optional[Dict[str, str]] = None,
        sqlite_path: Optional[str] = None,
    ) -> None:
        self.tsv_map = tsv_map
        self.sqlite_path = sqlite_path
        self._conn: Optional[sqlite3.Connection] = None

    def _get_conn(self) -> Optional[sqlite3.Connection]:
        if self.sqlite_path is None:
            return None
        if self._conn is None:
            self._conn = sqlite3.connect(
                f"file:{self.sqlite_path}?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
        return self._conn

    @property
    def is_available(self) -> bool:
        return (self.tsv_map is not None and len(self.tsv_map) > 0) or self.sqlite_path is not None

    def lookup(self, seg_id: str, audio_path: Optional[str] = None) -> str:
        candidates: List[str] = [seg_id]
        base_seg = os.path.basename(seg_id)
        if base_seg and base_seg not in candidates:
            candidates.append(base_seg)
        if audio_path:
            inner_path = str(audio_path).split("::", 1)[0]
            alt_full = os.path.splitext(inner_path)[0]
            alt_base = os.path.splitext(os.path.basename(inner_path))[0]
            for cand in (alt_full, alt_base):
                if cand and cand not in candidates:
                    candidates.append(cand)

        if self.tsv_map is not None:
            for cand in candidates:
                text = self.tsv_map.get(cand, "")
                if text:
                    return text
            return ""

        conn = self._get_conn()
        if conn is None:
            return ""
        for cand in candidates:
            row = conn.execute("SELECT text FROM tsv WHERE id = ?", (cand,)).fetchone()
            if row is not None and row[0]:
                return row[0]
        return ""

    def sample_keys(self, limit: int = 3) -> List[str]:
        if self.tsv_map is not None:
            return list(self.tsv_map.keys())[:limit]
        conn = self._get_conn()
        if conn is None:
            return []
        return [r[0] for r in conn.execute("SELECT id FROM tsv LIMIT ?", (limit,)).fetchall()]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def _extract_hf_audio(row: Dict) -> Optional[Dict]:
    """Safely extract audio payload + metadata from an HF dataset row, or `None` if unavailable."""
    audio = row.get("audio")
    if audio is None:
        audio = row.get("wav")
    if audio is None:
        return None

    if isinstance(audio, dict):
        path = audio.get("path")
        arr = audio.get("array")
        sr = audio.get("sampling_rate")
        if arr is not None and sr is not None:
            sr_int = int(sr)
            if sr_int <= 0 or len(arr) == 0:
                return None
            return {
                "audio_array": arr,
                "sample_rate": sr_int,
                "duration": float(len(arr) / float(sr_int)),
                "path": path,
            }
        raw_bytes = audio.get("bytes")
        if raw_bytes:
            import soundfile as sf

            try:
                info = sf.info(io.BytesIO(raw_bytes))
            except Exception:
                return None
            sr_int = int(info.samplerate)
            if sr_int <= 0 or info.frames <= 0:
                return None
            ext = os.path.splitext(str(path or ""))[1].lstrip(".").lower() or "wav"
            return {
                "audio_bytes": raw_bytes,
                "audio_ext": ext,
                "sample_rate": sr_int,
                "channels": int(info.channels),
                "duration": float(info.frames / float(sr_int)),
                "path": path,
            }
        return None

    # Support datasets >= 4.0 torchcodec AudioDecoder objects
    if hasattr(audio, "get_all_samples"):
        try:
            decoded = audio.get_all_samples()
        except Exception:
            return None
        data = decoded.data
        if data.ndim > 1:
            data = data.mean(dim=0)
        arr = data.cpu().numpy()
        sr_int = int(decoded.sample_rate)
        if sr_int <= 0 or len(arr) == 0:
            return None
        return {
            "audio_array": arr,
            "sample_rate": sr_int,
            "duration": float(len(arr) / float(sr_int)),
            "path": getattr(audio, "path", None),
        }

    return None


def _peek_hf_audio_path(row: Dict) -> Tuple[bool, Optional[str]]:
    """Inspect whether `row` contains an audio field and return its path without decoding."""
    audio = row.get("audio")
    if audio is None:
        audio = row.get("wav")
    if audio is None:
        return False, None
    if isinstance(audio, dict):
        return True, audio.get("path")
    return True, getattr(audio, "path", None)


def _extract_segment_id(row: Dict, audio_path: Optional[str], default_id: str) -> str:
    for key in ("__key__", "segment_id", "id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if audio_path:
        # Handle fsspec chained archive paths such as:
        # "tar://audio/Y0000000000_3141592.wav::https://huggingface.co/.../0.tar.gz"
        inner_path = str(audio_path).split("::", 1)[0]
        stem = os.path.splitext(os.path.basename(inner_path))[0]
        if stem:
            return stem
    return default_id


def _cast_hf_audio_column(ds, decode: bool = True, sampling_rate: int = 16000):
    from datasets import Audio

    col_names = getattr(ds, "column_names", None)
    audio_feat = Audio(sampling_rate=sampling_rate, decode=decode) if decode else Audio(decode=False)
    if isinstance(col_names, (list, tuple)):
        for col in ("audio", "wav"):
            if col in col_names:
                ds = ds.cast_column(col, audio_feat)
        return ds
    for col in ("audio", "wav"):
        try:
            ds = ds.cast_column(col, audio_feat)
        except (KeyError, ValueError):
            continue
    return ds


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
    ds = _cast_hf_audio_column(ds, decode=False)
    for i, row in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break
        yield str(row.get("text") or row.get("sentence") or "")


def _parse_hf_slice(slice_spec: Optional[str]) -> Optional[Tuple[int, int]]:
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
    """Slice an HF streaming dataset into `K/N` parts, returning `(ds, row_mod, row_rem)`."""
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
) -> Iterator[Dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    # Keep encoded bytes lazy so dropped/unrefined rows skip audio decoding & resampling entirely.
    ds = _cast_hf_audio_column(ds, decode=False)
    ds, row_mod, row_rem = _slice_hf_dataset(ds, hf_slice)

    tsv_lookup: Optional[_TsvLookup] = None
    tsv_load_failed = False
    if tsv_filename is not None:
        try:
            print(f"[Gate 1] Loading HF transcript table `{tsv_filename}`...", flush=True)
            tsv_map = _load_hf_tsv_map(tsv_filename)
            tsv_lookup = _TsvLookup(tsv_map=tsv_map)
            print(f"[Gate 1] Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.", flush=True)
        except Exception as exc:
            tsv_load_failed = True
            print(f"[Gate 1] Warning: failed to load `{tsv_filename}` from HuggingFace Hub ({exc}).", flush=True)

    yielded = 0
    skipped_audio = 0
    matched_tsv = 0
    unmatched_tsv = 0
    warned_no_tsv_match = False

    print(f"[Gate 1] Opening HuggingFace stream `speechcolab/gigaspeech2` (id/{hf_split})...", flush=True)
    for i, row in enumerate(ds):
        if row_mod > 1 and (i % row_mod) != row_rem:
            continue
        if max_samples is not None and yielded >= max_samples:
            break

        has_audio, raw_path = _peek_hf_audio_path(row)
        if not has_audio:
            skipped_audio += 1
            continue

        seg_id = _extract_segment_id(row, raw_path, f"{split}_{i:08d}")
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
                # Skip sf.info() & dict allocation when the segment is absent from refined TSV
                continue

        extracted = _extract_hf_audio(row)
        if extracted is None:
            skipped_audio += 1
            continue

        audio_path = extracted.get("path")
        dur = float(extracted["duration"])
        seg_id = _extract_segment_id(row, audio_path, seg_id)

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


def _resample_audio_mono(arr, sr: int, target_sr: int = 16000):
    """Convert audio array to mono float32 and resample to `target_sr`."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        # Handle both (samples, channels) from soundfile and (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[-1]:
            arr = arr.mean(axis=0, dtype=np.float32)
        else:
            arr = arr.mean(axis=-1, dtype=np.float32)

    sr_int = int(sr)
    if sr_int != target_sr and len(arr) > 0:
        g = math.gcd(sr_int, target_sr)
        up = target_sr // g
        down = sr_int // g
        resampled = None
        if up <= 1000 and down <= 1000:
            try:
                from scipy.signal import resample_poly

                resampled = resample_poly(arr, up, down).astype(np.float32, copy=False)
            except ImportError:
                resampled = None
        if resampled is None:
            new_len = max(1, int(round(len(arr) * float(target_sr) / float(sr_int))))
            x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            resampled = np.interp(x_new, x_old, arr).astype(np.float32)
        arr = resampled
    return arr


def _array_to_16k_flac(arr, sr: int, target_sr: int = 16000) -> bytes:
    """Normalize array to mono `target_sr` and encode as FLAC bytes."""
    import soundfile as sf

    mono_16k = _resample_audio_mono(arr, sr, target_sr=target_sr)
    audio_buf = io.BytesIO()
    sf.write(audio_buf, mono_16k, target_sr, format="FLAC")
    return audio_buf.getvalue()


def _encode_audio_bytes_to_16k_flac(raw_bytes: bytes, target_sr: int = 16000) -> bytes:
    """Decode raw audio bytes, normalize to mono `target_sr`, and encode as FLAC."""
    import soundfile as sf

    arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    return _array_to_16k_flac(arr, int(sr), target_sr=target_sr)


def _prepare_single_sample(
    sample: Dict,
    tokenizer: IndonesianBPETokenizer,
    min_duration_sec: float,
    max_duration_sec: float,
    frame_rate_hz: float,
    write_tar_shards: bool,
    split_name: str,
    fallback_idx: int,
) -> Tuple[str, Optional[Tuple[str, float, str, Optional[bytes], Optional[str]]]]:
    """Filter, tokenize, and optionally encode one sample to 16 kHz mono FLAC."""
    raw_dur = sample.get("duration")
    if raw_dur is None:
        audio_path = sample.get("audio_path")
        if not audio_path:
            return "dropped_duration", None
        import soundfile as sf

        try:
            info = sf.info(audio_path)
            dur = float(info.frames / float(info.samplerate))
        except Exception:
            return "dropped_duration", None
    else:
        dur = float(raw_dur)

    if dur < min_duration_sec or dur > max_duration_sec:
        return "dropped_duration", None

    norm_text = normalize_indonesian_text(str(sample["text"]))
    if not norm_text:
        return "dropped_empty_text", None

    token_ids = tokenizer.encode(norm_text)
    if not is_ctc_length_valid(dur, token_ids, frame_rate_hz=frame_rate_hz):
        return "dropped_ctc_length", None

    key = str(sample.get("id", f"{split_name}_{fallback_idx:08d}"))
    record = {
        "id": key,
        "audio_path": sample.get("audio_path", ""),
        "duration": round(dur, 4),
        "dataset": sample.get("dataset", "gigaspeech2_id"),
        "text": norm_text,
        "token_ids": token_ids,
    }
    json_line = json.dumps(record, ensure_ascii=False)

    audio_bytes: Optional[bytes] = None
    audio_ext: Optional[str] = None
    if write_tar_shards:
        if "audio_array" in sample:
            audio_bytes = _array_to_16k_flac(
                sample["audio_array"], int(sample["sample_rate"]), target_sr=16000
            )
            audio_ext = "flac"
        elif "audio_bytes" in sample:
            if (
                sample.get("audio_ext") == "flac"
                and int(sample.get("sample_rate", 0)) == 16000
                and int(sample.get("channels", 1)) == 1
            ):
                audio_bytes = sample["audio_bytes"]
            else:
                audio_bytes = _encode_audio_bytes_to_16k_flac(sample["audio_bytes"], target_sr=16000)
            audio_ext = "flac"
        elif sample.get("audio_path"):
            with open(sample["audio_path"], "rb") as af:
                audio_bytes = af.read()
            audio_ext = os.path.splitext(sample["audio_path"])[1].lstrip(".") or "wav"
        else:
            raise ValueError("Tar shard export requires `audio_array`, `audio_bytes`, or `audio_path`")

    return "kept", (key, dur, json_line, audio_bytes, audio_ext)


def _cpu_worker_task(
    task: Tuple[Dict, float, float, float, bool, str, int],
) -> Tuple[str, Optional[Tuple[str, float, str, Optional[bytes], Optional[str]]]]:
    sample, min_dur, max_dur, frame_rate_hz, write_tar_shards, split_name, fallback_idx = task
    assert _WORKER_TOKENIZER is not None
    return _prepare_single_sample(
        sample=sample,
        tokenizer=_WORKER_TOKENIZER,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        frame_rate_hz=frame_rate_hz,
        write_tar_shards=write_tar_shards,
        split_name=split_name,
        fallback_idx=fallback_idx,
    )


class _HFShardUploader:
    """Background uploader that pushes closed `.tar` shards to HF Hub with bounded local disk."""

    def __init__(
        self,
        repo_id: str,
        base_dir: str,
        delete_after_upload: bool = True,
        max_pending: int = 2,
        max_retries: int = 4,
        upload_fn: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.repo_id = repo_id
        self.base_dir = os.path.abspath(base_dir)
        self.delete_after_upload = delete_after_upload
        self.max_retries = max(1, max_retries)
        self._upload_fn = upload_fn or self._default_upload_fn
        self._queue: queue_mod.Queue = queue_mod.Queue(maxsize=max(1, max_pending))
        self._error: Optional[BaseException] = None
        self.uploaded_files: List[str] = []

        if upload_fn is None:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            os.environ["HF_XET_DISABLE_PROGRESS_BARS"] = "1"
            try:
                from huggingface_hub.utils import disable_progress_bars

                disable_progress_bars()
            except Exception:
                pass
            from huggingface_hub import HfApi

            self._api = HfApi()
            self._api.create_repo(repo_id=self.repo_id, repo_type="dataset", exist_ok=True)
        else:
            self._api = None

        self._thread = threading.Thread(target=self._worker, name="hf-shard-uploader", daemon=True)
        self._thread.start()

    def _default_upload_fn(self, local_path: str, path_in_repo: str) -> None:
        assert self._api is not None
        self._api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=path_in_repo,
            repo_id=self.repo_id,
            repo_type="dataset",
        )

    def _upload_with_retry(self, local_path: str, path_in_repo: str) -> None:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                self._upload_fn(local_path, path_in_repo)
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** (attempt + 1)))
        assert last_exc is not None
        raise last_exc

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            local_path, allow_delete = item
            try:
                rel_path = os.path.relpath(os.path.abspath(local_path), self.base_dir).replace(os.sep, "/")
                if rel_path.startswith(".."):
                    rel_path = os.path.basename(local_path)
                self._upload_with_retry(local_path, rel_path)
                self.uploaded_files.append(rel_path)
                if allow_delete and self.delete_after_upload and os.path.exists(local_path):
                    os.remove(local_path)
            except BaseException as exc:
                self._error = exc
            finally:
                self._queue.task_done()

    def enqueue(self, local_path: str, allow_delete: bool = True) -> None:
        while True:
            if self._error is not None:
                raise RuntimeError(f"HF shard upload failed: {self._error}") from self._error
            try:
                self._queue.put((local_path, allow_delete), timeout=0.5)
                return
            except queue_mod.Full:
                continue

    def close(self, extra_files: Sequence[str] = ()) -> None:
        while True:
            if self._error is not None:
                break
            try:
                self._queue.put(None, timeout=0.5)
                break
            except queue_mod.Full:
                continue
        self._thread.join()
        if self._error is not None:
            raise RuntimeError(f"HF shard upload failed: {self._error}") from self._error
        for fpath in extra_files:
            if fpath and os.path.exists(fpath):
                rel_path = os.path.relpath(os.path.abspath(fpath), self.base_dir).replace(os.sep, "/")
                if rel_path.startswith(".."):
                    rel_path = os.path.basename(fpath)
                self._upload_with_retry(fpath, rel_path)
                self.uploaded_files.append(rel_path)
        if self.uploaded_files:
            print(
                f"[Gate 1 HF Upload] Uploaded {len(self.uploaded_files)} file(s) -> {self.repo_id}",
                flush=True,
            )


class _TarAndManifestWriter:
    """Sequential writer for JSONL manifest + rotating WebDataset `.tar` shards."""

    def __init__(
        self,
        output_dir: str,
        split_name: str,
        write_tar_shards: bool,
        shard_size_mb: int,
        max_hours: Optional[float],
        log_every: int,
        shard_subdir: Optional[str] = None,
        manifest_name: Optional[str] = None,
        on_shard_closed: Optional[Callable[[str], None]] = None,
    ) -> None:
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        self.split_name = split_name
        self.manifest_path = os.path.join(output_dir, manifest_name or f"{split_name}.jsonl")
        self.shard_dir = os.path.join(output_dir, shard_subdir or f"{split_name}_shards")
        self.write_tar_shards = write_tar_shards
        self.max_shard_bytes = shard_size_mb * 1024 * 1024
        self.max_hours = max_hours
        self.max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
        self.log_every = log_every
        self.on_shard_closed = on_shard_closed
        self.start_time = time.monotonic()
        self.last_logged_seen = 0
        self.last_log_time = self.start_time
        self.last_pbar_update = 0.0

        self.stats: Dict[str, float] = {
            "total_seen": 0,
            "kept": 0,
            "dropped_duration": 0,
            "dropped_empty_text": 0,
            "dropped_ctc_length": 0,
            "kept_hours": 0.0,
        }
        self.scanned_rows = 0
        self.kept_sec = 0.0
        self.shard_idx = 0
        self.shard_bytes = 0
        self.mf = None
        self.tar_fh: Optional[tarfile.TarFile] = None
        self.current_shard_path: Optional[str] = None
        self.current_shard_has_data = False
        self.pbar = None

    def _open_next_shard(self) -> None:
        os.makedirs(self.shard_dir, exist_ok=True)
        self.current_shard_path = os.path.join(self.shard_dir, f"shard-{self.shard_idx:06d}.tar")
        self.tar_fh = tarfile.open(self.current_shard_path, "w")
        self.current_shard_has_data = False

    def __enter__(self) -> "_TarAndManifestWriter":
        if self.write_tar_shards:
            os.makedirs(self.shard_dir, exist_ok=True)
        self.mf = open(self.manifest_path, "w", encoding="utf-8")
        if self.max_hours is not None:
            self.pbar = _make_progress_bar(
                desc=f"[Gate 1] {self.split_name}",
                total=round(self.max_hours, 3),
                unit="h",
            )
        else:
            self.pbar = _make_progress_bar(
                desc=f"[Gate 1] {self.split_name}",
                total=None,
                unit="utt",
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None
        if self.mf is not None:
            self.mf.close()
            self.mf = None
        if self.tar_fh is not None:
            self.tar_fh.close()
            self.tar_fh = None
            if (
                exc_type is None
                and self.current_shard_has_data
                and self.on_shard_closed is not None
                and self.current_shard_path is not None
            ):
                self.on_shard_closed(self.current_shard_path)
            self.current_shard_path = None
            self.current_shard_has_data = False
        self.stats["kept_hours"] = round(self.kept_sec / 3600.0, 3)

    def _sync_progress_bar(self, force: bool = False) -> None:
        if self.pbar is None:
            return
        now = time.monotonic()
        if not force and (now - self.last_pbar_update) < 0.25:
            return
        self.last_pbar_update = now

        kept = int(self.stats["kept"])
        seen = int(self.stats["total_seen"])
        dropped = (
            int(self.stats["dropped_duration"])
            + int(self.stats["dropped_empty_text"])
            + int(self.stats["dropped_ctc_length"])
        )
        if self.max_hours is not None:
            target = round(self.kept_sec / 3600.0, 3)
            if self.pbar.total is not None:
                target = min(self.pbar.total, target)
            self.pbar.n = target
        else:
            self.pbar.n = kept

        postfix = {
            "kept": f"{kept:,}",
            "seen": f"{seen:,}",
            "drop": f"{dropped:,}",
            "shards": self.shard_idx + 1,
        }
        if self.max_hours is None:
            postfix["hrs"] = f"{self.kept_sec / 3600.0:.2f}"
        if self.scanned_rows > seen:
            postfix["scanned"] = f"{self.scanned_rows:,}"
        self.pbar.set_postfix(postfix, refresh=False)
        if force:
            self.pbar.refresh()
        else:
            self.pbar.update(0)

    def maybe_log_progress(self, force: bool = False) -> None:
        self._sync_progress_bar(force=force)
        if self.log_every <= 0:
            return
        now = time.monotonic()
        seen = int(self.stats["total_seen"])
        if force and seen == self.last_logged_seen:
            return
        hit_count = (seen - self.last_logged_seen) >= self.log_every
        # When no TTY tqdm bar is active, also emit a periodic heartbeat every 15s
        hit_heartbeat = self.pbar is None and (now - self.last_log_time) >= 15.0
        if not force and not hit_count and not hit_heartbeat:
            return
        self.last_logged_seen = seen
        self.last_log_time = now
        if self.mf is not None:
            self.mf.flush()
        elapsed = max(1e-6, now - self.start_time)
        rate = seen / elapsed
        hours_str = (
            f"{self.kept_sec / 3600.0:.2f}/{self.max_hours:.2f}h ({min(100.0, 100.0 * (self.kept_sec / 3600.0) / max(self.max_hours, 1e-9)):.1f}%)"
            if self.max_hours is not None
            else f"{self.kept_sec / 3600.0:.2f}h"
        )
        scan_part = f" | scanned={self.scanned_rows:,}" if self.scanned_rows > seen else ""
        msg = (
            f"[Gate 1] `{self.split_name}` progress: seen={seen:,} ({rate:.1f}/s){scan_part} | "
            f"kept={int(self.stats['kept']):,} ({hours_str}) | "
            f"dropped(dur={int(self.stats['dropped_duration']):,}, "
            f"text={int(self.stats['dropped_empty_text']):,}, "
            f"ctc={int(self.stats['dropped_ctc_length']):,}) | "
            f"shards={self.shard_idx + 1}"
        )
        if self.pbar is not None:
            self.pbar.write(msg)
        else:
            print(msg, flush=True)

    def add_scanned(self, count: int) -> None:
        self.scanned_rows += count
        self.maybe_log_progress()

    def add_drop(self, status: str, count: int = 1) -> None:
        self.stats["total_seen"] += count
        self.scanned_rows += count
        self.stats[status] += count
        self.maybe_log_progress()

    def try_add_kept(self, payload: Tuple[str, float, str, Optional[bytes], Optional[str]]) -> bool:
        """Write one kept record. Returns False if `max_hours` budget would be exceeded."""
        key, dur, json_line, audio_bytes, audio_ext = payload
        self.stats["total_seen"] += 1
        self.scanned_rows += 1
        if self.kept_sec + dur > self.max_sec:
            return False

        assert self.mf is not None
        self.mf.write(json_line + "\n")

        if self.write_tar_shards:
            if self.tar_fh is None:
                self._open_next_shard()
            assert self.tar_fh is not None
            assert audio_bytes is not None and audio_ext is not None
            meta_bytes = json_line.encode("utf-8")
            for fname, blob in ((f"{key}.{audio_ext}", audio_bytes), (f"{key}.json", meta_bytes)):
                info = tarfile.TarInfo(name=fname)
                info.size = len(blob)
                self.tar_fh.addfile(info, io.BytesIO(blob))
                self.shard_bytes += len(blob)
            self.current_shard_has_data = True

            if self.shard_bytes >= self.max_shard_bytes:
                closed_path = self.current_shard_path
                self.tar_fh.close()
                self.tar_fh = None
                self.current_shard_path = None
                self.current_shard_has_data = False
                self.shard_idx += 1
                self.shard_bytes = 0
                if self.on_shard_closed is not None and closed_path is not None:
                    self.on_shard_closed(closed_path)

        self.stats["kept"] += 1
        self.kept_sec += dur
        self.maybe_log_progress()
        return True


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
    workers = _resolve_num_workers(num_workers)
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

    with _TarAndManifestWriter(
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
                status, payload = _prepare_single_sample(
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
    """Put `item` onto `result_queue`, aborting cleanly if `stop_event` is set."""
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
    """Stream one HuggingFace shard slice, filter/encode in parallel, and push ready records."""
    _configure_worker_threads()
    tokenizer = IndonesianBPETokenizer(tok_model_path)
    tsv_lookup: Optional[_TsvLookup] = (
        _TsvLookup(tsv_map=tsv_map, sqlite_path=tsv_sqlite_path)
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

            has_audio, raw_path = _peek_hf_audio_path(row)
            if not has_audio:
                skipped_audio += 1
                continue

            seg_id = _extract_segment_id(row, raw_path, f"{split}_w{worker_id}_{i:08d}")
            text = row.get("text") or row.get("sentence") or ""
            if not text and tsv_lookup is not None:
                text = tsv_lookup.lookup(seg_id, raw_path)
                if text:
                    matched_tsv += 1
                else:
                    # Skip sf.info() & encoding for unrefined rows missing from TSV
                    pending_unmatched += 1
                    if pending_unmatched >= 256 and not _flush_drops():
                        break
                    continue

            extracted = _extract_hf_audio(row)
            if extracted is None:
                skipped_audio += 1
                continue

            audio_path = extracted.get("path")
            seg_id = _extract_segment_id(row, audio_path, seg_id)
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

            status, payload = _prepare_single_sample(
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
    """Stream & process HF GigaSpeech 2 shards in parallel across `num_workers` processes.

    Returns `None` if the dataset has < 2 shards or cannot be pickled for `spawn` workers,
    allowing the caller to fall back cleanly to `_iter_hf_gigaspeech2_id` + `filter_and_prepare_records`.
    """
    if num_workers <= 1 or not getattr(tokenizer, "model_path", None):
        return None

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    print(f"[Gate 1] Opening HuggingFace stream `speechcolab/gigaspeech2` (id/{hf_split})...", flush=True)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = _cast_hf_audio_column(ds, decode=False)
    ds, row_mod, _ = _slice_hf_dataset(ds, hf_slice)
    if row_mod > 1:
        # Fewer dataset shards than slices; fall back to single-stream row-modulo slicing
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

    # Verify sharded IterableDataset is picklable before spawning workers.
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
                    n_entries = _build_sqlite_tsv_index(local_tsv, tsv_sqlite_path)
                    print(
                        f"[Gate 1] Indexed {n_entries:,} transcripts into shared SQLite cache for {effective_workers} workers.",
                        flush=True,
                    )
                else:
                    tsv_map = _parse_tsv_map_file(local_tsv)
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
        procs: List[mp.Process] = []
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
            with _TarAndManifestWriter(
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
    pbar = _make_progress_bar("[Gate 1] Normalizing corpus", total=max_lines, unit="lines")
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
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of CPU worker processes (default: all available CPUs)",
    )
    parser.add_argument(
        "--hf_repo",
        type=str,
        default=None,
        help="Optional HF Dataset repo (e.g. USER/REPO) to upload each closed `.tar` shard immediately",
    )
    parser.add_argument(
        "--no_delete_after_upload",
        action="store_true",
        help="Keep local `.tar` shards after uploading to --hf_repo (default deletes to save disk)",
    )
    parser.add_argument(
        "--max_pending_uploads",
        type=int,
        default=2,
        help="Max closed `.tar` shards queued on disk waiting for HF upload (limits disk usage)",
    )
    parser.add_argument(
        "--hf_slice",
        type=str,
        default=None,
        help="Optional slice `K/N` (e.g. `0/4`) for running parallel Kaggle notebooks without collisions",
    )
    args = parser.parse_args()

    num_workers = _resolve_num_workers(args.num_workers)
    hf_slice = _parse_hf_slice(args.hf_slice)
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

    uploader: Optional[_HFShardUploader] = None
    if args.hf_repo:
        if not args.write_tar_shards:
            raise ValueError("--hf_repo requires --write_tar_shards.")
        uploader = _HFShardUploader(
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
