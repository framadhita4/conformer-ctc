"""Shared dataset preparation I/O: tar/manifest writers, HF uploader, TSV indexing, and sample prep."""

import io
import json
import os
import queue as queue_mod
import sqlite3
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from turboctc.preprocessing.audio import array_to_16k_flac, encode_audio_bytes_to_16k_flac
from turboctc.preprocessing.text import (
    IndonesianBPETokenizer,
    is_ctc_length_valid,
    normalize_text_for_mode,
)


def resolve_num_workers(num_workers: Optional[int]) -> int:
    if num_workers is None:
        return max(1, os.cpu_count() or 1)
    return max(1, int(num_workers))


def configure_worker_threads() -> None:
    """Prevent BLAS/OpenMP/PyTorch thread oversubscription inside worker processes."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "set_num_threads"):
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass


def make_progress_bar(
    desc: str,
    total: Optional[float] = None,
    unit: str = "it",
    unit_scale: bool = False,
):
    """Create a `tqdm` progress bar when available on an interactive TTY stream, else `None`."""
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


def parse_tsv_map_file(local_path: str) -> Dict[str, str]:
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


def build_sqlite_tsv_index(tsv_local_path: str, db_path: str) -> int:
    """Index a large `<segment_id>\\t<text>` TSV into a compact read-only SQLite file."""
    conn = sqlite3.connect(db_path)
    count = 0
    file_size = os.path.getsize(tsv_local_path) if os.path.exists(tsv_local_path) else None
    pbar = make_progress_bar("[Gate 1] Indexing TSV", total=file_size, unit="B", unit_scale=True)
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


class TsvLookup:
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


def extract_hf_audio(row: Dict) -> Optional[Dict]:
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


def peek_hf_audio_path(row: Dict) -> Tuple[bool, Optional[str]]:
    """Inspect whether `row` contains an audio field and return its path without decoding."""
    audio = row.get("audio")
    if audio is None:
        audio = row.get("wav")
    if audio is None:
        return False, None
    if isinstance(audio, dict):
        return True, audio.get("path")
    return True, getattr(audio, "path", None)


def extract_segment_id(row: Dict, audio_path: Optional[str], default_id: str) -> str:
    for key in ("__key__", "segment_id", "id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if audio_path:
        inner_path = str(audio_path).split("::", 1)[0]
        stem = os.path.splitext(os.path.basename(inner_path))[0]
        if stem:
            return stem
    return default_id


def cast_hf_audio_column(ds, decode: bool = True, sampling_rate: int = 16000):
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


def encode_sample_audio_to_bytes(
    sample: Dict,
    target_sr: int = 16000,
) -> Tuple[bytes, str]:
    """Encode a sample dict (`audio_array`, `audio_bytes`, or `audio_path`) to 16 kHz mono FLAC/bytes."""
    if "audio_array" in sample:
        audio_bytes = array_to_16k_flac(
            sample["audio_array"], int(sample["sample_rate"]), target_sr=target_sr
        )
        return audio_bytes, "flac"
    if "audio_bytes" in sample:
        if (
            sample.get("audio_ext") == "flac"
            and int(sample.get("sample_rate", 0)) == target_sr
            and int(sample.get("channels", 1)) == 1
        ):
            return sample["audio_bytes"], "flac"
        return encode_audio_bytes_to_16k_flac(sample["audio_bytes"], target_sr=target_sr), "flac"
    if sample.get("audio_path"):
        with open(sample["audio_path"], "rb") as af:
            audio_bytes = af.read()
        audio_ext = os.path.splitext(sample["audio_path"])[1].lstrip(".") or "wav"
        return audio_bytes, audio_ext
    raise ValueError("Audio export requires `audio_array`, `audio_bytes`, or `audio_path`")


def prepare_single_sample(
    sample: Dict,
    tokenizer: IndonesianBPETokenizer,
    min_duration_sec: float,
    max_duration_sec: float,
    frame_rate_hz: float,
    write_tar_shards: bool,
    split_name: str,
    fallback_idx: int,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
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

    norm_text = normalize_text_for_mode(
        str(sample["text"]), text_mode=text_mode, numbers_to_words=numbers_to_words
    )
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
        audio_bytes, audio_ext = encode_sample_audio_to_bytes(sample, target_sr=16000)

    return "kept", (key, dur, json_line, audio_bytes, audio_ext)


class HFShardUploader:
    """Background uploader that pushes closed `.tar` shards to HF Hub with bounded local disk."""

    def __init__(
        self,
        repo_id: str,
        base_dir: str,
        delete_after_upload: bool = True,
        max_pending: int = 2,
        max_retries: int = 4,
        upload_fn: Optional[Callable[[str, str], None]] = None,
        path_prefix: Optional[str] = None,
        batch_commit: bool = False,
    ) -> None:
        self.repo_id = repo_id
        self.base_dir = os.path.abspath(base_dir)
        self.delete_after_upload = delete_after_upload
        self.max_retries = max(1, max_retries)
        self.path_prefix = (path_prefix or "").strip("/")
        self.batch_commit = bool(batch_commit)
        self._upload_fn = upload_fn or self._default_upload_fn
        self._queue: queue_mod.Queue = queue_mod.Queue(maxsize=max(1, max_pending))
        self._pending_batch: List[Tuple[str, bool]] = []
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

        self._thread: Optional[threading.Thread] = None
        if not self.batch_commit:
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

    def _repo_rel_path(self, local_path: str) -> str:
        rel_path = os.path.relpath(os.path.abspath(local_path), self.base_dir).replace(os.sep, "/")
        if rel_path.startswith(".."):
            rel_path = os.path.basename(local_path)
        if self.path_prefix:
            return f"{self.path_prefix}/{rel_path}"
        return rel_path

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            local_path, allow_delete = item
            try:
                rel_path = self._repo_rel_path(local_path)
                self._upload_with_retry(local_path, rel_path)
                self.uploaded_files.append(rel_path)
                if allow_delete and self.delete_after_upload and os.path.exists(local_path):
                    os.remove(local_path)
            except BaseException as exc:
                self._error = exc
            finally:
                self._queue.task_done()

    def _commit_batch_with_retry(self, operations: Sequence[Any], commit_message: str) -> None:
        assert self._api is not None
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                self._api.create_commit(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    operations=list(operations),
                    commit_message=commit_message,
                )
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** (attempt + 1)))
        assert last_exc is not None
        raise last_exc

    def enqueue(self, local_path: str, allow_delete: bool = True) -> None:
        if self.batch_commit:
            self._pending_batch.append((local_path, allow_delete))
            return
        while True:
            if self._error is not None:
                raise RuntimeError(f"HF shard upload failed: {self._error}") from self._error
            try:
                self._queue.put((local_path, allow_delete), timeout=0.5)
                return
            except queue_mod.Full:
                continue

    def close(self, extra_files: Sequence[str] = ()) -> None:
        if self.batch_commit:
            if self._thread is not None and self._thread.is_alive():
                self._queue.put(None)
                self._thread.join()
            items: List[Tuple[str, str, bool]] = []
            for local_path, allow_delete in self._pending_batch:
                if local_path and os.path.exists(local_path):
                    items.append((local_path, self._repo_rel_path(local_path), allow_delete))
            for fpath in extra_files:
                if fpath and os.path.exists(fpath):
                    items.append((fpath, self._repo_rel_path(fpath), False))
            self._pending_batch.clear()

            if items:
                if self._api is not None:
                    from huggingface_hub import CommitOperationAdd

                    operations = [
                        CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=local_path)
                        for local_path, rel_path, _ in items
                    ]
                    print(
                        f"[Gate 1 HF Upload] Creating single commit for {len(operations)} file(s) -> {self.repo_id}...",
                        flush=True,
                    )
                    self._commit_batch_with_retry(
                        operations,
                        commit_message=f"Upload {len(operations)} file(s)",
                    )
                    for local_path, rel_path, allow_delete in items:
                        self.uploaded_files.append(rel_path)
                        if allow_delete and self.delete_after_upload and os.path.exists(local_path):
                            os.remove(local_path)
                else:
                    for local_path, rel_path, allow_delete in items:
                        self._upload_with_retry(local_path, rel_path)
                        self.uploaded_files.append(rel_path)
                        if allow_delete and self.delete_after_upload and os.path.exists(local_path):
                            os.remove(local_path)
            if self.uploaded_files:
                print(
                    f"[Gate 1 HF Upload] Uploaded {len(self.uploaded_files)} file(s) -> {self.repo_id}",
                    flush=True,
                )
            return

        while True:
            if self._error is not None:
                break
            try:
                self._queue.put(None, timeout=0.5)
                break
            except queue_mod.Full:
                continue
        if self._thread is not None:
            self._thread.join()
        if self._error is not None:
            raise RuntimeError(f"HF shard upload failed: {self._error}") from self._error
        for fpath in extra_files:
            if fpath and os.path.exists(fpath):
                rel_path = self._repo_rel_path(fpath)
                self._upload_with_retry(fpath, rel_path)
                self.uploaded_files.append(rel_path)
        if self.uploaded_files:
            print(
                f"[Gate 1 HF Upload] Uploaded {len(self.uploaded_files)} file(s) -> {self.repo_id}",
                flush=True,
            )


class TarAndManifestWriter:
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

    def __enter__(self) -> "TarAndManifestWriter":
        if self.write_tar_shards:
            os.makedirs(self.shard_dir, exist_ok=True)
        self.mf = open(self.manifest_path, "w", encoding="utf-8")
        if self.max_hours is not None:
            self.pbar = make_progress_bar(
                desc=f"[Gate 1] {self.split_name}",
                total=round(self.max_hours, 3),
                unit="h",
            )
        else:
            self.pbar = make_progress_bar(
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
