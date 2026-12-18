"""Shared dataset preparation I/O: worker helpers, HF audio extraction, and tar/manifest writers."""

import io
import json
import os
import sys
import tarfile
import time
from typing import Any, Callable, Dict, Optional, Tuple

from turboctc.prepare.hf_upload import HFShardUploader
from turboctc.prepare.io_progress import make_progress_bar
from turboctc.prepare.tsv import TsvLookup, build_sqlite_tsv_index, parse_tsv_map_file
from turboctc.preprocessing.audio import array_to_16k_flac, encode_audio_bytes_to_16k_flac
from turboctc.preprocessing.text import (
    IndonesianBPETokenizer,
    is_ctc_length_valid,
    normalize_text_for_mode,
)

__all__ = [
    "HFShardUploader",
    "TarAndManifestWriter",
    "TsvLookup",
    "build_sqlite_tsv_index",
    "cast_hf_audio_column",
    "configure_worker_threads",
    "encode_sample_audio_to_bytes",
    "extract_hf_audio",
    "extract_segment_id",
    "make_progress_bar",
    "parse_tsv_map_file",
    "peek_hf_audio_path",
    "prepare_single_sample",
    "resolve_num_workers",
]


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
