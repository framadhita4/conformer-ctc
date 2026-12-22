"""Shared helpers for Lhotse Shar streaming export (stats, resume state, prefetch, error checks)."""

import http.client
import os
import queue as queue_mod
import tarfile
import threading
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple
import zlib

from turboctc.prepare.hf_gs2 import put_queue_or_stop
from turboctc.prepare.lhotse.shar import load_json_state, make_supervision, write_cut_bytes_to_shar
from turboctc.preprocessing.text import IndonesianBPETokenizer, is_ctc_length_valid

_DROP_KEYS = ("dropped_duration", "dropped_empty_text", "dropped_ctc_length", "dropped_audio")

_RECOVERABLE_STREAM_MSG_SUBSTRINGS = (
    "unexpected end of data", "incomplete read", "incompleteread",
    "timed out", "timeout", "connection", "chunkedencoding",
    "bad gzip", "truncated", "eof",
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


def empty_export_stats(output_dir: str) -> Dict[str, Any]:
    return {
        "output_dir": output_dir, "seen": 0, "kept_cuts": 0, "kept_hours": 0.0,
        "dropped_duration": 0, "dropped_empty_text": 0, "dropped_ctc_length": 0, "dropped_audio": 0,
    }


def passes_ctc_filter(
    norm_text: str,
    dur: float,
    tokenizer: Optional[IndonesianBPETokenizer],
    filter_ctc_invalid: bool,
    frame_rate_hz: float,
    max_ctc_length_ratio: float,
) -> bool:
    if not filter_ctc_invalid or tokenizer is None:
        return True
    return is_ctc_length_valid(
        dur, tokenizer.encode(norm_text), frame_rate_hz=frame_rate_hz, max_length_ratio=max_ctc_length_ratio
    )


def resolve_export_state_paths(output_dir: str) -> Tuple[str, str]:
    """Store resume state beside `output_dir` so Lhotse Shar sees only Shar files inside `output_dir`."""
    abs_out = os.path.abspath(output_dir).rstrip(os.sep)
    return f"{abs_out}.export_state.json", f"{abs_out}.export_kept_ids.txt"


def apply_saved_export_stats(
    stats: Dict[str, Any], saved: Dict[str, Any], shard_offset: int
) -> Tuple[float, int]:
    """Populate `stats` from a loaded checkpoint dict and return `(kept_sec, effective_shard_offset)`."""
    stats["seen"] = int(saved.get("seen", 0))
    stats["kept_cuts"] = int(saved.get("kept_cuts", 0))
    for k in _DROP_KEYS:
        stats[k] = int(saved.get(k, 0))
    return float(saved.get("kept_sec", 0.0)), max(int(shard_offset), int(saved.get("next_shard_offset", 0)))


def write_exported_cut(
    lhotse: Any,
    writer: Any,
    *,
    utt_id: str,
    dur: float,
    norm_text: str,
    raw_text: str,
    dataset_name: str,
    has_pnc: bool,
    audio_bytes: bytes,
    audio_format: str,
    stats: Dict[str, Any],
    kept_sec: float,
    log_every: int,
) -> float:
    """Write one validated cut to Shar, increment stats, log progress, and return updated `kept_sec`."""
    write_cut_bytes_to_shar(
        lhotse, writer, utt_id=utt_id, dur=dur,
        sup=make_supervision(lhotse, utt_id, dur, norm_text),
        custom={"dataset": dataset_name, "raw_text": raw_text, "has_pnc": has_pnc},
        audio_bytes=audio_bytes, audio_format=audio_format,
    )
    stats["kept_cuts"] += 1
    kept_sec += dur
    if log_every > 0 and stats["kept_cuts"] % log_every == 0:
        print(
            f"[Lhotse Shar Export] kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h) "
            f"seen={stats['seen']:,}",
            flush=True,
        )
    return kept_sec


def start_prefetch_thread(
    samples: Iterable[Dict[str, Any]], maxsize: int = 2048
) -> Tuple[queue_mod.Queue, threading.Event, threading.Thread]:
    stop_prefetch = threading.Event()
    sample_queue: queue_mod.Queue = queue_mod.Queue(maxsize=maxsize)

    def _run() -> None:
        try:
            for item in samples:
                if not put_queue_or_stop(sample_queue, (True, item), stop_prefetch):
                    return
            put_queue_or_stop(sample_queue, (False, None), stop_prefetch)
        except BaseException as exc:
            put_queue_or_stop(sample_queue, (False, exc), stop_prefetch)

    thread = threading.Thread(target=_run, name="lhotse-sample-prefetch", daemon=True)
    thread.start()
    return sample_queue, stop_prefetch, thread


def iter_prefetched_queue(sample_queue: queue_mod.Queue) -> Iterator[Dict[str, Any]]:
    while True:
        ok, payload = sample_queue.get()
        if not ok:
            if payload is not None:
                raise payload
            break
        yield payload


def load_resume_state(state_path: str) -> Optional[Dict[str, Any]]:
    return load_json_state(state_path, "[Lhotse Shar Export]")
