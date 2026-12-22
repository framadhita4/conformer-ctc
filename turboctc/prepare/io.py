"""Shared dataset preparation I/O: worker helpers, sample encoding, and re-exports."""

import json
import os
import sys
from typing import Dict, Optional, Tuple

from turboctc.prepare.hf_audio import (
    cast_hf_audio_column,
    extract_hf_audio,
    extract_segment_id,
    peek_hf_audio_path,
)
from turboctc.prepare.hf_upload import HFShardUploader
from turboctc.prepare.io_progress import make_progress_bar
from turboctc.prepare.tar_writer import TarAndManifestWriter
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
    return max(1, os.cpu_count() or 1) if num_workers is None else max(1, int(num_workers))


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


def encode_sample_audio_to_bytes(sample: Dict, target_sr: int = 16000) -> Tuple[bytes, str]:
    """Encode a sample dict (`audio_array`, `audio_bytes`, or `audio_path`) to 16 kHz mono FLAC/bytes."""
    if "audio_array" in sample:
        return array_to_16k_flac(sample["audio_array"], int(sample["sample_rate"]), target_sr=target_sr), "flac"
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
        return audio_bytes, os.path.splitext(sample["audio_path"])[1].lstrip(".") or "wav"
    raise ValueError("Audio export requires `audio_array`, `audio_bytes`, or `audio_path`")


def _resolve_sample_duration(sample: Dict) -> Optional[float]:
    raw_dur = sample.get("duration")
    if raw_dur is not None:
        return float(raw_dur)
    audio_path = sample.get("audio_path")
    if not audio_path:
        return None
    import soundfile as sf

    try:
        info = sf.info(audio_path)
        return float(info.frames / float(info.samplerate))
    except Exception:
        return None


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
    dur = _resolve_sample_duration(sample)
    if dur is None or dur < min_duration_sec or dur > max_duration_sec:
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
    audio_bytes, audio_ext = encode_sample_audio_to_bytes(sample, target_sr=16000) if write_tar_shards else (None, None)
    return "kept", (key, dur, json.dumps(record, ensure_ascii=False), audio_bytes, audio_ext)
