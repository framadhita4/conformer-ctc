"""Hugging Face dataset audio extraction, path inspection, and column casting helpers."""

import io
import os
from typing import Any, Dict, Optional, Tuple


def _build_array_info(arr: Any, sr: Any, path: Optional[str]) -> Optional[Dict[str, Any]]:
    sr_int = int(sr)
    if sr_int <= 0 or len(arr) == 0:
        return None
    return {
        "audio_array": arr,
        "sample_rate": sr_int,
        "duration": float(len(arr) / float(sr_int)),
        "path": path,
    }


def _get_audio_field(row: Dict) -> Any:
    audio = row.get("audio")
    return audio if audio is not None else row.get("wav")


def extract_hf_audio(row: Dict) -> Optional[Dict]:
    """Safely extract audio payload + metadata from an HF dataset row, or `None` if unavailable."""
    audio = _get_audio_field(row)
    if audio is None:
        return None

    if isinstance(audio, dict):
        path = audio.get("path")
        arr, sr = audio.get("array"), audio.get("sampling_rate")
        if arr is not None and sr is not None:
            return _build_array_info(arr, sr, path)
        raw_bytes = audio.get("bytes")
        if not raw_bytes:
            return None
        import soundfile as sf

        try:
            info = sf.info(io.BytesIO(raw_bytes))
        except Exception:
            return None
        sr_int = int(info.samplerate)
        if sr_int <= 0 or info.frames <= 0:
            return None
        return {
            "audio_bytes": raw_bytes,
            "audio_ext": os.path.splitext(str(path or ""))[1].lstrip(".").lower() or "wav",
            "sample_rate": sr_int,
            "channels": int(info.channels),
            "duration": float(info.frames / float(sr_int)),
            "path": path,
        }

    if hasattr(audio, "get_all_samples"):
        try:
            decoded = audio.get_all_samples()
        except Exception:
            return None
        data = decoded.data.mean(dim=0) if decoded.data.ndim > 1 else decoded.data
        return _build_array_info(data.cpu().numpy(), decoded.sample_rate, getattr(audio, "path", None))

    return None


def peek_hf_audio_path(row: Dict) -> Tuple[bool, Optional[str]]:
    """Inspect whether `row` contains an audio field and return its path without decoding."""
    audio = _get_audio_field(row)
    if audio is None:
        return False, None
    path = audio.get("path") if isinstance(audio, dict) else getattr(audio, "path", None)
    return True, path


def extract_segment_id(row: Dict, audio_path: Optional[str], default_id: str) -> str:
    for key in ("__key__", "segment_id", "id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if audio_path:
        stem = os.path.splitext(os.path.basename(str(audio_path).split("::", 1)[0]))[0]
        if stem:
            return stem
    return default_id


def cast_hf_audio_column(ds, decode: bool = True, sampling_rate: int = 16000):
    from datasets import Audio

    col_names = getattr(ds, "column_names", None)
    audio_feat = Audio(sampling_rate=sampling_rate, decode=decode) if decode else Audio(decode=False)
    cols = [c for c in ("audio", "wav") if c in col_names] if isinstance(col_names, (list, tuple)) else ("audio", "wav")
    for col in cols:
        try:
            ds = ds.cast_column(col, audio_feat)
        except (KeyError, ValueError):
            continue
    return ds
