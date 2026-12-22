"""Core Lhotse Shar encoding, checkpoint state, cut writing, and augment-pass helpers."""

import io
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf

from turboctc.data.lhotse import _HF_SHAR_INDEX_FILENAME, filter_cuts_for_ctc, load_lhotse_cuts
from turboctc.preprocessing.audio import array_to_16k_flac


def encode_waveform_bytes(wav: np.ndarray, sample_rate: int, audio_format: str) -> bytes:
    """Encode a 1D mono float32 waveform into FLAC or WAV bytes for Lhotse Shar writing."""
    if audio_format.strip().lower() == "flac":
        return array_to_16k_flac(wav, sr=sample_rate, target_sr=sample_rate)
    buf = io.BytesIO()
    sf.write(buf, wav, sample_rate, format="WAV")
    return buf.getvalue()


def load_json_state(state_path: str, log_prefix: str = "[Lhotse]") -> Optional[Dict[str, Any]]:
    """Load a JSON checkpoint state file if it exists, returning `None` on missing/corrupt."""
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as sf_fh:
            return json.load(sf_fh)
    except Exception as exc:
        print(f"{log_prefix} Warning: failed to load {state_path}: {exc}", flush=True)
        return None


def save_json_state(state_path: str, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON checkpoint state file."""
    tmp_path = f"{state_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as sf_fh:
        json.dump(payload, sf_fh)
    os.replace(tmp_path, state_path)


def make_supervision(
    lhotse: Any, utt_id: str, dur: float, text: str, language: str = "id"
) -> Any:
    """Construct a standard single-channel Lhotse `SupervisionSegment`."""
    return lhotse.SupervisionSegment(
        id=utt_id, recording_id=utt_id, start=0.0, duration=dur, channel=0, language=language, text=text
    )


def write_cut_bytes_to_shar(
    lhotse: Any,
    writer: Any,
    *,
    utt_id: str,
    dur: float,
    sup: Optional[Any] = None,
    supervisions: Optional[List[Any]] = None,
    custom: Dict[str, Any],
    audio_bytes: bytes,
    audio_format: str,
    sample_rate: int = 16000,
) -> None:
    """Write pre-encoded audio bytes directly to Shar tar+cuts without decode/re-encode."""
    sups = list(supervisions) if supervisions is not None else ([sup] if sup is not None else [])
    fmt = audio_format.strip().lower()
    if fmt == "flac" and "recording" in getattr(writer, "writers", {}):
        from lhotse.shar.utils import to_shar_placeholder
        from lhotse.utils import fastcopy

        rec_stub = lhotse.Recording(
            id=utt_id,
            sampling_rate=sample_rate,
            num_samples=max(1, int(round(dur * sample_rate))),
            duration=dur,
            sources=[lhotse.AudioSource(type="memory", channels=[0], source=b"")],
        )
        cut = lhotse.MonoCut(
            id=utt_id, start=0.0, duration=dur, channel=0,
            recording=rec_stub, supervisions=sups, custom=custom,
        )
        shar_rec = to_shar_placeholder(rec_stub, cut)
        cut = fastcopy(cut, start=0, recording=shar_rec)
        tar_w = writer.writers["recording"].tar_writer
        tar_w.write(f"{utt_id}.{fmt}", io.BytesIO(audio_bytes))
        tar_w.write(f"{utt_id}.json", io.BytesIO(json.dumps(shar_rec.to_dict()).encode("utf-8")), count=False)
        writer.writers["cuts"].write(cut)
        return

    rec = lhotse.Recording.from_bytes(audio_bytes, recording_id=utt_id)
    writer.write(
        lhotse.MonoCut(
            id=utt_id, start=0.0, duration=dur, channel=0,
            recording=rec, supervisions=sups, custom=custom,
        )
    )


def export_lhotse_shar(
    cuts: Any,
    output_dir: str,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    num_jobs: int = 1,
    include_cuts: bool = True,
    fault_tolerant: bool = True,
) -> Dict[str, List[str]]:
    """Export a Lhotse `CutSet` to Lhotse Shar format (`cuts.*.jsonl.gz` + `recording.*.tar`)."""
    os.makedirs(output_dir, exist_ok=True)
    return cuts.to_shar(
        output_dir=output_dir,
        fields={"recording": audio_format},
        shard_size=shard_size,
        include_cuts=include_cuts,
        num_jobs=max(1, int(num_jobs)),
        fault_tolerant=fault_tolerant,
    )


def _write_shar_index_file(
    output_dir: str,
    audio_format: str,
    kept_cuts: int,
    kept_sec: float,
    cut_names: Sequence[str],
    rec_names: Sequence[str],
    shard_offset: int = 0,
) -> str:
    """Write `shar_index.json` (or `shar_index.<offset>.json` when `shard_offset > 0`)."""
    os.makedirs(output_dir, exist_ok=True)
    fname = _HF_SHAR_INDEX_FILENAME if shard_offset <= 0 else f"shar_index.{int(shard_offset):06d}.json"
    index_path = os.path.join(output_dir, fname)
    payload = {
        "format": "lhotse_shar_v1",
        "audio_format": audio_format,
        "kept_cuts": int(kept_cuts),
        "kept_sec": round(float(kept_sec), 4),
        "kept_hours": round(float(kept_sec) / 3600.0, 4),
        "cuts": list(cut_names),
        "recording": list(rec_names),
    }
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return index_path


def validate_augment_bounds(
    min_duration_sec: float, max_duration_sec: float,
    max_hours: Optional[float], max_samples: Optional[int],
    repeat_source: Optional[bool], max_source_passes: int,
) -> Tuple[int, float]:
    """Validate common Shar augmentation bounds and return `(eff_max_passes, max_sec)`."""
    if min_duration_sec < 0.0 or max_duration_sec < min_duration_sec:
        raise ValueError(f"Expected 0 <= min_duration_sec <= max_duration_sec, got ({min_duration_sec}, {max_duration_sec}).")
    if max_hours is not None and max_hours <= 0.0:
        raise ValueError(f"max_hours must be > 0 when set, got {max_hours}.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be > 0 when set, got {max_samples}.")
    eff_repeat = bool(max_hours is not None or max_samples is not None) if repeat_source is None else bool(repeat_source)
    return (max(1, int(max_source_passes)) if eff_repeat else 1), (float(max_hours) * 3600.0 if max_hours is not None else float("inf"))


def open_augment_pass_cuts(
    *, shar_dir: str, seed: int, shuffle_shards: bool,
    balance_alpha: Optional[float], corpus_weights: Optional[Union[str, Sequence[float]]],
    min_duration_sec: float, max_duration_sec: float,
    tokenizer: Optional[Any], filter_ctc_invalid: bool,
    frame_rate_hz: float, max_ctc_length_ratio: float,
    text_mode: str, numbers_to_words: Optional[bool],
) -> Any:
    cuts = load_lhotse_cuts(
        shar_dir=shar_dir, split_for_dataloading=False, shuffle_shards=shuffle_shards,
        stateful_shuffle=True, seed=seed, balance_alpha=balance_alpha,
        corpus_weights=corpus_weights, balance_corpora=True,
    )
    return filter_cuts_for_ctc(
        cuts, min_duration_sec=min_duration_sec, max_duration_sec=max_duration_sec,
        tokenizer=tokenizer, filter_ctc_invalid=filter_ctc_invalid,
        frame_rate_hz=frame_rate_hz, max_ctc_length_ratio=max_ctc_length_ratio,
        text_mode=text_mode, numbers_to_words=numbers_to_words,
    )
