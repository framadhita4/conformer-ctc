"""Generic Hugging Face ASR dataset streaming iterator."""

import os
from typing import Any, Dict, Iterator, Optional, Tuple

from turboctc.prepare.hf_gs2 import build_sample_from_extracted_audio
from turboctc.prepare.io import cast_hf_audio_column, extract_hf_audio
from turboctc.prepare.sources.common import (
    iter_hf_sliced,
    limit_samples,
    load_hf_dataset,
    resolve_repo_dataset_name,
    sanitize_dataset_tag,
)

_DEFAULT_HF_TEXT_COLUMNS = ("raw_transcription", "sentence", "text", "transcription", "transcript")


def _resolve_hf_row_text(row: Dict[str, Any], text_column: Optional[str]) -> str:
    if text_column:
        return str(row.get(text_column) or "").strip()
    for col in _DEFAULT_HF_TEXT_COLUMNS:
        val = row.get(col)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def iter_hf_asr_dataset(
    repo_id: str,
    config_name: Optional[str] = None,
    split: str = "train",
    text_column: Optional[str] = None,
    audio_column: Optional[str] = None,
    dataset_name: Optional[str] = None,
    id_prefix: Optional[str] = None,
    trust_remote_code: bool = False,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Stream any Hugging Face ASR dataset (`fleurs`, `librivox`, `indocsc`, etc.) into canonical sample dicts."""
    from datasets import Audio

    if not repo_id or not str(repo_id).strip():
        raise ValueError("`repo_id` must be a non-empty Hugging Face dataset repository ID.")

    cfg_clean = config_name.strip() if isinstance(config_name, str) and config_name.strip() else None
    ds = load_hf_dataset(
        repo_id, cfg_clean, split=split, streaming=streaming, trust_remote_code=trust_remote_code
    )

    audio_col = audio_column.strip() if isinstance(audio_column, str) and audio_column.strip() else None
    if audio_col and audio_col not in ("audio", "wav"):
        try:
            ds = ds.cast_column(audio_col, Audio(sampling_rate=16000, decode=True))
        except (KeyError, ValueError):
            pass
    else:
        ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)

    resolved_dataset = (
        dataset_name.strip()
        if isinstance(dataset_name, str) and dataset_name.strip()
        else resolve_repo_dataset_name(repo_id, cfg_clean)
    )
    prefix = sanitize_dataset_tag(id_prefix) if id_prefix else resolved_dataset

    def _generate() -> Iterator[Dict[str, Any]]:
        for idx, row in iter_hf_sliced(ds, hf_slice):
            text = _resolve_hf_row_text(row, text_column)
            if not text:
                continue
            audio_row = {"audio": row.get(audio_col)} if (audio_col and audio_col not in ("audio", "wav")) else row
            audio_info = extract_hf_audio(audio_row)
            if audio_info is None:
                continue
            raw_id = str(
                row.get("utt_id")
                or row.get("segment_id")
                or row.get("id")
                or os.path.splitext(os.path.basename(str(audio_info.get("path") or "")))[0]
                or f"{idx:08d}"
            ).strip()
            clean_id = raw_id.replace("/", "_")
            utt_id = clean_id if clean_id.startswith(f"{prefix}_") else f"{prefix}_{clean_id}"
            yield build_sample_from_extracted_audio(utt_id, resolved_dataset, text, audio_info)

    yield from limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)
