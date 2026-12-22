"""Local GigaSpeech 2 shard/manifest and Common Voice TSV/HF iterators."""

import csv
import json
import os
from typing import Any, Dict, Iterator, Optional, Tuple

from turboctc.data.streaming import resolve_shard_urls
from turboctc.prepare.hf_gs2 import build_sample_from_extracted_audio
from turboctc.prepare.io import cast_hf_audio_column, extract_hf_audio
from turboctc.prepare.sources.common import (
    iter_hf_sliced,
    iter_tar_shard_entries,
    limit_samples,
    load_hf_dataset,
)
from turboctc.preprocessing.audio import decode_audio_to_float32_mono, probe_audio_bytes_info


def iter_gigaspeech2_shards(
    shard_urls: str,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream samples from existing GigaSpeech 2 WebDataset `.tar` shards."""
    shards = resolve_shard_urls(shard_urls)
    if not shards:
        raise FileNotFoundError(f"No tar shards matched: {shard_urls}")

    def _generate() -> Iterator[Dict[str, Any]]:
        for shard_uri in shards:
            for stem, audio_ext, raw_audio, meta in iter_tar_shard_entries(shard_uri):
                text = str(meta.get("text") or "").strip()
                if not text:
                    continue
                sr, channels, probed_dur = probe_audio_bytes_info(raw_audio)
                dur = meta.get("duration", probed_dur)
                if dur is None or float(dur) <= 0.0:
                    _, _, dur = decode_audio_to_float32_mono(raw_audio)
                raw_id = str(meta.get("id") or os.path.basename(stem))
                yield {
                    "id": raw_id if raw_id.startswith("gs2_") else f"gs2_{raw_id}",
                    "dataset": str(meta.get("dataset") or "gigaspeech2_id"),
                    "text": text,
                    "duration": float(dur),
                    "audio_bytes": raw_audio,
                    "audio_ext": audio_ext.lstrip("."),
                    "sample_rate": sr or 0,
                    "channels": channels or 0,
                }

    yield from limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


def iter_gigaspeech2_manifest(
    manifest_path: str,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream samples from an existing JSONL manifest pointing to local audio files."""

    def _generate() -> Iterator[Dict[str, Any]]:
        with open(manifest_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                audio_path = str(obj.get("audio_path") or "")
                text = str(obj.get("text") or "").strip()
                if not audio_path or not os.path.exists(audio_path) or not text:
                    continue
                dur = float(obj.get("duration") or 0.0)
                raw_id = str(obj.get("id") or os.path.splitext(os.path.basename(audio_path))[0] or f"row_{idx}")
                yield {
                    "id": raw_id if raw_id.startswith("gs2_") else f"gs2_{raw_id}",
                    "dataset": str(obj.get("dataset") or "gigaspeech2_id"),
                    "text": text,
                    "duration": dur if dur > 0.0 else None,
                    "audio_path": audio_path,
                }

    yield from limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


def _votes_pass(row: Dict[str, Any], min_up_votes: int, max_down_votes: int) -> bool:
    if min_up_votes > 0 and row.get("up_votes") not in (None, "") and int(row["up_votes"]) < min_up_votes:
        return False
    if max_down_votes >= 0 and row.get("down_votes") not in (None, "") and int(row["down_votes"]) > max_down_votes:
        return False
    return True


def iter_common_voice_tsv(
    cv_dir: str,
    tsv_name: str = "validated.tsv",
    min_up_votes: int = 1,
    max_down_votes: int = 0,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream Indonesian clips from a local Mozilla Common Voice directory (`tsv` + `clips/`)."""
    tsv_path = tsv_name if os.path.isabs(tsv_name) else os.path.join(cv_dir, tsv_name)
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"Common Voice TSV not found: {tsv_path}")
    clips_dir = os.path.join(cv_dir, "clips")

    def _generate() -> Iterator[Dict[str, Any]]:
        with open(tsv_path, "r", encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f, delimiter="\t")):
                text = str(row.get("sentence") or row.get("text") or "").strip()
                rel_path = str(row.get("path") or "").strip()
                if not text or not rel_path or not _votes_pass(row, min_up_votes, max_down_votes):
                    continue
                clip_path = rel_path if os.path.isabs(rel_path) else os.path.join(clips_dir, rel_path)
                if not os.path.exists(clip_path):
                    clip_path = os.path.join(cv_dir, rel_path)
                    if not os.path.exists(clip_path):
                        continue
                try:
                    arr, sr, dur = decode_audio_to_float32_mono(clip_path)
                except Exception:
                    continue
                if dur <= 0.0 or sr <= 0:
                    continue
                stem = os.path.splitext(os.path.basename(rel_path))[0] or f"utt_{idx}"
                yield {
                    "id": f"cv_{stem}",
                    "dataset": "common_voice_id",
                    "text": text,
                    "duration": dur,
                    "audio_array": arr,
                    "sample_rate": sr,
                }

    yield from limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


def iter_common_voice_hf(
    repo_id: str = "fsicoli/common_voice_17_0",
    config_name: str = "id",
    split: str = "validated",
    min_up_votes: int = 1,
    max_down_votes: int = 0,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Stream Indonesian clips from a Hugging Face Common Voice dataset."""
    ds = cast_hf_audio_column(
        load_hf_dataset(repo_id, config_name, split=split, streaming=streaming),
        decode=True,
        sampling_rate=16000,
    )

    def _generate() -> Iterator[Dict[str, Any]]:
        for idx, row in iter_hf_sliced(ds, hf_slice):
            text = str(row.get("sentence") or row.get("text") or "").strip()
            if not text or not _votes_pass(row, min_up_votes, max_down_votes):
                continue
            audio_info = extract_hf_audio(row)
            if audio_info is None:
                continue
            raw_path = str(audio_info.get("path") or row.get("path") or "")
            stem = os.path.splitext(os.path.basename(raw_path))[0] if raw_path else f"hf_{idx}"
            yield build_sample_from_extracted_audio(f"cv_{stem}", "common_voice_id", text, audio_info)

    yield from limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)
