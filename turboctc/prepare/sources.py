"""Shared speech dataset iterators and text quality filters for Stage 2 & Stage 3 prep."""

import csv
import json
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from turboctc.data.streaming import open_tar_stream, resolve_shard_urls
from turboctc.prepare.io import (
    TarAndManifestWriter,
    cast_hf_audio_column,
    extract_hf_audio,
    prepare_single_sample,
)
from turboctc.prepare.pnc import has_pnc_formatting
from turboctc.preprocessing.audio import (
    AUDIO_EXT_SET,
    decode_audio_to_float32_mono,
    probe_audio_bytes_info,
)
from turboctc.preprocessing.text import IndonesianBPETokenizer, normalize_indonesian_text

_ANNOTATION_ONLY_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
_MULTI_SPACE_RE = re.compile(r"\s+")


def is_stage2_text_clean(
    norm_text: str,
    min_words: int = 5,
    max_consecutive_repeats: int = 3,
    max_word_dominance: float = 0.6,
) -> bool:
    """Return True if normalized transcript has enough linguistic context for LLM distillation."""
    words = norm_text.split()
    if len(words) < min_words:
        return False

    if max_consecutive_repeats > 1:
        run = 1
        for idx in range(1, len(words)):
            if words[idx] == words[idx - 1]:
                run += 1
                if run >= max_consecutive_repeats:
                    return False
            else:
                run = 1

    if len(words) >= 6:
        top_count = Counter(words).most_common(1)[0][1]
        if (top_count / float(len(words))) > max_word_dominance:
            return False

    return True


def iter_gigaspeech2_shards(
    shard_urls: str,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream samples from existing GigaSpeech 2 WebDataset `.tar` shards."""
    shards = resolve_shard_urls(shard_urls)
    if not shards:
        raise FileNotFoundError(f"No tar shards matched: {shard_urls}")

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0

    for shard_uri in shards:
        grouped: Dict[str, Dict[str, bytes]] = {}
        with open_tar_stream(shard_uri) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                data = fobj.read()
                stem, ext = os.path.splitext(member.name)
                ext = ext.lower()
                bucket = grouped.setdefault(stem, {})
                bucket[ext] = data

                audio_ext = next((e for e in AUDIO_EXT_SET if e in bucket), None)
                meta_ext = ".json" if ".json" in bucket else (".txt" if ".txt" in bucket else None)
                if audio_ext is None or meta_ext is None:
                    continue

                sample_files = grouped.pop(stem)
                if meta_ext == ".json":
                    meta = json.loads(sample_files[".json"].decode("utf-8"))
                else:
                    meta = {"text": sample_files[".txt"].decode("utf-8")}

                text = str(meta.get("text") or "").strip()
                if not text:
                    continue

                raw_audio = sample_files[audio_ext]
                sr, channels, probed_dur = probe_audio_bytes_info(raw_audio)
                dur = meta.get("duration", probed_dur)
                if dur is None or float(dur) <= 0.0:
                    _, _, dur = decode_audio_to_float32_mono(raw_audio)
                dur = float(dur)

                raw_id = str(meta.get("id") or os.path.basename(stem))
                utt_id = raw_id if raw_id.startswith("gs2_") else f"gs2_{raw_id}"

                yield {
                    "id": utt_id,
                    "dataset": str(meta.get("dataset") or "gigaspeech2_id"),
                    "text": text,
                    "duration": dur,
                    "audio_bytes": raw_audio,
                    "audio_ext": audio_ext.lstrip("."),
                    "sample_rate": sr or 0,
                    "channels": channels or 0,
                }
                seen_sec += dur
                yielded += 1
                if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
                    return


def iter_gigaspeech2_manifest(
    manifest_path: str,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream samples from an existing JSONL manifest pointing to local audio files."""
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0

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
            utt_id = raw_id if raw_id.startswith("gs2_") else f"gs2_{raw_id}"
            yield {
                "id": utt_id,
                "dataset": str(obj.get("dataset") or "gigaspeech2_id"),
                "text": text,
                "duration": dur if dur > 0.0 else None,
                "audio_path": audio_path,
            }
            if dur > 0.0:
                seen_sec += dur
            yielded += 1
            if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
                return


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
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0

    with open(tsv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            text = str(row.get("sentence") or row.get("text") or "").strip()
            rel_path = str(row.get("path") or "").strip()
            if not text or not rel_path:
                continue

            if min_up_votes > 0 and row.get("up_votes") not in (None, ""):
                if int(row["up_votes"]) < min_up_votes:
                    continue
            if max_down_votes >= 0 and row.get("down_votes") not in (None, ""):
                if int(row["down_votes"]) > max_down_votes:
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
            seen_sec += dur
            yielded += 1
            if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
                return


def _hf_audio_to_sample(
    sample_id: str,
    dataset_name: str,
    text: str,
    audio_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a canonical speech sample dict from `extract_hf_audio()` output."""
    dur = float(audio_info["duration"])
    sample: Dict[str, Any] = {
        "id": sample_id,
        "dataset": dataset_name,
        "text": text,
        "duration": dur,
    }
    if "audio_array" in audio_info:
        sample["audio_array"] = audio_info["audio_array"]
        sample["sample_rate"] = int(audio_info["sample_rate"])
    else:
        sample["audio_bytes"] = audio_info["audio_bytes"]
        sample["audio_ext"] = audio_info["audio_ext"]
        sample["sample_rate"] = int(audio_info["sample_rate"])
        sample["channels"] = int(audio_info.get("channels", 1))
    return sample


def is_yodas_text_clean(
    text: str,
    min_words: int = 2,
    max_non_latin_ratio: float = 0.25,
) -> bool:
    """Filter YODAS YouTube captions against stage-tag-only, non-Indonesian script, or spam."""
    cleaned = _MULTI_SPACE_RE.sub(" ", _ANNOTATION_ONLY_RE.sub(" ", str(text or ""))).strip()
    if not cleaned:
        return False

    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if not alpha_chars:
        return False
    non_latin = sum(1 for ch in alpha_chars if ord(ch) > 0x024F)
    if (non_latin / float(len(alpha_chars))) > max_non_latin_ratio:
        return False

    norm = normalize_indonesian_text(cleaned)
    words = norm.split()
    if len(words) < min_words:
        return False
    if len(words) >= 6:
        top_count = Counter(words).most_common(1)[0][1]
        if (top_count / float(len(words))) > 0.6:
            return False
    return True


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
    from datasets import load_dataset

    ds = load_dataset(repo_id, config_name, split=split, streaming=streaming)
    ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)

    for idx, row in enumerate(ds):
        if num_slices > 1 and (idx % num_slices) != slice_idx:
            continue
        text = str(row.get("sentence") or row.get("text") or "").strip()
        if not text:
            continue

        if min_up_votes > 0 and row.get("up_votes") is not None:
            if int(row["up_votes"]) < min_up_votes:
                continue
        if max_down_votes >= 0 and row.get("down_votes") is not None:
            if int(row["down_votes"]) > max_down_votes:
                continue

        audio_info = extract_hf_audio(row)
        if audio_info is None:
            continue

        raw_path = str(audio_info.get("path") or row.get("path") or "")
        stem = os.path.splitext(os.path.basename(raw_path))[0] if raw_path else f"hf_{idx}"
        sample = _hf_audio_to_sample(f"cv_{stem}", "common_voice_id", text, audio_info)
        yield sample
        seen_sec += float(sample["duration"])
        yielded += 1
        if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
            return


def iter_yodas_hf(
    repo_id: str = "espnet/yodas",
    config_names: Union[str, Sequence[str]] = ("id000",),
    split: str = "train",
    min_words: int = 2,
    require_pnc: bool = False,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Stream Indonesian speech utterances from Hugging Face `espnet/yodas` (`id000`, `id100`, etc.)."""
    from datasets import load_dataset

    if isinstance(config_names, str):
        configs = [c.strip() for c in config_names.split(",") if c.strip()]
    else:
        configs = [str(c).strip() for c in config_names if str(c).strip()]
    if not configs:
        raise ValueError("Provide at least one YODAS config name (e.g. 'id000').")

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)

    for cfg_name in configs:
        ds = load_dataset(repo_id, cfg_name, split=split, streaming=streaming, trust_remote_code=True)
        ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)
        for idx, row in enumerate(ds):
            if num_slices > 1 and (idx % num_slices) != slice_idx:
                continue
            text = str(row.get("text") or row.get("sentence") or "").strip()
            if not is_yodas_text_clean(text, min_words=min_words):
                continue
            if require_pnc and not has_pnc_formatting(text):
                continue

            audio_info = extract_hf_audio(row)
            if audio_info is None:
                continue

            raw_id = str(row.get("utt_id") or row.get("id") or f"{cfg_name}_{idx:08d}").strip()
            utt_id = raw_id if raw_id.startswith("yodas_") else f"yodas_{raw_id}"
            sample = _hf_audio_to_sample(utt_id.replace("/", "_"), f"yodas_{cfg_name}", text, audio_info)
            yield sample
            seen_sec += float(sample["duration"])
            yielded += 1
            if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
                return


def export_interleaved_speech_sources(
    source_specs: List[Tuple[str, Iterable[Dict[str, Any]], Optional[float]]],
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    split_name: str,
    shard_subdir: str,
    manifest_name: str,
    text_filter: Optional[Callable[[str], bool]] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    write_tar_shards: bool = True,
    shard_size_mb: int = 512,
    frame_rate_hz: float = 12.5,
    log_every: int = 500,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Round-robin mix, filter, normalize, and export speech sources to JSONL + `.tar` shards."""
    if not source_specs:
        raise ValueError("Provide at least one speech source.")

    per_source_sec: Dict[str, float] = {name: 0.0 for name, _, _ in source_specs}
    per_source_kept: Dict[str, int] = {name: 0 for name, _, _ in source_specs}
    dropped_text_filter = 0

    total_cap_hours: Optional[float] = None
    if all(cap is not None for _, _, cap in source_specs):
        total_cap_hours = sum(float(cap) for _, _, cap in source_specs if cap is not None)

    active = [(name, iter(it), cap) for name, it, cap in source_specs]
    with TarAndManifestWriter(
        output_dir=output_dir,
        split_name=split_name,
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        max_hours=total_cap_hours,
        log_every=log_every,
        shard_subdir=shard_subdir,
        manifest_name=manifest_name,
        on_shard_closed=on_shard_closed,
    ) as writer:
        fallback_idx = 0
        while active:
            next_active = []
            for src_name, it, cap_h in active:
                cap_sec = cap_h * 3600.0 if cap_h is not None else float("inf")
                if per_source_sec[src_name] >= cap_sec:
                    continue
                try:
                    sample = next(it)
                except StopIteration:
                    continue

                norm_text = normalize_indonesian_text(str(sample.get("text") or ""))
                if text_filter is not None and not text_filter(norm_text):
                    dropped_text_filter += 1
                    writer.add_drop("dropped_empty_text")
                    next_active.append((src_name, it, cap_h))
                    continue

                sample_copy = dict(sample)
                sample_copy["text"] = norm_text
                status, payload = prepare_single_sample(
                    sample=sample_copy,
                    tokenizer=tokenizer,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    frame_rate_hz=frame_rate_hz,
                    write_tar_shards=write_tar_shards,
                    split_name=split_name,
                    fallback_idx=fallback_idx,
                )
                fallback_idx += 1

                if status != "kept" or payload is None:
                    writer.add_drop(status)
                    next_active.append((src_name, it, cap_h))
                    continue

                dur = payload[1]
                if per_source_sec[src_name] + dur > cap_sec:
                    continue
                if not writer.try_add_kept(payload):
                    continue

                per_source_sec[src_name] += dur
                per_source_kept[src_name] += 1
                if per_source_sec[src_name] < cap_sec:
                    next_active.append((src_name, it, cap_h))
            active = next_active

        writer.maybe_log_progress(force=True)
        stats: Dict[str, Any] = dict(writer.stats)

    stats["dropped_text_filter"] = dropped_text_filter
    stats["per_source_kept"] = per_source_kept
    stats["per_source_hours"] = {k: round(v / 3600.0, 3) for k, v in per_source_sec.items()}
    return stats
