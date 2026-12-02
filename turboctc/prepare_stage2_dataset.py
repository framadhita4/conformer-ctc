"""Prepare a curated, mixed Stage 2 distillation dataset (GigaSpeech 2 subset + Mozilla Common Voice).

Combines:
  1. Clean, filtered utterances from existing GigaSpeech 2 `.tar` shards (or JSONL manifest).
  2. Human-verified Indonesian speech from Mozilla Common Voice (local TSV+clips archive
     from Mozilla Data Collective or Hugging Face dataset mirror).

Applies Stage 2 LLM distillation quality filters (minimum duration >= 2.0s, minimum word
count >= 5, repetition filtering, same Indonesian text normalization & BPE tokenizer as
Stage 1), interleaves both sources evenly across output WebDataset `.tar` shards, and
writes `stage2_train.jsonl` + `stage2_shards/shard-*.tar`.
"""

import argparse
import csv
import io
import json
import os
from collections import Counter
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from turboctc.data import _open_tar_stream, resolve_shard_urls
from turboctc.prepare_gigaspeech2 import (
    _HFShardUploader,
    _TarAndManifestWriter,
    _cast_hf_audio_column,
    _extract_hf_audio,
    _prepare_single_sample,
)
from turboctc.text import IndonesianBPETokenizer, normalize_indonesian_text

_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus"}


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


def _decode_audio_to_float32_mono(raw_bytes_or_path: Any) -> Tuple[np.ndarray, int, float]:
    """Decode local audio path or raw bytes (mp3/wav/flac/ogg) into 1D float32 array."""
    try:
        import soundfile as sf

        if isinstance(raw_bytes_or_path, (bytes, bytearray)):
            arr, sr = sf.read(io.BytesIO(raw_bytes_or_path), dtype="float32")
        else:
            arr, sr = sf.read(str(raw_bytes_or_path), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        arr = np.asarray(arr, dtype=np.float32)
        sr_int = int(sr)
        return arr, sr_int, float(len(arr) / float(sr_int))
    except Exception:
        import torchaudio

        if isinstance(raw_bytes_or_path, (bytes, bytearray)):
            wav, sr = torchaudio.load(io.BytesIO(raw_bytes_or_path))
        else:
            wav, sr = torchaudio.load(str(raw_bytes_or_path))
        if wav.ndim > 1:
            wav = wav.mean(dim=0)
        arr = wav.detach().cpu().numpy().astype(np.float32)
        sr_int = int(sr)
        return arr, sr_int, float(len(arr) / float(sr_int))


def _probe_audio_bytes_info(raw_bytes: bytes) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    try:
        import soundfile as sf

        info = sf.info(io.BytesIO(raw_bytes))
        sr = int(info.samplerate)
        dur = float(info.frames / float(sr)) if sr > 0 else None
        return sr, int(info.channels), dur
    except Exception:
        return None, None, None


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
        with _open_tar_stream(shard_uri) as tf:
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

                audio_ext = next((e for e in _AUDIO_EXTS if e in bucket), None)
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
                sr, channels, probed_dur = _probe_audio_bytes_info(raw_audio)
                dur = meta.get("duration", probed_dur)
                if dur is None or float(dur) <= 0.0:
                    _, _, dur = _decode_audio_to_float32_mono(raw_audio)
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
                arr, sr, dur = _decode_audio_to_float32_mono(clip_path)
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


def iter_common_voice_hf(
    repo_id: str = "fsicoli/common_voice_17_0",
    config_name: str = "id",
    split: str = "validated",
    min_up_votes: int = 1,
    max_down_votes: int = 0,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    streaming: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Stream Indonesian clips from a Hugging Face Common Voice dataset."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, config_name, split=split, streaming=streaming)
    ds = _cast_hf_audio_column(ds, decode=True, sampling_rate=16000)

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0

    for idx, row in enumerate(ds):
        text = str(row.get("sentence") or row.get("text") or "").strip()
        if not text:
            continue

        if min_up_votes > 0 and row.get("up_votes") is not None:
            if int(row["up_votes"]) < min_up_votes:
                continue
        if max_down_votes >= 0 and row.get("down_votes") is not None:
            if int(row["down_votes"]) > max_down_votes:
                continue

        audio_info = _extract_hf_audio(row)
        if audio_info is None:
            continue

        raw_path = str(audio_info.get("path") or row.get("path") or "")
        stem = os.path.splitext(os.path.basename(raw_path))[0] if raw_path else f"hf_{idx}"
        dur = float(audio_info["duration"])
        sample: Dict[str, Any] = {
            "id": f"cv_{stem}",
            "dataset": "common_voice_id",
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
            sample["channels"] = int(audio_info["channels"])

        yield sample
        seen_sec += dur
        yielded += 1
        if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
            return


def _interleave_sources(
    sources: List[Tuple[str, Iterator[Dict[str, Any]], Optional[float]]],
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Round-robin interleave sources while tracking each source's kept-hour budget externally."""
    active = list(sources)
    while active:
        next_active = []
        for name, it, cap_hours in active:
            try:
                item = next(it)
            except StopIteration:
                continue
            yield name, item
            next_active.append((name, it, cap_hours))
        active = next_active


def prepare_stage2_mixed_dataset(
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    gs2_samples: Optional[Iterable[Dict[str, Any]]] = None,
    cv_samples: Optional[Iterable[Dict[str, Any]]] = None,
    gs2_max_hours: Optional[float] = None,
    cv_max_hours: Optional[float] = None,
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 20.0,
    min_words: int = 5,
    max_consecutive_repeats: int = 3,
    max_word_dominance: float = 0.6,
    write_tar_shards: bool = True,
    shard_size_mb: int = 512,
    frame_rate_hz: float = 12.5,
    log_every: int = 500,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Filter, mix, normalize, and export Stage 2 dataset to JSONL + `.tar` shards."""
    source_specs: List[Tuple[str, Iterator[Dict[str, Any]], Optional[float]]] = []
    if gs2_samples is not None:
        source_specs.append(("gigaspeech2_id", iter(gs2_samples), gs2_max_hours))
    if cv_samples is not None:
        source_specs.append(("common_voice_id", iter(cv_samples), cv_max_hours))
    if not source_specs:
        raise ValueError("Provide at least one source (`gs2_samples` or `cv_samples`).")

    per_source_sec: Dict[str, float] = {name: 0.0 for name, _, _ in source_specs}
    per_source_kept: Dict[str, int] = {name: 0 for name, _, _ in source_specs}
    dropped_stage2_text = 0

    total_cap_hours: Optional[float] = None
    if all(cap is not None for _, _, cap in source_specs):
        total_cap_hours = sum(float(cap) for _, _, cap in source_specs if cap is not None)

    active = list(source_specs)
    with _TarAndManifestWriter(
        output_dir=output_dir,
        split_name="stage2_train",
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        max_hours=total_cap_hours,
        log_every=log_every,
        shard_subdir="stage2_shards",
        manifest_name="stage2_train.jsonl",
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
                if not is_stage2_text_clean(
                    norm_text,
                    min_words=min_words,
                    max_consecutive_repeats=max_consecutive_repeats,
                    max_word_dominance=max_word_dominance,
                ):
                    dropped_stage2_text += 1
                    writer.add_drop("dropped_empty_text")
                    next_active.append((src_name, it, cap_h))
                    continue

                sample = dict(sample)
                sample["text"] = norm_text
                status, payload = _prepare_single_sample(
                    sample=sample,
                    tokenizer=tokenizer,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    frame_rate_hz=frame_rate_hz,
                    write_tar_shards=write_tar_shards,
                    split_name="stage2_train",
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

    stats["dropped_stage2_text"] = dropped_stage2_text
    stats["per_source_kept"] = per_source_kept
    stats["per_source_hours"] = {k: round(v / 3600.0, 3) for k, v in per_source_sec.items()}
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare mixed Stage 2 distillation dataset (GigaSpeech 2 shards + Mozilla Common Voice)."
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Output folder for stage2_train.jsonl & stage2_shards")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to Stage 1 SentencePiece .model")

    # Existing GigaSpeech 2 source
    parser.add_argument("--gs2_shard_urls", type=str, default=None, help="Existing GS2 .tar shard glob/URL")
    parser.add_argument("--gs2_manifest", type=str, default=None, help="Alternative GS2 JSONL manifest with local audio")
    parser.add_argument("--gs2_max_hours", type=float, default=75.0, help="Max clean GS2 hours to include")
    parser.add_argument("--gs2_max_samples", type=int, default=None)

    # Mozilla Common Voice Indonesian source
    parser.add_argument("--cv_source", choices=["none", "hf", "tsv"], default="hf")
    parser.add_argument("--cv_dir", type=str, default=None, help="Local Common Voice folder containing validated.tsv & clips/")
    parser.add_argument("--cv_tsv", type=str, default="validated.tsv", help="TSV filename inside --cv_dir")
    parser.add_argument("--cv_hf_repo", type=str, default="fsicoli/common_voice_17_0", help="HF Common Voice dataset repo")
    parser.add_argument("--cv_hf_config", type=str, default="id")
    parser.add_argument("--cv_split", type=str, default="validated", help="HF split (e.g. validated, train, or train+validation)")
    parser.add_argument("--cv_min_up_votes", type=int, default=1)
    parser.add_argument("--cv_max_down_votes", type=int, default=0)
    parser.add_argument("--cv_max_hours", type=float, default=75.0, help="Max Common Voice hours to include")
    parser.add_argument("--cv_max_samples", type=int, default=None)

    # Stage 2 quality filters
    parser.add_argument("--min_duration", type=float, default=2.0)
    parser.add_argument("--max_duration", type=float, default=20.0)
    parser.add_argument("--min_words", type=int, default=5)
    parser.add_argument("--max_consecutive_repeats", type=int, default=3)
    parser.add_argument("--max_word_dominance", type=float, default=0.6)

    # Export options
    parser.add_argument("--no_tar_shards", action="store_true", help="Write stage2_train.jsonl only")
    parser.add_argument("--shard_size_mb", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--hf_repo", type=str, default=None, help="Optional HF repo to upload closed tar shards")
    parser.add_argument("--no_delete_after_upload", action="store_true")
    parser.add_argument("--max_pending_uploads", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tokenizer = IndonesianBPETokenizer(args.tokenizer)
    write_tar = not args.no_tar_shards

    gs2_iter: Optional[Iterable[Dict[str, Any]]] = None
    if args.gs2_shard_urls:
        gs2_iter = iter_gigaspeech2_shards(
            args.gs2_shard_urls,
            max_hours=None,  # Capped accurately after Stage 2 quality filtering inside prepare_stage2_mixed_dataset
            max_samples=args.gs2_max_samples,
        )
    elif args.gs2_manifest:
        gs2_iter = iter_gigaspeech2_manifest(
            args.gs2_manifest,
            max_hours=None,
            max_samples=args.gs2_max_samples,
        )

    cv_iter: Optional[Iterable[Dict[str, Any]]] = None
    if args.cv_source == "tsv":
        if not args.cv_dir:
            raise ValueError("--cv_dir is required when --cv_source tsv")
        cv_iter = iter_common_voice_tsv(
            cv_dir=args.cv_dir,
            tsv_name=args.cv_tsv,
            min_up_votes=args.cv_min_up_votes,
            max_down_votes=args.cv_max_down_votes,
            max_hours=None,
            max_samples=args.cv_max_samples,
        )
    elif args.cv_source == "hf":
        cv_iter = iter_common_voice_hf(
            repo_id=args.cv_hf_repo,
            config_name=args.cv_hf_config,
            split=args.cv_split,
            min_up_votes=args.cv_min_up_votes,
            max_down_votes=args.cv_max_down_votes,
            max_hours=None,
            max_samples=args.cv_max_samples,
        )

    uploader: Optional[_HFShardUploader] = None
    if args.hf_repo:
        if not write_tar:
            raise ValueError("--hf_repo requires tar shards (omit --no_tar_shards).")
        uploader = _HFShardUploader(
            repo_id=args.hf_repo,
            base_dir=args.output_dir,
            delete_after_upload=not args.no_delete_after_upload,
            max_pending=args.max_pending_uploads,
        )

    try:
        stats = prepare_stage2_mixed_dataset(
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            gs2_samples=gs2_iter,
            cv_samples=cv_iter,
            gs2_max_hours=args.gs2_max_hours,
            cv_max_hours=args.cv_max_hours,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            min_words=args.min_words,
            max_consecutive_repeats=args.max_consecutive_repeats,
            max_word_dominance=args.max_word_dominance,
            write_tar_shards=write_tar,
            shard_size_mb=args.shard_size_mb,
            log_every=args.log_every,
            on_shard_closed=(uploader.enqueue if uploader is not None else None),
        )
        if uploader is not None:
            uploader.close(
                extra_files=[os.path.join(args.output_dir, "stage2_train.jsonl"), args.tokenizer]
            )
            uploader = None
    finally:
        if uploader is not None:
            uploader.close()

    print(f"[Stage 2 Dataset] Finished: {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
