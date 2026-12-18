"""Shared speech corpus iterators (GigaSpeech 2, Common Voice, YODAS v3, generic HF) for Stage 1 prep."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import re
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union
import warnings

from turboctc.data.streaming import _STREAM_READ_ERRORS, open_tar_stream, resolve_shard_urls
from turboctc.prepare.hf_gs2 import build_sample_from_extracted_audio
from turboctc.prepare.io import cast_hf_audio_column, extract_hf_audio
from turboctc.prepare.pnc import has_pnc_formatting
from turboctc.preprocessing.audio import (
    AUDIO_EXT_SET,
    decode_audio_to_float32_mono,
    probe_audio_bytes_info,
    resample_audio_array_mono,
)
from turboctc.preprocessing.text import normalize_indonesian_text

_ANNOTATION_ONLY_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
_MULTI_SPACE_RE = re.compile(r"\s+")
_DEFAULT_HF_TEXT_COLUMNS = (
    "raw_transcription",
    "sentence",
    "text",
    "transcription",
    "transcript",
)


def _limit_samples(
    samples: Iterable[Dict[str, Any]],
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield samples up to `max_hours` total duration and/or `max_samples` count."""
    if max_samples is not None and max_samples <= 0:
        return
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0
    for sample in samples:
        yield sample
        seen_sec += float(sample.get("duration") or 0.0)
        yielded += 1
        if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
            return


def _iter_hf_sliced(
    ds: Iterable[Dict[str, Any]],
    hf_slice: Optional[Tuple[int, int]],
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield `(idx, row)` pairs matching `hf_slice = (slice_idx, num_slices)`."""
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)
    for idx, row in enumerate(ds):
        if num_slices > 1 and (idx % num_slices) != slice_idx:
            continue
        yield idx, row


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
            grouped: Dict[str, Dict[str, bytes]] = {}
            with open_tar_stream(shard_uri) as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    stem, ext = os.path.splitext(member.name)
                    bucket = grouped.setdefault(stem, {})
                    bucket[ext.lower()] = fobj.read()

                    audio_ext = next((e for e in AUDIO_EXT_SET if e in bucket), None)
                    meta_ext = ".json" if ".json" in bucket else (".txt" if ".txt" in bucket else None)
                    if audio_ext is None or meta_ext is None:
                        continue

                    sample_files = grouped.pop(stem)
                    meta = (
                        json.loads(sample_files[".json"].decode("utf-8"))
                        if meta_ext == ".json"
                        else {"text": sample_files[".txt"].decode("utf-8")}
                    )
                    text = str(meta.get("text") or "").strip()
                    if not text:
                        continue

                    raw_audio = sample_files[audio_ext]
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

    yield from _limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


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

    yield from _limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


def _votes_pass(row: Dict[str, Any], min_up_votes: int, max_down_votes: int) -> bool:
    if min_up_votes > 0 and row.get("up_votes") not in (None, ""):
        if int(row["up_votes"]) < min_up_votes:
            return False
    if max_down_votes >= 0 and row.get("down_votes") not in (None, ""):
        if int(row["down_votes"]) > max_down_votes:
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

    yield from _limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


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

    words = normalize_indonesian_text(cleaned).split()
    if len(words) < min_words:
        return False
    if len(words) >= 6:
        top_count = Counter(words).most_common(1)[0][1]
        if (top_count / float(len(words))) > 0.6:
            return False
    return True


def _split_name_aliases(split: str) -> Tuple[str, ...]:
    s = split.strip().lower()
    if s in ("val", "dev", "validation"):
        return ("validation", "val", "dev")
    return (s,)


def _match_parquet_files(
    files: Sequence[str],
    cfg_clean: Optional[str],
    split: str,
) -> List[str]:
    parquets = [f for f in files if f.lower().endswith(".parquet")]
    if not parquets:
        return []

    if cfg_clean:
        cfg_lower = cfg_clean.lower()
        cfg_matches = [f for f in parquets if f"/{cfg_lower}/" in f"/{f.lower()}"]
        if not cfg_matches and cfg_lower != "default":
            cfg_matches = [f for f in parquets if "/default/" in f"/{f.lower()}"]
        if cfg_matches:
            parquets = cfg_matches

    aliases = _split_name_aliases(split)
    split_matches = [
        f
        for f in parquets
        if any(
            f"/{alias}/" in f"/{f.lower()}"
            or os.path.basename(f.lower()).startswith(f"{alias}-")
            or os.path.basename(f.lower()).startswith(f"{alias}.")
            for alias in aliases
        )
    ]
    return sorted(split_matches)


def _load_hf_parquet_fallback(
    repo_id: str,
    cfg_clean: Optional[str],
    split: str,
    streaming: bool,
) -> Any:
    """Fall back to Parquet files on `main` or `refs/convert/parquet` when `datasets>=4` rejects `.py` scripts."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi()
    candidates = [("main", api.list_repo_files(repo_id, repo_type="dataset"))]
    try:
        pq_files = api.list_repo_files(repo_id, repo_type="dataset", revision="refs/convert/parquet")
        candidates.append(("refs/convert/parquet", pq_files))
    except Exception:
        pass

    for rev, repo_files in candidates:
        matched = _match_parquet_files(repo_files, cfg_clean=cfg_clean, split=split)
        if matched:
            urls = [hf_hub_url(repo_id, path, repo_type="dataset", revision=rev) for path in matched]
            return load_dataset("parquet", data_files={"train": urls}, split="train", streaming=streaming)

    raise RuntimeError(
        f"Dataset `{repo_id}` (config={cfg_clean!r}, split={split!r}) relies on a Python loading script "
        f"that `datasets>=4.0` no longer supports and has no matching Parquet files on `main` or "
        f"`refs/convert/parquet`. Install `datasets<4.0.0` (e.g., `pip install 'datasets<4.0.0'`) to load it."
    )


def _load_hf_dataset(
    repo_id: str,
    config_name: Optional[str],
    split: str,
    streaming: bool,
    trust_remote_code: bool = False,
) -> Any:
    from datasets import load_dataset

    load_kwargs: Dict[str, Any] = {"split": split, "streaming": streaming}
    if trust_remote_code:
        load_kwargs["trust_remote_code"] = True

    try:
        if config_name is not None:
            return load_dataset(repo_id, config_name, **load_kwargs)
        return load_dataset(repo_id, **load_kwargs)
    except RuntimeError as exc:
        if "dataset scripts are no longer supported" not in str(exc).lower():
            raise
        return _load_hf_parquet_fallback(repo_id, config_name, split=split, streaming=streaming)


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
    ds = _load_hf_dataset(repo_id, config_name, split=split, streaming=streaming)
    ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)

    def _generate() -> Iterator[Dict[str, Any]]:
        for idx, row in _iter_hf_sliced(ds, hf_slice):
            text = str(row.get("sentence") or row.get("text") or "").strip()
            if not text or not _votes_pass(row, min_up_votes, max_down_votes):
                continue
            audio_info = extract_hf_audio(row)
            if audio_info is None:
                continue
            raw_path = str(audio_info.get("path") or row.get("path") or "")
            stem = os.path.splitext(os.path.basename(raw_path))[0] if raw_path else f"hf_{idx}"
            yield build_sample_from_extracted_audio(f"cv_{stem}", "common_voice_id", text, audio_info)

    yield from _limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


def _extract_yodas3_transcripts(meta_ds: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        str(r["id"]): r["transcript"]
        for r in meta_ds
        if r.get("id") is not None and r.get("transcript")
    }


def _decode_yodas3_member_segments(
    key: str,
    segments: List[Any],
    raw_bytes: bytes,
    lang: str,
    min_words: int,
    require_pnc: bool,
) -> Optional[List[Tuple[int, Dict[str, Any]]]]:
    """Decode one YODAS v3 audio member and slice clean transcript segments."""
    try:
        arr, sr, _ = decode_audio_to_float32_mono(raw_bytes)
    except Exception:
        return None
    mono_16k = arr if sr == 16000 else resample_audio_array_mono(arr, sr, target_sr=16000)
    if len(mono_16k) == 0:
        return None

    out: List[Tuple[int, Dict[str, Any]]] = []
    for seg_idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not is_yodas_text_clean(text, min_words=min_words):
            continue
        if require_pnc and not has_pnc_formatting(text):
            continue

        start_ms = float(seg.get("start") or 0.0)
        dur_ms = float(seg.get("duration") or 0.0)
        if dur_ms <= 0.0:
            continue
        start_i = max(0, int(round((start_ms / 1000.0) * 16000.0)))
        end_i = min(len(mono_16k), int(round(((start_ms + dur_ms) / 1000.0) * 16000.0)))
        seg_wav = mono_16k[start_i:end_i]
        if len(seg_wav) == 0:
            continue

        out.append(
            (
                seg_idx,
                {
                    "id": f"yodas3_{key}_{seg_idx:04d}",
                    "dataset": f"yodas3_{lang}",
                    "text": text,
                    "duration": float(len(seg_wav) / 16000.0),
                    "audio_array": seg_wav,
                    "sample_rate": 16000,
                },
            )
        )
    return out


def _yield_decoded_yodas3_member(
    decoded: Optional[List[Tuple[int, Dict[str, Any]]]],
    segments: List[Any],
    slice_idx: int,
    num_slices: int,
    shard_level_slice: bool,
    row_counter: List[int],
) -> Iterator[Dict[str, Any]]:
    if decoded is None:
        return
    if shard_level_slice or num_slices <= 1:
        for seg_idx, seg in enumerate(segments):
            if isinstance(seg, dict):
                row_counter[0] += 1
        for _, sample in decoded:
            yield sample
        return

    by_idx = dict(decoded)
    for seg_idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        keep = (row_counter[0] % num_slices) == slice_idx
        row_counter[0] += 1
        if keep and seg_idx in by_idx:
            yield by_idx[seg_idx]


def _iter_yodas3_shard_samples(
    tar_url: str,
    shard_meta: Dict[str, Any],
    lang: str,
    min_words: int,
    require_pnc: bool,
    slice_idx: int,
    num_slices: int,
    shard_level_slice: bool,
    row_counter: List[int],
    decode_workers: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream segment dicts from one YODAS v3 `.tar` shard."""
    is_remote = "://" in tar_url
    max_attempts = 3 if is_remote else 1
    completed_keys = set()
    workers = max(1, int(decode_workers)) if decode_workers is not None else min(8, max(1, os.cpu_count() or 4))
    max_in_flight = max(2, workers * 2)

    for attempt in range(max_attempts):
        try:
            with open_tar_stream(tar_url) as archive:
                if workers <= 1:
                    for member in archive:
                        if not member.isfile():
                            continue
                        key = os.path.splitext(os.path.basename(member.name))[0]
                        if key in completed_keys:
                            continue
                        raw_transcript = shard_meta.get(key)
                        if not raw_transcript:
                            continue
                        try:
                            segments = json.loads(raw_transcript) if isinstance(raw_transcript, str) else raw_transcript
                        except Exception:
                            continue
                        if not isinstance(segments, list) or not segments:
                            continue

                        fobj = archive.extractfile(member)
                        if fobj is None:
                            continue
                        raw_bytes = fobj.read()
                        if not raw_bytes:
                            continue

                        decoded = _decode_yodas3_member_segments(
                            key=key,
                            segments=segments,
                            raw_bytes=raw_bytes,
                            lang=lang,
                            min_words=min_words,
                            require_pnc=require_pnc,
                        )
                        yield from _yield_decoded_yodas3_member(
                            decoded=decoded,
                            segments=segments,
                            slice_idx=slice_idx,
                            num_slices=num_slices,
                            shard_level_slice=shard_level_slice,
                            row_counter=row_counter,
                        )
                        completed_keys.add(key)
                    return

                in_flight: deque = deque()
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    try:
                        for member in archive:
                            if not member.isfile():
                                continue
                            key = os.path.splitext(os.path.basename(member.name))[0]
                            if key in completed_keys:
                                continue
                            raw_transcript = shard_meta.get(key)
                            if not raw_transcript:
                                continue
                            try:
                                segments = json.loads(raw_transcript) if isinstance(raw_transcript, str) else raw_transcript
                            except Exception:
                                continue
                            if not isinstance(segments, list) or not segments:
                                continue

                            fobj = archive.extractfile(member)
                            if fobj is None:
                                continue
                            raw_bytes = fobj.read()
                            if not raw_bytes:
                                continue

                            fut = pool.submit(
                                _decode_yodas3_member_segments,
                                key,
                                segments,
                                raw_bytes,
                                lang,
                                min_words,
                                require_pnc,
                            )
                            in_flight.append((key, segments, fut))
                            if len(in_flight) >= max_in_flight:
                                done_key, done_segs, done_fut = in_flight.popleft()
                                yield from _yield_decoded_yodas3_member(
                                    decoded=done_fut.result(),
                                    segments=done_segs,
                                    slice_idx=slice_idx,
                                    num_slices=num_slices,
                                    shard_level_slice=shard_level_slice,
                                    row_counter=row_counter,
                                )
                                completed_keys.add(done_key)
                    except _STREAM_READ_ERRORS:
                        while in_flight:
                            done_key, done_segs, done_fut = in_flight.popleft()
                            yield from _yield_decoded_yodas3_member(
                                decoded=done_fut.result(),
                                segments=done_segs,
                                slice_idx=slice_idx,
                                num_slices=num_slices,
                                shard_level_slice=shard_level_slice,
                                row_counter=row_counter,
                            )
                            completed_keys.add(done_key)
                        raise

                    while in_flight:
                        done_key, done_segs, done_fut = in_flight.popleft()
                        yield from _yield_decoded_yodas3_member(
                            decoded=done_fut.result(),
                            segments=done_segs,
                            slice_idx=slice_idx,
                            num_slices=num_slices,
                            shard_level_slice=shard_level_slice,
                            row_counter=row_counter,
                        )
                        completed_keys.add(done_key)
            return
        except _STREAM_READ_ERRORS as exc:
            if attempt + 1 < max_attempts:
                time.sleep(min(2.0 * (attempt + 1), 10.0))
                continue
            warnings.warn(
                f"Skipping remainder of truncated/corrupt YODAS shard '{tar_url}' "
                f"after {max_attempts} attempt(s): {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return


def _iter_yodas3_samples(
    repo_id: str,
    lang: str,
    split: str = "train",
    min_words: int = 2,
    require_pnc: bool = False,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
    decode_workers: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream YODAS v3 (`espnet/yodas3.1`) Parquet metadata + WebDataset `.tar` audio shards."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_url

    repo_files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    audio_prefix = f"data/{lang}/audio/"
    meta_prefix = f"data/{lang}/metadata/"

    audio_by_shard = {
        f[len(audio_prefix) : -4]: f
        for f in repo_files
        if f.startswith(audio_prefix) and f.endswith(".tar")
    }
    meta_by_shard = {
        f[len(meta_prefix) : -8]: f
        for f in repo_files
        if f.startswith(meta_prefix) and f.endswith(".parquet")
    }
    if not audio_by_shard:
        raise FileNotFoundError(
            f"No `{audio_prefix}*.tar` shards found in `{repo_id}` for language {lang!r}."
        )

    paired_shards = sorted(set(audio_by_shard) & set(meta_by_shard))
    all_shards = paired_shards or sorted(audio_by_shard)
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)
    shard_level_slice = num_slices > 1 and len(all_shards) >= num_slices

    global_meta: Optional[Dict[str, Any]] = None
    if not paired_shards:
        meta_ds = load_dataset(repo_id, f"{lang}_metadata", split=split, streaming=streaming)
        global_meta = _extract_yodas3_transcripts(meta_ds)

    row_counter = [0]
    for s_idx, shard_key in enumerate(all_shards):
        if shard_level_slice and (s_idx % num_slices) != slice_idx:
            continue

        if paired_shards:
            meta_url = hf_hub_url(repo_id, meta_by_shard[shard_key], repo_type="dataset")
            meta_ds = load_dataset("parquet", data_files=meta_url, split="train", streaming=True)
            shard_meta = _extract_yodas3_transcripts(meta_ds)
        else:
            assert global_meta is not None
            shard_meta = global_meta

        if not shard_meta:
            continue

        tar_url = hf_hub_url(repo_id, audio_by_shard[shard_key], repo_type="dataset")
        yield from _iter_yodas3_shard_samples(
            tar_url=tar_url,
            shard_meta=shard_meta,
            lang=lang,
            min_words=min_words,
            require_pnc=require_pnc,
            slice_idx=slice_idx,
            num_slices=num_slices,
            shard_level_slice=shard_level_slice,
            row_counter=row_counter,
            decode_workers=decode_workers,
        )


def iter_yodas_hf(
    repo_id: str = "espnet/yodas3.1",
    config_names: Union[str, Sequence[str]] = ("id",),
    split: str = "train",
    min_words: int = 2,
    require_pnc: bool = False,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
    decode_workers: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream speech utterances from Hugging Face YODAS v3 (`espnet/yodas3.1`, e.g. `id`, `en`)."""
    raw_configs = config_names.split(",") if isinstance(config_names, str) else config_names
    configs = [str(c).strip() for c in raw_configs if str(c).strip()]
    if not configs:
        raise ValueError("Provide at least one YODAS v3 language config (e.g. 'id').")

    def _generate() -> Iterator[Dict[str, Any]]:
        for cfg_name in configs:
            lang = cfg_name[: -len("_metadata")] if cfg_name.endswith("_metadata") else cfg_name
            yield from _iter_yodas3_samples(
                repo_id=repo_id,
                lang=lang,
                split=split,
                min_words=min_words,
                require_pnc=require_pnc,
                hf_slice=hf_slice,
                streaming=streaming,
                decode_workers=decode_workers,
            )

    yield from _limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)


def _resolve_hf_row_text(row: Dict[str, Any], text_column: Optional[str]) -> str:
    if text_column:
        return str(row.get(text_column) or "").strip()
    for col in _DEFAULT_HF_TEXT_COLUMNS:
        val = row.get(col)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _sanitize_dataset_tag(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_").lower()
    return cleaned or "hf_asr"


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
    ds = _load_hf_dataset(
        repo_id,
        cfg_clean,
        split=split,
        streaming=streaming,
        trust_remote_code=trust_remote_code,
    )

    audio_col = audio_column.strip() if isinstance(audio_column, str) and audio_column.strip() else None
    if audio_col and audio_col not in ("audio", "wav"):
        try:
            ds = ds.cast_column(audio_col, Audio(sampling_rate=16000, decode=True))
        except (KeyError, ValueError):
            pass
    else:
        ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)

    resolved_dataset = dataset_name.strip() if isinstance(dataset_name, str) and dataset_name.strip() else None
    if resolved_dataset is None:
        base_name = repo_id.rstrip("/").split("/")[-1]
        resolved_dataset = (
            _sanitize_dataset_tag(f"{base_name}_{cfg_clean}")
            if cfg_clean and cfg_clean.lower() != "default"
            else _sanitize_dataset_tag(base_name)
        )
    prefix = _sanitize_dataset_tag(id_prefix) if id_prefix else resolved_dataset

    def _generate() -> Iterator[Dict[str, Any]]:
        for idx, row in _iter_hf_sliced(ds, hf_slice):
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

    yield from _limit_samples(_generate(), max_hours=max_hours, max_samples=max_samples)
