"""Shared speech corpus iterators (GigaSpeech 2, Common Voice, YODAS OWSM v4, generic HF) for Stage 1 prep."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union
import warnings

from turboctc.data.streaming import (
    _STREAM_READ_ERRORS,
    fetch_byte_range,
    iter_stream_lines,
    open_binary_stream,
    open_tar_stream,
    resolve_shard_urls,
)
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


_DEFAULT_YODAS_OWSMV4_REPO = "espnet/yodas_owsmv4"
_DEFAULT_YODAS_OWSMV4_SUBSET = "yodas0.10"
_YODAS_OWSMV4_LANG_ALIASES: Dict[str, str] = {
    "id": "ind",
    "id_id": "ind",
    "ind": "ind",
    "en": "eng",
    "eng": "eng",
    "vi": "vie",
    "vie": "vie",
    "ja": "jpn",
    "jpn": "jpn",
    "ko": "kor",
    "kor": "kor",
    "zh": "zho",
    "zho": "zho",
    "fr": "fra",
    "fra": "fra",
    "de": "deu",
    "deu": "deu",
    "es": "spa",
    "spa": "spa",
    "pt": "por",
    "por": "por",
    "ru": "rus",
    "rus": "rus",
    "it": "ita",
    "ita": "ita",
    "tr": "tur",
    "tur": "tur",
    "nl": "nld",
    "nld": "nld",
    "pl": "pol",
    "pol": "pol",
    "uk": "ukr",
    "ukr": "ukr",
    "th": "tha",
    "tha": "tha",
    "hi": "hin",
    "hin": "hin",
    "ar": "ara",
    "ara": "ara",
}
_OWSMV4_SEG_RE = re.compile(r"<([0-9]+(?:\.[0-9]+)?)>\s*([^<]+?)\s*<([0-9]+(?:\.[0-9]+)?)>")
_OWSMV4_TAG_RE = re.compile(r"<[^>]+>")


def _resolve_yodas_owsmv4_lang(cfg_name: str) -> Tuple[str, str]:
    """Map a YODAS config name (e.g. `'id'`, `'id000'`, `'ind'`) to `(dataset_tag, owsm_lang_code)`."""
    raw = cfg_name.strip().lower()
    if raw.endswith("_metadata"):
        raw = raw[: -len("_metadata")]
    base = re.sub(r"\d+$", "", raw) or raw
    owsm_lang = _YODAS_OWSMV4_LANG_ALIASES.get(raw) or _YODAS_OWSMV4_LANG_ALIASES.get(base) or base
    tag = base if base in _YODAS_OWSMV4_LANG_ALIASES else owsm_lang
    return tag, owsm_lang


def _resolve_yodas_owsmv4_subset_dir(subset: str) -> str:
    cleaned = str(subset or _DEFAULT_YODAS_OWSMV4_SUBSET).strip().strip("/")
    if not cleaned:
        return f"dump/raw/{_DEFAULT_YODAS_OWSMV4_SUBSET}"
    return cleaned if "/" in cleaned else f"dump/raw/{cleaned}"


def _parse_owsmv4_utt_duration(utt_id: str) -> Optional[float]:
    parts = utt_id.rsplit("_", 4)
    if len(parts) < 5:
        return None
    try:
        start_ms = int(parts[-4])
        end_ms = int(parts[-3])
    except ValueError:
        return None
    dur = (end_ms - start_ms) / 1000.0
    return dur if dur > 0.0 else None


def _parse_owsmv4_segments(body: str) -> List[Tuple[float, float, str]]:
    segs: List[Tuple[float, float, str]] = []
    for start_s, txt, end_s in _OWSMV4_SEG_RE.findall(body):
        cleaned = _MULTI_SPACE_RE.sub(" ", txt).strip()
        if not cleaned:
            continue
        start_f = float(start_s)
        end_f = float(end_s)
        if end_f > start_f:
            segs.append((start_f, end_f, cleaned))
    return segs


def _plan_owsmv4_utterance_chunks(
    utt_id: str,
    body: str,
    lang_tag: str,
    min_words: int,
    require_pnc: bool,
    max_segment_sec: Optional[float],
    max_gap_sec: float = 2.0,
) -> List[Dict[str, Any]]:
    """Plan clean output chunks for one OWSM v4 utterance before fetching audio bytes."""
    segments = _parse_owsmv4_segments(body)
    utt_dur = _parse_owsmv4_utt_duration(utt_id)
    planned: List[Dict[str, Any]] = []

    if not segments:
        plain = _MULTI_SPACE_RE.sub(" ", _OWSMV4_TAG_RE.sub(" ", body)).strip()
        if not plain or not is_yodas_text_clean(plain, min_words=min_words):
            return []
        if require_pnc and not has_pnc_formatting(plain):
            return []
        if max_segment_sec is not None and utt_dur is not None and utt_dur > max_segment_sec:
            return []
        return [
            {
                "sub_idx": None,
                "start_sec": None,
                "end_sec": None,
                "text": plain,
                "est_dur": utt_dur,
                "lang_tag": lang_tag,
            }
        ]

    total_dur = utt_dur if utt_dur is not None else max(e for _, e, _ in segments)
    if max_segment_sec is None or total_dur <= max_segment_sec:
        full_text = _MULTI_SPACE_RE.sub(" ", " ".join(t for _, _, t in segments)).strip()
        if is_yodas_text_clean(full_text, min_words=min_words) and (
            not require_pnc or has_pnc_formatting(full_text)
        ):
            return [
                {
                    "sub_idx": None,
                    "start_sec": None,
                    "end_sec": None,
                    "text": full_text,
                    "est_dur": total_dur,
                    "lang_tag": lang_tag,
                }
            ]
        return []

    groups: List[Tuple[float, float, List[str]]] = []
    grp_start, grp_end, grp_texts = segments[0][0], segments[0][1], [segments[0][2]]
    for s, e, txt in segments[1:]:
        if (e - grp_start) <= max_segment_sec and (s - grp_end) <= max_gap_sec:
            grp_end = e
            grp_texts.append(txt)
        else:
            groups.append((grp_start, grp_end, grp_texts))
            grp_start, grp_end, grp_texts = s, e, [txt]
    groups.append((grp_start, grp_end, grp_texts))

    for idx, (gs, ge, gtexts) in enumerate(groups):
        gtext = _MULTI_SPACE_RE.sub(" ", " ".join(gtexts)).strip()
        if not is_yodas_text_clean(gtext, min_words=min_words):
            continue
        if require_pnc and not has_pnc_formatting(gtext):
            continue
        planned.append(
            {
                "sub_idx": idx,
                "start_sec": gs,
                "end_sec": ge,
                "text": gtext,
                "est_dur": ge - gs,
                "lang_tag": lang_tag,
            }
        )
    return planned


def _parse_kaldi_ark_record(buf: bytes, rel_offset: int) -> Tuple[Optional[bytes], Optional[int]]:
    """Extract embedded audio bytes (`AUDIO` or `RIFF` Kaldi ark record) starting at `rel_offset`."""
    if rel_offset < 0 or rel_offset >= len(buf):
        return None, None
    if buf[rel_offset : rel_offset + 5] == b"AUDIO":
        if rel_offset + 6 > len(buf):
            return None, None
        len_bytes = buf[rel_offset + 5]
        if not (1 <= len_bytes <= 8):
            return None, None
        header_len = 6 + len_bytes
        if rel_offset + header_len > len(buf):
            return None, None
        payload_len = int.from_bytes(buf[rel_offset + 6 : rel_offset + header_len], "little")
        if payload_len <= 0:
            return None, None
        total_needed = header_len + payload_len
        if rel_offset + total_needed <= len(buf):
            return buf[rel_offset + header_len : rel_offset + total_needed], total_needed
        return None, total_needed
    if buf[rel_offset : rel_offset + 4] == b"RIFF":
        if rel_offset + 8 > len(buf):
            return None, None
        payload_len = int.from_bytes(buf[rel_offset + 4 : rel_offset + 8], "little") + 8
        if payload_len <= 8:
            return None, None
        if rel_offset + payload_len <= len(buf):
            return buf[rel_offset : rel_offset + payload_len], payload_len
        return None, payload_len
    return None, None


def _build_owsmv4_sample_from_raw(
    utt_id: str,
    raw_audio: bytes,
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert raw Kaldi ark audio bytes and planned text chunks into canonical sample dicts."""
    if not raw_audio or not chunks:
        return []

    if len(chunks) == 1 and chunks[0]["sub_idx"] is None:
        ch = chunks[0]
        sr, channels, probed_dur = probe_audio_bytes_info(raw_audio)
        if sr is not None and sr > 0 and probed_dur is not None and probed_dur > 0.0:
            ext = "wav" if raw_audio[:4] == b"RIFF" else "flac"
            return [
                {
                    "id": f"yodas_owsmv4_{utt_id}",
                    "dataset": f"yodas_owsmv4_{ch['lang_tag']}",
                    "text": ch["text"],
                    "duration": float(probed_dur),
                    "audio_bytes": raw_audio,
                    "audio_ext": ext,
                    "sample_rate": int(sr),
                    "channels": int(channels or 1),
                }
            ]
        try:
            arr, sr_dec, dur_dec = decode_audio_to_float32_mono(raw_audio)
        except Exception:
            return []
        if dur_dec <= 0.0 or len(arr) == 0:
            return []
        mono_16k = arr if sr_dec == 16000 else resample_audio_array_mono(arr, sr_dec, target_sr=16000)
        return [
            {
                "id": f"yodas_owsmv4_{utt_id}",
                "dataset": f"yodas_owsmv4_{ch['lang_tag']}",
                "text": ch["text"],
                "duration": float(len(mono_16k) / 16000.0),
                "audio_array": mono_16k,
                "sample_rate": 16000,
            }
        ]

    try:
        arr, sr_dec, _ = decode_audio_to_float32_mono(raw_audio)
    except Exception:
        return []
    mono_16k = arr if sr_dec == 16000 else resample_audio_array_mono(arr, sr_dec, target_sr=16000)
    if len(mono_16k) == 0:
        return []

    out: List[Dict[str, Any]] = []
    for ch in chunks:
        start_i = max(0, int(round(float(ch["start_sec"]) * 16000.0)))
        end_i = min(len(mono_16k), int(round(float(ch["end_sec"]) * 16000.0)))
        seg_wav = mono_16k[start_i:end_i]
        if len(seg_wav) == 0:
            continue
        sub_tag = f"_{int(ch['sub_idx']):02d}" if ch["sub_idx"] is not None else ""
        out.append(
            {
                "id": f"yodas_owsmv4_{utt_id}{sub_tag}",
                "dataset": f"yodas_owsmv4_{ch['lang_tag']}",
                "text": ch["text"],
                "duration": float(len(seg_wav) / 16000.0),
                "audio_array": seg_wav,
                "sample_rate": 16000,
            }
        )
    return out


def _fetch_owsmv4_window(
    repo_id: str,
    ark_rel_path: str,
    win_items: List[Tuple[int, str, int, List[Dict[str, Any]]]],
    tail_pad_bytes: int = 1024 * 1024,
) -> List[Tuple[int, Dict[str, Any]]]:
    """Fetch one coalesced byte window from a `data_wav.ark` file and decode matching samples."""
    from huggingface_hub import hf_hub_url

    uri = hf_hub_url(repo_id, ark_rel_path, repo_type="dataset")
    win_start = win_items[0][2]
    win_end = win_items[-1][2] + tail_pad_bytes - 1
    results: List[Tuple[int, Dict[str, Any]]] = []
    try:
        buf = fetch_byte_range(uri, win_start, win_end)
    except _STREAM_READ_ERRORS as exc:
        warnings.warn(
            f"Skipping YODAS OWSM v4 window '{ark_rel_path}' [{win_start}:{win_end}]: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return results

    for order_idx, utt_id, offset, chunks in win_items:
        rel_off = offset - win_start
        raw_audio, needed_total = _parse_kaldi_ark_record(buf, rel_off)
        if raw_audio is None and needed_total is not None and needed_total > 0:
            try:
                full_rec = fetch_byte_range(uri, offset, offset + needed_total - 1)
                raw_audio, _ = _parse_kaldi_ark_record(full_rec, 0)
            except _STREAM_READ_ERRORS:
                raw_audio = None
        if not raw_audio:
            continue
        for smp in _build_owsmv4_sample_from_raw(utt_id, raw_audio, chunks):
            results.append((order_idx, smp))
    return results


def _materialize_owsmv4_batch(
    batch: List[Tuple[str, str, int, List[Dict[str, Any]]]],
    repo_id: str,
    pool: Optional[ThreadPoolExecutor] = None,
    max_gap_bytes: int = 2 * 1024 * 1024,
    max_window_bytes: int = 8 * 1024 * 1024,
) -> List[Dict[str, Any]]:
    """Coalesce nearby `data_wav.ark` offsets into Range windows and fetch/decode in parallel."""
    if not batch:
        return []

    by_ark: Dict[str, List[Tuple[int, str, int, List[Dict[str, Any]]]]] = {}
    for order_idx, (utt_id, ark_rel_path, offset, chunks) in enumerate(batch):
        by_ark.setdefault(ark_rel_path, []).append((order_idx, utt_id, offset, chunks))

    windows: List[Tuple[str, List[Tuple[int, str, int, List[Dict[str, Any]]]]]] = []
    for ark_rel_path, items in by_ark.items():
        items.sort(key=lambda x: x[2])
        cur_win: List[Tuple[int, str, int, List[Dict[str, Any]]]] = [items[0]]
        win_start = items[0][2]
        prev_off = items[0][2]
        for it in items[1:]:
            off = it[2]
            if (off - prev_off) <= max_gap_bytes and (off - win_start) <= max_window_bytes:
                cur_win.append(it)
            else:
                windows.append((ark_rel_path, cur_win))
                cur_win = [it]
                win_start = off
            prev_off = off
        windows.append((ark_rel_path, cur_win))

    ordered_samples: List[Tuple[int, Dict[str, Any]]] = []
    if pool is not None and len(windows) > 1:
        futs = [pool.submit(_fetch_owsmv4_window, repo_id, ark_path, win_items) for ark_path, win_items in windows]
        for fut in futs:
            ordered_samples.extend(fut.result())
    else:
        for ark_path, win_items in windows:
            ordered_samples.extend(_fetch_owsmv4_window(repo_id, ark_path, win_items))

    ordered_samples.sort(key=lambda x: x[0])
    return [smp for _, smp in ordered_samples]


def _next_kaldi_entry(line_iter: Iterator[bytes]) -> Optional[Tuple[bytes, bytes]]:
    for raw in line_iter:
        parts = raw.split(None, 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    return None


class _YodasOwsmV4Iterator:
    """Streaming iterator over `espnet/yodas_owsmv4` (`wav.scp` + `text` + Range-fetched `data_wav.ark`)."""

    def __init__(
        self,
        repo_id: str = _DEFAULT_YODAS_OWSMV4_REPO,
        config_names: Union[str, Sequence[str]] = ("id",),
        subset: str = _DEFAULT_YODAS_OWSMV4_SUBSET,
        min_words: int = 2,
        require_pnc: bool = False,
        max_hours: Optional[float] = None,
        max_samples: Optional[int] = None,
        max_segment_sec: Optional[float] = 25.0,
        hf_slice: Optional[Tuple[int, int]] = None,
        decode_workers: Optional[int] = None,
        batch_size: int = 128,
    ) -> None:
        raw_configs = config_names.split(",") if isinstance(config_names, str) else config_names
        configs = [str(c).strip() for c in raw_configs if str(c).strip()]
        if not configs:
            raise ValueError("Provide at least one YODAS language config (e.g. 'id').")

        self.repo_id = repo_id
        self.subset_dir = _resolve_yodas_owsmv4_subset_dir(subset)
        self.min_words = min_words
        self.require_pnc = require_pnc
        self.max_hours = max_hours
        self.max_samples = max_samples
        self.max_segment_sec = max_segment_sec
        self.hf_slice = hf_slice
        self.decode_workers = decode_workers
        self.batch_size = max(1, int(batch_size))
        self._skip_remaining = 0
        self._iter: Optional[Iterator[Dict[str, Any]]] = None

        self.suffix_to_tag: Dict[bytes, str] = {}
        for cfg_name in configs:
            tag, owsm_lang = _resolve_yodas_owsmv4_lang(cfg_name)
            self.suffix_to_tag[f"_{owsm_lang}_asr".encode("ascii")] = tag
        self.target_suffixes = tuple(self.suffix_to_tag.keys())

    def skip_initial(self, count: int) -> None:
        """Skip `count` initial output samples before fetching `data_wav.ark` audio bytes."""
        self._skip_remaining = max(0, int(count))

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._iter is None:
            self._iter = _limit_samples(
                self._generate(),
                max_hours=self.max_hours,
                max_samples=self.max_samples,
            )
        return next(self._iter)

    def _generate(self) -> Iterator[Dict[str, Any]]:
        from huggingface_hub import hf_hub_url

        wav_url = hf_hub_url(self.repo_id, f"{self.subset_dir}/wav.scp", repo_type="dataset")
        text_url = hf_hub_url(self.repo_id, f"{self.subset_dir}/text", repo_type="dataset")
        slice_idx, num_slices = self.hf_slice if self.hf_slice is not None else (0, 1)
        workers = (
            max(1, int(self.decode_workers))
            if self.decode_workers is not None
            else min(8, max(1, os.cpu_count() or 4))
        )

        planned_idx = 0
        eff_batch_size = (
            min(self.batch_size, max(1, int(self.max_samples)))
            if self.max_samples is not None
            else self.batch_size
        )
        batch: List[Tuple[str, str, int, List[Dict[str, Any]]]] = []
        pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            with open_binary_stream(wav_url) as wav_stream, open_binary_stream(text_url) as text_stream:
                wav_lines = iter_stream_lines(wav_stream)
                text_lines = iter_stream_lines(text_stream)
                w_entry = _next_kaldi_entry(wav_lines)
                t_entry = _next_kaldi_entry(text_lines)

                while w_entry is not None and t_entry is not None:
                    w_uid_b, w_val_b = w_entry
                    t_uid_b, t_val_b = t_entry

                    if w_uid_b == t_uid_b:
                        if w_uid_b.endswith(self.target_suffixes):
                            lang_tag = next(
                                tag for sfx, tag in self.suffix_to_tag.items() if w_uid_b.endswith(sfx)
                            )
                            utt_id = w_uid_b.decode("utf-8", errors="replace")
                            ark_spec = w_val_b.decode("utf-8", errors="replace").strip()
                            body = t_val_b.decode("utf-8", errors="replace")
                            if ":" in ark_spec:
                                ark_rel_path, off_str = ark_spec.rsplit(":", 1)
                                try:
                                    offset = int(off_str)
                                except ValueError:
                                    offset = -1
                                if offset >= 0:
                                    planned = _plan_owsmv4_utterance_chunks(
                                        utt_id=utt_id,
                                        body=body,
                                        lang_tag=lang_tag,
                                        min_words=self.min_words,
                                        require_pnc=self.require_pnc,
                                        max_segment_sec=self.max_segment_sec,
                                    )
                                    kept_chunks: List[Dict[str, Any]] = []
                                    for ch in planned:
                                        keep_slice = (num_slices <= 1) or ((planned_idx % num_slices) == slice_idx)
                                        planned_idx += 1
                                        if not keep_slice:
                                            continue
                                        if self._skip_remaining > 0:
                                            self._skip_remaining -= 1
                                            continue
                                        kept_chunks.append(ch)
                                    if kept_chunks:
                                        batch.append((utt_id, ark_rel_path, offset, kept_chunks))
                                        if len(batch) >= eff_batch_size:
                                            yield from _materialize_owsmv4_batch(batch, self.repo_id, pool=pool)
                                            batch.clear()
                        w_entry = _next_kaldi_entry(wav_lines)
                        t_entry = _next_kaldi_entry(text_lines)
                    elif w_uid_b < t_uid_b:
                        w_entry = _next_kaldi_entry(wav_lines)
                    else:
                        t_entry = _next_kaldi_entry(text_lines)

            if batch:
                yield from _materialize_owsmv4_batch(batch, self.repo_id, pool=pool)
                batch.clear()
        finally:
            if pool is not None:
                pool.shutdown(wait=True)


def iter_yodas_hf(
    repo_id: str = _DEFAULT_YODAS_OWSMV4_REPO,
    config_names: Union[str, Sequence[str]] = ("id",),
    split: str = "train",
    subset: str = _DEFAULT_YODAS_OWSMV4_SUBSET,
    min_words: int = 2,
    require_pnc: bool = False,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    max_segment_sec: Optional[float] = 25.0,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
    decode_workers: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream speech utterances from Hugging Face YODAS OWSM v4 (`espnet/yodas_owsmv4`, `yodas0.10`, e.g. `id`)."""
    del split, streaming
    return _YodasOwsmV4Iterator(
        repo_id=repo_id,
        config_names=config_names,
        subset=subset,
        min_words=min_words,
        require_pnc=require_pnc,
        max_hours=max_hours,
        max_samples=max_samples,
        max_segment_sec=max_segment_sec,
        hf_slice=hf_slice,
        decode_workers=decode_workers,
    )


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


_DEFAULT_LEMAS_REPO = "LEMAS-Project/LEMAS-Dataset-train"


def _normalize_archive_relpath(path: str) -> str:
    cleaned = str(path or "").replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _match_lemas_shard_pairs(
    repo_files: Sequence[str],
    split: str = "train",
    config_name: str = "id",
) -> List[Tuple[str, str]]:
    """Pair `<stem>.jsonl` and `<stem>.tar.gz`/`.tgz`/`.tar` files under `<split>/<config_name>/`."""
    prefix = f"{split.strip('/')}/{config_name.strip('/')}/".lower()
    jsonl_by_stem: Dict[str, str] = {}
    tar_by_stem: Dict[str, str] = {}
    tar_exts = (".tar.gz", ".tgz", ".tar")

    for rel in repo_files:
        norm = _normalize_archive_relpath(rel)
        low = norm.lower()
        if not low.startswith(prefix):
            continue
        if low.endswith(".jsonl"):
            jsonl_by_stem[low[:-6]] = rel
            continue
        for ext in tar_exts:
            if low.endswith(ext):
                stem = low[: -len(ext)]
                # Prefer .tar.gz over .tgz/.tar if duplicates ever exist.
                if stem not in tar_by_stem or ext == ".tar.gz":
                    tar_by_stem[stem] = rel
                break

    common_stems = sorted(set(jsonl_by_stem) & set(tar_by_stem))
    return [(jsonl_by_stem[stem], tar_by_stem[stem]) for stem in common_stems]


def _load_lemas_shard_metadata(jsonl_url: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Optional[Dict[str, Any]]]]:
    """Stream one LEMAS `.jsonl` shard into relative-path and unambiguous-basename lookup dicts."""
    meta_by_path: Dict[str, Dict[str, Any]] = {}
    meta_by_name: Dict[str, Optional[Dict[str, Any]]] = {}

    with open_binary_stream(jsonl_url) as stream:
        for raw_line in iter_stream_lines(stream):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            audio_rel = _normalize_archive_relpath(str(obj.get("audio") or ""))
            text = str(obj.get("txt") or obj.get("text") or "").strip()
            if not audio_rel or not text:
                continue
            meta_by_path[audio_rel] = obj
            base = os.path.basename(audio_rel)
            if base in meta_by_name:
                meta_by_name[base] = None
            else:
                meta_by_name[base] = obj
    return meta_by_path, meta_by_name


class _LemasHfIterator:
    """Streaming iterator over paired `.jsonl` + `.tar.gz` shards in `LEMAS-Project/LEMAS-Dataset-train`."""

    def __init__(
        self,
        repo_id: str = _DEFAULT_LEMAS_REPO,
        config_name: str = "id",
        split: str = "train",
        dataset_name: Optional[str] = None,
        max_hours: Optional[float] = None,
        max_samples: Optional[int] = None,
        hf_slice: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.repo_id = repo_id
        self.config_name = config_name.strip() or "id"
        self.split = split.strip() or "train"
        self.dataset_name = (
            dataset_name.strip()
            if isinstance(dataset_name, str) and dataset_name.strip()
            else _sanitize_dataset_tag(f"lemas_{self.config_name}")
        )
        self.max_hours = max_hours
        self.max_samples = max_samples
        self.hf_slice = hf_slice
        self._skip_remaining = 0
        self._iter: Optional[Iterator[Dict[str, Any]]] = None

    def skip_initial(self, count: int) -> None:
        """Skip `count` initial yielded samples without decoding audio bytes."""
        self._skip_remaining = max(0, int(count))

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._iter is None:
            self._iter = _limit_samples(
                self._generate(),
                max_hours=self.max_hours,
                max_samples=self.max_samples,
            )
        return next(self._iter)

    def _generate(self) -> Iterator[Dict[str, Any]]:
        from huggingface_hub import HfApi, hf_hub_url

        repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        pairs = _match_lemas_shard_pairs(repo_files, split=self.split, config_name=self.config_name)
        if not pairs:
            raise FileNotFoundError(
                f"No paired .jsonl/.tar.gz shards found in '{self.repo_id}' "
                f"under '{self.split}/{self.config_name}/'."
            )

        slice_idx, num_slices = self.hf_slice if self.hf_slice is not None else (0, 1)
        sliced_pairs = [
            pair for idx, pair in enumerate(pairs) if num_slices <= 1 or (idx % num_slices) == slice_idx
        ]
        prefix = _sanitize_dataset_tag(self.dataset_name)

        for jsonl_rel, tar_rel in sliced_pairs:
            jsonl_url = hf_hub_url(self.repo_id, jsonl_rel, repo_type="dataset")
            tar_url = hf_hub_url(self.repo_id, tar_rel, repo_type="dataset")
            try:
                meta_by_path, meta_by_name = _load_lemas_shard_metadata(jsonl_url)
            except _STREAM_READ_ERRORS as exc:
                warnings.warn(
                    f"Skipping LEMAS metadata shard '{jsonl_rel}': {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            if not meta_by_path:
                continue

            try:
                with open_tar_stream(tar_url) as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        norm_name = _normalize_archive_relpath(member.name)
                        meta = meta_by_path.get(norm_name)
                        if meta is None:
                            meta = meta_by_name.get(os.path.basename(norm_name))
                        if meta is None:
                            continue

                        ext = os.path.splitext(norm_name)[1].lower()
                        if ext not in AUDIO_EXT_SET:
                            continue

                        if self._skip_remaining > 0:
                            self._skip_remaining -= 1
                            continue

                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw_audio = fobj.read()
                        if not raw_audio:
                            continue

                        raw_key = str(
                            meta.get("key")
                            or os.path.splitext(os.path.basename(norm_name))[0]
                        ).strip().replace("/", "_")
                        utt_id = raw_key if raw_key.startswith(f"{prefix}_") else f"{prefix}_{raw_key}"
                        text = str(meta.get("txt") or meta.get("text") or "").strip()
                        raw_dur = meta.get("dur")
                        dur: Optional[float] = None
                        if raw_dur is not None:
                            try:
                                parsed_dur = float(raw_dur)
                                if parsed_dur > 0.0:
                                    dur = parsed_dur
                            except (TypeError, ValueError):
                                dur = None

                        yield {
                            "id": utt_id,
                            "dataset": self.dataset_name,
                            "text": text,
                            "duration": dur,
                            "audio_bytes": raw_audio,
                            "audio_ext": ext.lstrip("."),
                        }
            except _STREAM_READ_ERRORS as exc:
                warnings.warn(
                    f"Interrupted while streaming LEMAS tar shard '{tar_rel}': {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue


def iter_lemas_hf(
    repo_id: str = _DEFAULT_LEMAS_REPO,
    config_name: str = "id",
    split: str = "train",
    dataset_name: Optional[str] = None,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream paired `.jsonl` + `.tar.gz` utterances for a language subset (e.g. `id`) from LEMAS on Hugging Face."""
    return _LemasHfIterator(
        repo_id=repo_id,
        config_name=config_name,
        split=split,
        dataset_name=dataset_name,
        max_hours=max_hours,
        max_samples=max_samples,
        hf_slice=hf_slice,
    )
