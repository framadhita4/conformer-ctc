"""Shared speech corpus iterators (GigaSpeech 2, Common Voice, YODAS) for Stage 1 prep."""

from collections import Counter
import csv
import json
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from turboctc.data.streaming import open_tar_stream, resolve_shard_urls
from turboctc.prepare.hf_gs2 import build_sample_from_extracted_audio
from turboctc.prepare.io import cast_hf_audio_column, extract_hf_audio
from turboctc.prepare.pnc import has_pnc_formatting
from turboctc.preprocessing.audio import (
    AUDIO_EXT_SET,
    decode_audio_to_float32_mono,
    probe_audio_bytes_info,
)
from turboctc.preprocessing.text import normalize_indonesian_text

_ANNOTATION_ONLY_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
_MULTI_SPACE_RE = re.compile(r"\s+")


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
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0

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
            seen_sec += dur
            yielded += 1
            if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
                return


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


def _is_dataset_script_unsupported_error(exc: BaseException) -> bool:
    return "dataset scripts are no longer supported" in str(exc).lower()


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
        cfg_matches = [
            f for f in parquets
            if f"/{cfg_lower}/" in f"/{f.lower()}"
        ]
        if not cfg_matches and cfg_lower != "default":
            cfg_matches = [f for f in parquets if "/default/" in f"/{f.lower()}"]
        if cfg_matches:
            parquets = cfg_matches

    aliases = _split_name_aliases(split)
    split_matches = [
        f for f in parquets
        if any(
            f"/{alias}/" in f"/{f.lower()}"
            or os.path.basename(f.lower()).startswith(f"{alias}-")
            or os.path.basename(f.lower()).startswith(f"{alias}.")
            for alias in aliases
        )
    ]
    return sorted(split_matches) if split_matches else []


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
            urls = [
                hf_hub_url(repo_id, path, repo_type="dataset", revision=rev)
                for path in matched
            ]
            return load_dataset("parquet", data_files={"train": urls}, split="train", streaming=streaming)

    raise RuntimeError(
        f"Dataset `{repo_id}` (config={cfg_clean!r}, split={split!r}) relies on a Python loading script "
        f"that `datasets>=4.0` no longer supports and has no matching Parquet files on `main` or "
        f"`refs/convert/parquet`. Install `datasets<4.0.0` (e.g., `pip install 'datasets<4.0.0'`) to load it."
    )


def _iter_yodas_direct_rows(repo_id: str, cfg_name: str) -> Iterator[Dict[str, Any]]:
    """Stream `espnet/yodas` `data/{cfg}/text/*.txt` + `audio/*.tar.gz` directly without `yodas.py`."""
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

    api = HfApi()
    repo_files = api.list_repo_files(repo_id, repo_type="dataset")
    text_prefix = f"data/{cfg_name}/text/"
    audio_prefix = f"data/{cfg_name}/audio/"

    text_by_shard = {
        f[len(text_prefix):-4]: f
        for f in repo_files
        if f.startswith(text_prefix) and f.endswith(".txt")
    }
    audio_by_shard = {
        f[len(audio_prefix):-7]: f
        for f in repo_files
        if f.startswith(audio_prefix) and f.endswith(".tar.gz")
    }
    shard_keys = sorted(set(text_by_shard) & set(audio_by_shard))
    if not shard_keys:
        raise FileNotFoundError(
            f"No matching `{text_prefix}*.txt` and `{audio_prefix}*.tar.gz` shards found in `{repo_id}`."
        )

    for shard_key in shard_keys:
        local_txt = hf_hub_download(repo_id, text_by_shard[shard_key], repo_type="dataset")
        utt2text: Dict[str, str] = {}
        with open(local_txt, "r", encoding="utf-8") as tf:
            for line in tf:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    utt2text[parts[0]] = parts[1]
        if not utt2text:
            continue

        tar_url = hf_hub_url(repo_id, audio_by_shard[shard_key], repo_type="dataset")
        with open_tar_stream(tar_url) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                utt_id = os.path.splitext(os.path.basename(member.name))[0]
                text = utt2text.get(utt_id)
                if not text:
                    continue
                fobj = archive.extractfile(member)
                if fobj is None:
                    continue
                yield {
                    "id": utt_id,
                    "utt_id": utt_id,
                    "text": text,
                    "audio": {"bytes": fobj.read(), "path": member.name},
                }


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

    try:
        ds = load_dataset(repo_id, config_name, split=split, streaming=streaming)
    except RuntimeError as exc:
        if not _is_dataset_script_unsupported_error(exc):
            raise
        ds = _load_hf_parquet_fallback(repo_id, config_name, split=split, streaming=streaming)
    ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)

    for idx, row in enumerate(ds):
        if num_slices > 1 and (idx % num_slices) != slice_idx:
            continue
        text = str(row.get("sentence") or row.get("text") or "").strip()
        if not text or not _votes_pass(row, min_up_votes, max_down_votes):
            continue

        audio_info = extract_hf_audio(row)
        if audio_info is None:
            continue

        raw_path = str(audio_info.get("path") or row.get("path") or "")
        stem = os.path.splitext(os.path.basename(raw_path))[0] if raw_path else f"hf_{idx}"
        sample = build_sample_from_extracted_audio(f"cv_{stem}", "common_voice_id", text, audio_info)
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
        try:
            ds = load_dataset(repo_id, cfg_name, split=split, streaming=streaming, trust_remote_code=True)
            ds = cast_hf_audio_column(ds, decode=True, sampling_rate=16000)
        except RuntimeError as exc:
            if not _is_dataset_script_unsupported_error(exc):
                raise
            ds = _iter_yodas_direct_rows(repo_id, cfg_name)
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
            sample = build_sample_from_extracted_audio(
                utt_id.replace("/", "_"), f"yodas_{cfg_name}", text, audio_info
            )
            yield sample
            seen_sec += float(sample["duration"])
            yielded += 1
            if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
                return


_DEFAULT_HF_TEXT_COLUMNS = (
    "raw_transcription",
    "sentence",
    "text",
    "transcription",
    "transcript",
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
    from datasets import Audio, load_dataset

    if not repo_id or not str(repo_id).strip():
        raise ValueError("`repo_id` must be a non-empty Hugging Face dataset repository ID.")

    load_kwargs: Dict[str, Any] = {"split": split, "streaming": streaming}
    if trust_remote_code:
        load_kwargs["trust_remote_code"] = True

    cfg_clean = config_name.strip() if isinstance(config_name, str) and config_name.strip() else None
    try:
        if cfg_clean is not None:
            ds = load_dataset(repo_id, cfg_clean, **load_kwargs)
        else:
            ds = load_dataset(repo_id, **load_kwargs)
    except RuntimeError as exc:
        if not _is_dataset_script_unsupported_error(exc):
            raise
        ds = _load_hf_parquet_fallback(repo_id, cfg_clean, split=split, streaming=streaming)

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

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    seen_sec = 0.0
    yielded = 0
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)

    for idx, row in enumerate(ds):
        if num_slices > 1 and (idx % num_slices) != slice_idx:
            continue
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
        sample = build_sample_from_extracted_audio(utt_id, resolved_dataset, text, audio_info)
        yield sample
        seen_sec += float(sample["duration"])
        yielded += 1
        if seen_sec >= max_sec or (max_samples is not None and yielded >= max_samples):
            return
