"""Shared helpers for speech corpus source iterators."""

import json
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from turboctc.data.streaming import open_tar_stream
from turboctc.preprocessing.audio import AUDIO_EXT_SET

MULTI_SPACE_RE = re.compile(r"\s+")


def sanitize_dataset_tag(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_").lower()
    return cleaned or "hf_asr"


def resolve_repo_dataset_name(repo_id: str, cfg_clean: Optional[str]) -> str:
    base = repo_id.rstrip("/").split("/")[-1]
    tag = f"{base}_{cfg_clean}" if cfg_clean and cfg_clean.lower() != "default" else base
    return sanitize_dataset_tag(tag)


def normalize_archive_relpath(path: str) -> str:
    cleaned = str(path or "").replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def limit_samples(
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


def iter_hf_sliced(
    ds: Iterable[Dict[str, Any]],
    hf_slice: Optional[Tuple[int, int]],
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield `(idx, row)` pairs matching `hf_slice = (slice_idx, num_slices)`."""
    slice_idx, num_slices = hf_slice if hf_slice is not None else (0, 1)
    for idx, row in enumerate(ds):
        if num_slices > 1 and (idx % num_slices) != slice_idx:
            continue
        yield idx, row


def iter_tar_shard_entries(shard_uri: str) -> Iterator[Tuple[str, str, bytes, Dict[str, Any]]]:
    """Yield `(stem, audio_ext, raw_audio_bytes, metadata_dict)` pairs from a WebDataset tar shard."""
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

            files = grouped.pop(stem)
            meta = (
                json.loads(files[".json"].decode("utf-8"))
                if meta_ext == ".json"
                else {"text": files[".txt"].decode("utf-8")}
            )
            yield stem, audio_ext, files[audio_ext], meta


class ResumableSampleIterator:
    """Lazy sample iterator supporting `skip_initial()` and duration/count caps."""

    def __init__(self, max_hours: Optional[float] = None, max_samples: Optional[int] = None) -> None:
        self.max_hours = max_hours
        self.max_samples = max_samples
        self._skip_remaining = 0
        self._iter: Optional[Iterator[Dict[str, Any]]] = None

    def skip_initial(self, count: int) -> None:
        """Skip `count` initial output samples before decoding/fetching audio bytes."""
        self._skip_remaining = max(0, int(count))

    def _generate(self) -> Iterator[Dict[str, Any]]:
        raise NotImplementedError

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._iter is None:
            self._iter = limit_samples(
                self._generate(), max_hours=self.max_hours, max_samples=self.max_samples
            )
        return next(self._iter)


def _match_parquet_files(files: Sequence[str], cfg_clean: Optional[str], split: str) -> List[str]:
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
    s = split.strip().lower()
    aliases = ("validation", "val", "dev") if s in ("val", "dev", "validation") else (s,)
    return sorted(
        f
        for f in parquets
        if any(
            f"/{a}/" in f"/{f.lower()}"
            or os.path.basename(f.lower()).startswith((f"{a}-", f"{a}."))
            for a in aliases
        )
    )


def _load_hf_parquet_fallback(
    repo_id: str, cfg_clean: Optional[str], split: str, streaming: bool
) -> Any:
    """Fall back to Parquet files on `main` or `refs/convert/parquet` when `datasets>=4` rejects `.py` scripts."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi()
    candidates = [("main", api.list_repo_files(repo_id, repo_type="dataset"))]
    try:
        candidates.append(
            ("refs/convert/parquet", api.list_repo_files(repo_id, repo_type="dataset", revision="refs/convert/parquet"))
        )
    except Exception:
        pass

    for rev, repo_files in candidates:
        matched = _match_parquet_files(repo_files, cfg_clean=cfg_clean, split=split)
        if matched:
            urls = [hf_hub_url(repo_id, path, repo_type="dataset", revision=rev) for path in matched]
            return load_dataset("parquet", data_files={"train": urls}, split="train", streaming=streaming)

    raise RuntimeError(
        f"Dataset `{repo_id}` (config={cfg_clean!r}, split={split!r}) relies on a Python loading script "
        "that `datasets>=4.0` no longer supports and has no matching Parquet files on `main` or "
        "`refs/convert/parquet`. Install `datasets<4.0.0` (e.g., `pip install 'datasets<4.0.0'`) to load it."
    )


def load_hf_dataset(
    repo_id: str,
    config_name: Optional[str],
    split: str,
    streaming: bool,
    trust_remote_code: bool = False,
) -> Any:
    from datasets import load_dataset

    kwargs: Dict[str, Any] = {"split": split, "streaming": streaming}
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    try:
        return load_dataset(repo_id, config_name, **kwargs) if config_name is not None else load_dataset(repo_id, **kwargs)
    except RuntimeError as exc:
        if "dataset scripts are no longer supported" not in str(exc).lower():
            raise
        return _load_hf_parquet_fallback(repo_id, config_name, split=split, streaming=streaming)
