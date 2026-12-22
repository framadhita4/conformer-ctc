"""Streaming iterator over paired `.jsonl` + `.tar.gz` shards in `LEMAS-Project/LEMAS-Dataset-train`."""

import json
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import warnings

from turboctc.data.streaming import _STREAM_READ_ERRORS, iter_stream_lines, open_binary_stream, open_tar_stream
from turboctc.prepare.sources.common import (
    ResumableSampleIterator,
    normalize_archive_relpath,
    sanitize_dataset_tag,
)
from turboctc.preprocessing.audio import AUDIO_EXT_SET

DEFAULT_LEMAS_REPO = "LEMAS-Project/LEMAS-Dataset-train"


def _match_lemas_shard_pairs(
    repo_files: Sequence[str], split: str = "train", config_name: str = "id"
) -> List[Tuple[str, str]]:
    """Pair `<stem>.jsonl` and `<stem>.tar.gz`/`.tgz`/`.tar` files under `<split>/<config_name>/`."""
    prefix = f"{split.strip('/')}/{config_name.strip('/')}/".lower()
    jsonl_by_stem: Dict[str, str] = {}
    tar_by_stem: Dict[str, str] = {}

    for rel in repo_files:
        low = normalize_archive_relpath(rel).lower()
        if not low.startswith(prefix):
            continue
        if low.endswith(".jsonl"):
            jsonl_by_stem[low[:-6]] = rel
            continue
        for ext in (".tar.gz", ".tgz", ".tar"):
            if low.endswith(ext):
                stem = low[: -len(ext)]
                if stem not in tar_by_stem or ext == ".tar.gz":
                    tar_by_stem[stem] = rel
                break

    return [(jsonl_by_stem[s], tar_by_stem[s]) for s in sorted(set(jsonl_by_stem) & set(tar_by_stem))]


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
            audio_rel = normalize_archive_relpath(str(obj.get("audio") or ""))
            text = str(obj.get("txt") or obj.get("text") or "").strip()
            if not audio_rel or not text:
                continue
            meta_by_path[audio_rel] = obj
            base = os.path.basename(audio_rel)
            meta_by_name[base] = None if base in meta_by_name else obj
    return meta_by_path, meta_by_name


def _parse_positive_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    try:
        val = float(raw)
        return val if val > 0.0 else None
    except (TypeError, ValueError):
        return None


class _LemasHfIterator(ResumableSampleIterator):
    """Streaming iterator over paired `.jsonl` + `.tar.gz` shards in `LEMAS-Project/LEMAS-Dataset-train`."""

    def __init__(
        self,
        repo_id: str = DEFAULT_LEMAS_REPO,
        config_name: str = "id",
        split: str = "train",
        dataset_name: Optional[str] = None,
        max_hours: Optional[float] = None,
        max_samples: Optional[int] = None,
        hf_slice: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__(max_hours=max_hours, max_samples=max_samples)
        self.repo_id = repo_id
        self.config_name = config_name.strip() or "id"
        self.split = split.strip() or "train"
        self.dataset_name = (
            dataset_name.strip()
            if isinstance(dataset_name, str) and dataset_name.strip()
            else sanitize_dataset_tag(f"lemas_{self.config_name}")
        )
        self.hf_slice = hf_slice

    def _iter_shard_pair(
        self, jsonl_rel: str, tar_rel: str, prefix: str
    ) -> Iterator[Dict[str, Any]]:
        from huggingface_hub import hf_hub_url

        try:
            meta_by_path, meta_by_name = _load_lemas_shard_metadata(
                hf_hub_url(self.repo_id, jsonl_rel, repo_type="dataset")
            )
        except _STREAM_READ_ERRORS as exc:
            warnings.warn(f"Skipping LEMAS metadata shard '{jsonl_rel}': {exc}", RuntimeWarning, stacklevel=2)
            return
        if not meta_by_path:
            return

        tar_url = hf_hub_url(self.repo_id, tar_rel, repo_type="dataset")
        try:
            with open_tar_stream(tar_url) as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    norm_name = normalize_archive_relpath(member.name)
                    meta = meta_by_path.get(norm_name) or meta_by_name.get(os.path.basename(norm_name))
                    ext = os.path.splitext(norm_name)[1].lower()
                    if meta is None or ext not in AUDIO_EXT_SET:
                        continue
                    if self._skip_remaining > 0:
                        self._skip_remaining -= 1
                        continue
                    fobj = tf.extractfile(member)
                    raw_audio = fobj.read() if fobj is not None else b""
                    if not raw_audio:
                        continue
                    raw_key = str(meta.get("key") or os.path.splitext(os.path.basename(norm_name))[0]).strip().replace("/", "_")
                    yield {
                        "id": raw_key if raw_key.startswith(f"{prefix}_") else f"{prefix}_{raw_key}",
                        "dataset": self.dataset_name,
                        "text": str(meta.get("txt") or meta.get("text") or "").strip(),
                        "duration": _parse_positive_float(meta.get("dur")),
                        "audio_bytes": raw_audio,
                        "audio_ext": ext.lstrip("."),
                    }
        except _STREAM_READ_ERRORS as exc:
            warnings.warn(f"Interrupted while streaming LEMAS tar shard '{tar_rel}': {exc}", RuntimeWarning, stacklevel=2)

    def _generate(self) -> Iterator[Dict[str, Any]]:
        from huggingface_hub import HfApi

        pairs = _match_lemas_shard_pairs(
            HfApi().list_repo_files(self.repo_id, repo_type="dataset"),
            split=self.split,
            config_name=self.config_name,
        )
        if not pairs:
            raise FileNotFoundError(
                f"No paired .jsonl/.tar.gz shards found in '{self.repo_id}' under '{self.split}/{self.config_name}/'."
            )
        slice_idx, num_slices = self.hf_slice if self.hf_slice is not None else (0, 1)
        prefix = sanitize_dataset_tag(self.dataset_name)
        for idx, (jsonl_rel, tar_rel) in enumerate(pairs):
            if num_slices <= 1 or (idx % num_slices) == slice_idx:
                yield from self._iter_shard_pair(jsonl_rel, tar_rel, prefix)


def iter_lemas_hf(
    repo_id: str = DEFAULT_LEMAS_REPO,
    config_name: str = "id",
    split: str = "train",
    dataset_name: Optional[str] = None,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream paired `.jsonl` + `.tar.gz` utterances for a language subset (e.g. `id`) from LEMAS on Hugging Face."""
    return _LemasHfIterator(
        repo_id=repo_id, config_name=config_name, split=split, dataset_name=dataset_name,
        max_hours=max_hours, max_samples=max_samples, hf_slice=hf_slice,
    )
