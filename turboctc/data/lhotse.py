"""Lhotse lazy CutSet/Shar loading, DynamicBucketingSampler, and PyTorch Dataset."""

import glob
import gzip
import hashlib
import http.client
import inspect
import io
import itertools
import json
import math
import os
import posixpath
import random
import shlex
import shutil
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed, wait as futures_wait
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from turboctc.augmentation.waveform import RobustDistortionPipeline, add_background_noise
from turboctc.data.collate import collate_ctc_batch, collate_robust_pair_batch
from turboctc.data.teacher_store import TeacherTopKStore
from turboctc.preprocessing.text import is_ctc_length_valid, normalize_text_for_mode


def is_lhotse_available() -> bool:
    """Return True if the `lhotse` package is installed and importable."""
    try:
        import lhotse  # noqa: F401

        return True
    except ImportError:
        return False


def _require_lhotse():
    try:
        import lhotse
        from lhotse.dataset import DynamicBucketingSampler

        return lhotse, DynamicBucketingSampler
    except ImportError as exc:
        raise ImportError(
            "Lhotse is required for the Lhotse data pipeline. "
            "Install it with `pip install lhotse`."
        ) from exc


def _resolve_manifest_paths(spec: str) -> List[str]:
    """Expand comma-separated paths or glob patterns to matching local manifest files."""
    paths: List[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        matched = sorted(glob.glob(part))
        if matched:
            paths.extend(matched)
        elif os.path.exists(part):
            paths.append(part)
    return paths


_HF_SHAR_INDEX_FILENAME = "shar_index.json"


def is_hf_shar_uri(spec: Optional[str]) -> bool:
    """Return True when `spec` uses the `hf://owner/repo[/subdir]` URI scheme."""
    return bool(spec and str(spec).strip().startswith("hf://"))


def parse_hf_shar_uri(uri: str) -> Tuple[str, str, str]:
    """Parse `hf://owner/repo[@revision][/subdir]` into `(repo_id, subdir, revision)`."""
    raw = str(uri).strip()
    if not raw.startswith("hf://"):
        raise ValueError(f"Expected hf:// URI, got: {uri}")
    body = raw[len("hf://") :].strip("/")
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            f"Invalid Hugging Face Shar URI `{uri}`; expected `hf://owner/repo[/subdir]`."
        )
    owner = parts[0]
    repo_part = parts[1]
    if "@" in repo_part:
        repo_name, revision = repo_part.split("@", 1)
    else:
        repo_name, revision = repo_part, "main"
    if not owner or not repo_name:
        raise ValueError(f"Invalid Hugging Face repository in URI: {uri}")
    subdir = "/".join(parts[2:])
    return f"{owner}/{repo_name}", subdir, (revision or "main")


def _extract_shar_shard_key(filename: str, kind: str) -> Optional[str]:
    base = posixpath.basename(filename)
    if kind == "cuts":
        if base.startswith("cuts.") and ".jsonl" in base:
            return base[len("cuts.") :].split(".jsonl", 1)[0]
        return None
    if kind == "recording":
        if base.startswith("recording.") and base.endswith(".tar"):
            return base[len("recording.") : -len(".tar")]
        return None
    raise ValueError(f"Unknown Shar field kind: {kind}")


def _pair_shar_filenames(
    cuts_files: Sequence[str],
    recording_files: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Align Lhotse Shar `cuts.*` and `recording.*` files by shard key, dropping incomplete tails."""
    cuts_by_key: Dict[str, str] = {}
    rec_by_key: Dict[str, str] = {}
    for p in sorted(cuts_files):
        key = _extract_shar_shard_key(p, "cuts")
        if key is not None:
            cuts_by_key[key] = p
    for p in sorted(recording_files):
        key = _extract_shar_shard_key(p, "recording")
        if key is not None:
            rec_by_key[key] = p

    shared_keys = sorted(set(cuts_by_key) & set(rec_by_key))
    if shared_keys:
        return [cuts_by_key[k] for k in shared_keys], [rec_by_key[k] for k in shared_keys]

    sorted_cuts = sorted(cuts_files)
    sorted_rec = sorted(recording_files)
    if sorted_cuts and len(sorted_cuts) == len(sorted_rec):
        return sorted_cuts, sorted_rec
    return [], []


def _try_read_hf_json_file(
    repo_id: str,
    rel_path: str,
    revision: str,
    hf_hub_download_fn: Callable[..., str],
) -> Optional[Dict[str, Any]]:
    try:
        local_path = hf_hub_download_fn(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            revision=revision,
        )
    except Exception:
        return None
    try:
        with open(local_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _build_hf_file_source(
    repo_id: str,
    rel_path: str,
    revision: str,
    needs_auth: bool,
    hf_hub_url_fn: Callable[..., str],
) -> str:
    del needs_auth  # Auth & cross-host redirect safety are handled inside --stream-hf-url.
    url = hf_hub_url_fn(
        repo_id=repo_id,
        filename=rel_path,
        repo_type="dataset",
        revision=revision,
    )
    if not (isinstance(url, str) and (url.startswith("http://") or url.startswith("https://"))):
        return url
    # Keep --stream-hf-url <url> last so Lhotse's Path(source).suffixes still detects .tar / .gz.
    return (
        f"pipe:{shlex.quote(sys.executable)} -m turboctc.data.lhotse "
        f"--hf-repo {shlex.quote(repo_id)} "
        f"--hf-file {shlex.quote(rel_path)} "
        f"--hf-revision {shlex.quote(revision or 'main')} "
        f"--stream-hf-url {shlex.quote(url)}"
    )


def _merge_hf_index_metas(
    metas: Sequence[Dict[str, Any]],
    expected_cut_basenames: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Combine one or more `shar_index*.json` payloads if they cover every paired shard."""
    if not metas:
        return None
    covered_cuts: set = set()
    total_cuts = 0
    total_sec = 0.0
    for meta in metas:
        if "kept_cuts" not in meta:
            return None
        total_cuts += int(meta["kept_cuts"])
        if "kept_sec" in meta:
            total_sec += float(meta["kept_sec"])
        elif "kept_hours" in meta:
            total_sec += float(meta["kept_hours"]) * 3600.0
        else:
            return None
        for name in meta.get("cuts") or []:
            covered_cuts.add(posixpath.basename(str(name)))
    if expected_cut_basenames and covered_cuts != set(expected_cut_basenames):
        return None
    return {
        "kept_cuts": total_cuts,
        "kept_sec": total_sec,
        "kept_hours": total_sec / 3600.0,
    }


def resolve_hf_shar_fields(uri: str) -> Tuple[Dict[str, List[str]], Optional[Dict[str, Any]]]:
    """Resolve `hf://owner/repo[/subdir]` into `CutSet.from_shar(fields=...)` sources and optional index metadata."""
    _suppress_hf_hub_output()
    try:
        import huggingface_hub as hf_hub
    except ImportError as exc:
        raise ImportError(
            "`huggingface_hub` is required to stream Lhotse Shar shards from `hf://` URIs."
        ) from exc
    _suppress_hf_hub_output(hf_hub)

    repo_id, subdir, revision = parse_hf_shar_uri(uri)
    api = hf_hub.HfApi()
    needs_auth = False
    try:
        info = api.dataset_info(repo_id=repo_id, revision=revision)
        has_token = bool(getattr(hf_hub, "get_token", lambda: None)())
        needs_auth = bool(
            (getattr(info, "private", False) or getattr(info, "gated", False)) and has_token
        )
    except Exception:
        needs_auth = False

    scoped_cuts: List[str] = []
    scoped_recs: List[str] = []
    scoped_indices: List[str] = []
    try:
        all_files = list(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision))
    except Exception:
        all_files = []

    for rel in all_files:
        if posixpath.dirname(rel) != subdir:
            continue
        base = posixpath.basename(rel)
        if _extract_shar_shard_key(rel, "cuts") is not None:
            scoped_cuts.append(rel)
        elif _extract_shar_shard_key(rel, "recording") is not None:
            scoped_recs.append(rel)
        elif base == _HF_SHAR_INDEX_FILENAME or (base.startswith("shar_index.") and base.endswith(".json")):
            scoped_indices.append(rel)

    cut_rels, rec_rels = _pair_shar_filenames(scoped_cuts, scoped_recs)
    index_meta: Optional[Dict[str, Any]] = None

    if cut_rels and rec_rels:
        if scoped_indices:
            loaded_metas = [
                m
                for rel in sorted(scoped_indices)
                if (m := _try_read_hf_json_file(repo_id, rel, revision, hf_hub.hf_hub_download)) is not None
            ]
            index_meta = _merge_hf_index_metas(
                loaded_metas,
                [posixpath.basename(p) for p in cut_rels],
            )
    else:
        default_idx_rel = posixpath.join(subdir, _HF_SHAR_INDEX_FILENAME) if subdir else _HF_SHAR_INDEX_FILENAME
        fallback_meta = _try_read_hf_json_file(
            repo_id=repo_id,
            rel_path=default_idx_rel,
            revision=revision,
            hf_hub_download_fn=hf_hub.hf_hub_download,
        )
        if fallback_meta is not None:
            raw_cuts = fallback_meta.get("cuts") or []
            raw_recs = fallback_meta.get("recording") or []
            if isinstance(raw_cuts, list) and isinstance(raw_recs, list) and raw_cuts and len(raw_cuts) == len(raw_recs):
                cut_rels = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_cuts
                ]
                rec_rels = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_recs
                ]
                index_meta = fallback_meta

    if not cut_rels or not rec_rels:
        raise FileNotFoundError(
            f"No paired Lhotse Shar `cuts.*.jsonl*` and `recording.*.tar` files found at: {uri}"
        )

    cut_sources = [
        _build_hf_file_source(repo_id, rel, revision, needs_auth, hf_hub.hf_hub_url)
        for rel in cut_rels
    ]
    rec_sources = [
        _build_hf_file_source(repo_id, rel, revision, needs_auth, hf_hub.hf_hub_url)
        for rel in rec_rels
    ]
    return {"cuts": cut_sources, "recording": rec_sources}, index_meta


def _list_hf_subdir_files(
    api: Any,
    repo_id: str,
    subdir: str,
    revision: Optional[str],
) -> List[str]:
    """List files in a single HF repo subdirectory, falling back to full repo listing."""
    if hasattr(api, "list_repo_tree"):
        try:
            items = api.list_repo_tree(
                repo_id=repo_id,
                path_in_repo=subdir or None,
                repo_type="dataset",
                revision=revision,
            )
            return [str(getattr(item, "path", item)) for item in items]
        except Exception:
            pass
    try:
        return list(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision))
    except Exception:
        return []


def download_hf_shar_cuts_only(
    uri: str,
    dest_dir: str,
    max_workers: int = 8,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Download only `cuts.*.jsonl*` metadata from an `hf://` Shar URI without fetching audio `.tar`s."""
    try:
        import huggingface_hub as hf_hub
    except ImportError as exc:
        raise ImportError(
            "`huggingface_hub` is required to download Lhotse Shar cuts from `hf://` URIs."
        ) from exc

    repo_id, subdir, revision = parse_hf_shar_uri(uri)
    api = hf_hub.HfApi()
    scope_label = f"{repo_id}/{subdir}" if subdir else repo_id
    print(f"[HF Shar] Listing files in {scope_label}...", flush=True)
    all_files = _list_hf_subdir_files(api, repo_id, subdir, revision)

    scoped_cuts = sorted(
        rel
        for rel in all_files
        if posixpath.dirname(rel) == subdir and _extract_shar_shard_key(rel, "cuts") is not None
    )
    scoped_recs = sorted(
        rel
        for rel in all_files
        if posixpath.dirname(rel) == subdir and _extract_shar_shard_key(rel, "recording") is not None
    )

    if not scoped_cuts:
        default_idx_rel = posixpath.join(subdir, _HF_SHAR_INDEX_FILENAME) if subdir else _HF_SHAR_INDEX_FILENAME
        print(f"[HF Shar] Checking fallback index {default_idx_rel}...", flush=True)
        fallback_meta = _try_read_hf_json_file(
            repo_id=repo_id,
            rel_path=default_idx_rel,
            revision=revision,
            hf_hub_download_fn=hf_hub.hf_hub_download,
        )
        if fallback_meta is not None:
            raw_cuts = fallback_meta.get("cuts") or []
            raw_recs = fallback_meta.get("recording") or []
            if isinstance(raw_cuts, list) and raw_cuts:
                scoped_cuts = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_cuts
                ]
            if isinstance(raw_recs, list) and raw_recs:
                scoped_recs = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_recs
                ]

    if not scoped_cuts:
        raise FileNotFoundError(f"No Lhotse Shar `cuts.*.jsonl*` files found at: {uri}")

    os.makedirs(dest_dir, exist_ok=True)
    total = len(scoped_cuts)
    workers = max(1, min(int(max_workers), total))
    print(
        f"[HF Shar] Found {total} cut manifest(s) in {scope_label}; "
        f"downloading with {workers} worker(s)...",
        flush=True,
    )

    def _download_one(idx_and_rel: Tuple[int, str]) -> Tuple[int, str, str]:
        idx, rel = idx_and_rel
        local_cached = hf_hub.hf_hub_download(
            repo_id=repo_id,
            filename=rel,
            repo_type="dataset",
            revision=revision,
        )
        out_path = os.path.join(dest_dir, posixpath.basename(rel))
        return idx, local_cached, out_path

    ordered_pairs: List[Optional[Tuple[str, str]]] = [None] * total
    if workers == 1:
        for i, rel in enumerate(scoped_cuts):
            _, local_cached, out_path = _download_one((i, rel))
            ordered_pairs[i] = (local_cached, out_path)
    else:
        t_dl = time.monotonic()
        last_log = t_dl
        done = 0
        log_step = max(1, total // 10)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_one, (i, rel)) for i, rel in enumerate(scoped_cuts)]
            for fut in as_completed(futures):
                idx, local_cached, out_path = fut.result()
                ordered_pairs[idx] = (local_cached, out_path)
                done += 1
                now = time.monotonic()
                if done == total or done % log_step == 0 or (now - last_log) >= 5.0:
                    print(
                        f"[HF Shar] Downloaded {done}/{total} cut manifest(s) ({now - t_dl:.1f}s)",
                        flush=True,
                    )
                    last_log = now

    manifest_pairs = [pair for pair in ordered_pairs if pair is not None]
    rec_names = [posixpath.basename(r) for r in scoped_recs]
    return manifest_pairs, rec_names


def _resolve_shar_dirs(spec: str) -> List[str]:
    """Expand comma-separated local paths/globs or `hf://` URIs to Lhotse Shar locations."""
    dirs: List[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if is_hf_shar_uri(part):
            dirs.append(part.rstrip("/"))
            continue
        matched = sorted(p for p in glob.glob(part) if os.path.isdir(p))
        if matched:
            dirs.extend(matched)
        elif os.path.isdir(part):
            dirs.append(part)
    return dirs


def _parse_corpus_weights(
    weights_spec: Optional[Union[str, Sequence[float]]],
    num_corpora: int,
) -> Optional[List[float]]:
    if weights_spec is None:
        return None
    if isinstance(weights_spec, str):
        parts = [float(p.strip()) for p in weights_spec.split(",") if p.strip()]
    else:
        parts = [float(p) for p in weights_spec]
    if not parts:
        return None
    if len(parts) != num_corpora:
        raise ValueError(
            f"Expected {num_corpora} corpus weights, got {len(parts)}: {parts}"
        )
    if any(w <= 0.0 for w in parts):
        raise ValueError(f"All corpus weights must be > 0, got {parts}")
    return parts


def inspect_shar_stats(shar_dir: str) -> Tuple[int, float]:
    """Count cuts and total audio seconds in a local or `hf://` Lhotse Shar location without reading `.tar` audio."""
    lhotse, _ = _require_lhotse()
    if is_hf_shar_uri(shar_dir):
        fields, index_meta = resolve_hf_shar_fields(shar_dir)
        if index_meta is not None and "kept_cuts" in index_meta:
            kept_cuts = int(index_meta["kept_cuts"])
            if "kept_sec" in index_meta:
                return kept_cuts, float(index_meta["kept_sec"])
            if "kept_hours" in index_meta:
                return kept_cuts, float(index_meta["kept_hours"]) * 3600.0
        shar_cuts = fields["cuts"]
    else:
        shar_cuts = sorted(glob.glob(os.path.join(shar_dir, "cuts*.jsonl*")))
        if not shar_cuts:
            raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {shar_dir}")
    count = 0
    total_sec = 0.0
    for manifest_file in shar_cuts:
        for cut in lhotse.CutSet.from_jsonl_lazy(manifest_file):
            count += 1
            total_sec += float(getattr(cut, "duration", 0.0) or 0.0)
    return count, total_sec


def inspect_cutset_stats(cuts_path: str) -> Tuple[int, float]:
    """Count cuts and total audio seconds in a Lhotse CutSet manifest."""
    lhotse, _ = _require_lhotse()
    count = 0
    total_sec = 0.0
    for cut in lhotse.CutSet.from_jsonl_lazy(cuts_path):
        count += 1
        total_sec += float(getattr(cut, "duration", 0.0) or 0.0)
    return count, total_sec


def _build_balanced_muxed_cuts(
    cut_sets: Sequence[Any],
    counts: Sequence[int],
    durations_sec: Sequence[float],
    balance_alpha: Optional[float] = 0.8,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    seed: Union[int, str] = 42,
):
    """Temperature-balance multiple lazy CutSets via proportional repeat + `CutSet.mux`."""
    lhotse, _ = _require_lhotse()
    n_corpora = len(cut_sets)
    explicit_w = _parse_corpus_weights(corpus_weights, n_corpora)
    if explicit_w is not None:
        raw_w = explicit_w
    elif balance_alpha is not None:
        raw_w = [max(d, 1e-6) ** float(balance_alpha) for d in durations_sec]
    else:
        raw_w = [1.0 for _ in range(n_corpora)]

    total_w = sum(raw_w)
    probs = [w / total_w for w in raw_w]
    rates = [probs[i] / max(1, counts[i]) for i in range(n_corpora)]
    min_rate = min(rates)

    prepared = []
    for cs, cnt, rate in zip(cut_sets, counts, rates):
        rep = max(1, int(round(rate / max(min_rate, 1e-12)))) if cnt > 0 else 1
        prepared.append(cs.repeat(times=rep, preserve_id=True) if rep > 1 else cs)

    return lhotse.CutSet.mux(*prepared, weights=probs, stop_early=False, seed=seed)


def _extract_cut_text(cut: Any) -> str:
    """Extract concatenated supervision text from a Lhotse Cut."""
    sups = getattr(cut, "supervisions", None) or []
    parts = [str(s.text).strip() for s in sups if getattr(s, "text", None)]
    return " ".join(p for p in parts if p)


def _extract_cut_utt_id(cut: Any) -> str:
    """Resolve utterance ID from cut.id or its first supervision ID."""
    cid = str(getattr(cut, "id", "") or "")
    if cid:
        return cid
    sups = getattr(cut, "supervisions", None) or []
    if sups and getattr(sups[0], "id", None):
        return str(sups[0].id)
    return ""


def _supports_indexed_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        return "indexed" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _has_local_cutset_index(path: str) -> bool:
    return any(os.path.exists(f"{path}{suffix}") for suffix in (".idx", ".gzidx"))


def _has_local_shar_index(shar_dir: str) -> bool:
    return bool(
        glob.glob(os.path.join(shar_dir, "*.idx"))
        or glob.glob(os.path.join(shar_dir, "*.gzidx"))
        or glob.glob(os.path.join(shar_dir, "*.idxpack"))
    )


def _load_cutset_lazy_single(path: str):
    lhotse, _ = _require_lhotse()
    if _supports_indexed_kwarg(lhotse.CutSet.from_file) and _has_local_cutset_index(path):
        try:
            return lhotse.CutSet.from_file(path, indexed=True)
        except Exception:
            pass
    return lhotse.CutSet.from_jsonl_lazy(path)


def _open_single_hf_shar_source(
    location: str,
    *,
    split_for_dataloading: bool,
    shuffle_shards: bool,
    stateful_shuffle: bool,
    seed: Union[int, str],
    slice_length: Optional[int],
    cuts_only: bool,
):
    """Open an `hf://` Lhotse Shar location with background next-shard prefetching when enabled."""
    lhotse, _ = _require_lhotse()
    CutSet = lhotse.CutSet
    resolved_fields, _ = resolve_hf_shar_fields(location)
    if cuts_only:
        return CutSet.from_shar(
            fields={"cuts": resolved_fields["cuts"]},
            split_for_dataloading=split_for_dataloading,
            shuffle_shards=shuffle_shards,
            stateful_shuffle=stateful_shuffle,
            seed=seed,
            slice_length=slice_length,
        )
    if (
        not split_for_dataloading
        and slice_length is None
        and len(resolved_fields["cuts"]) > 1
        and _get_hf_shar_prefetch_ahead() > 0
    ):
        return CutSet(
            _PrefetchingHFSharCutSet(
                cut_sources=resolved_fields["cuts"],
                rec_sources=resolved_fields["recording"],
                shuffle_shards=shuffle_shards,
                stateful_shuffle=stateful_shuffle,
                seed=seed,
                slice_length=slice_length,
            )
        )
    return CutSet.from_shar(
        fields=resolved_fields,
        split_for_dataloading=split_for_dataloading,
        shuffle_shards=shuffle_shards,
        stateful_shuffle=stateful_shuffle,
        seed=seed,
        slice_length=slice_length,
    )


def load_lhotse_cuts(
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    shar_fields: Optional[Dict[str, Sequence[str]]] = None,
    split_for_dataloading: bool = False,
    shuffle_shards: bool = False,
    stateful_shuffle: bool = True,
    seed: Union[int, str] = 42,
    slice_length: Optional[int] = None,
    trim_to_supervisions: bool = False,
    balance_alpha: Optional[float] = None,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    balance_corpora: bool = True,
    cuts_only: bool = False,
):
    """Load a Lhotse `CutSet` lazily from Shar shards (single or comma-separated), CutSet JSONL(.gz), or Recording+Supervision manifests."""
    lhotse, _ = _require_lhotse()
    CutSet = lhotse.CutSet

    if shar_dir is not None or shar_fields is not None:
        if shar_fields is not None:
            effective_fields = (
                {"cuts": shar_fields["cuts"]}
                if cuts_only and "cuts" in shar_fields
                else shar_fields
            )
            cuts = CutSet.from_shar(
                fields=effective_fields,
                in_dir=shar_dir,
                split_for_dataloading=split_for_dataloading,
                shuffle_shards=shuffle_shards,
                stateful_shuffle=stateful_shuffle,
                seed=seed,
                slice_length=slice_length,
            )
        else:
            assert shar_dir is not None
            shar_dirs = _resolve_shar_dirs(shar_dir)
            if not shar_dirs:
                raise FileNotFoundError(f"Lhotse Shar directory not found: {shar_dir}")

            def _open_single_shar(location: str):
                if is_hf_shar_uri(location):
                    return _open_single_hf_shar_source(
                        location,
                        split_for_dataloading=split_for_dataloading,
                        shuffle_shards=shuffle_shards,
                        stateful_shuffle=stateful_shuffle,
                        seed=seed,
                        slice_length=slice_length,
                        cuts_only=cuts_only,
                    )
                if cuts_only:
                    local_cuts = sorted(glob.glob(os.path.join(location, "cuts*.jsonl*")))
                    if local_cuts:
                        return CutSet.from_shar(
                            fields={"cuts": local_cuts},
                            split_for_dataloading=split_for_dataloading,
                            shuffle_shards=shuffle_shards,
                            stateful_shuffle=stateful_shuffle,
                            seed=seed,
                            slice_length=slice_length,
                        )
                shar_kwargs: Dict[str, Any] = {
                    "in_dir": location,
                    "split_for_dataloading": split_for_dataloading,
                    "shuffle_shards": shuffle_shards,
                    "stateful_shuffle": stateful_shuffle,
                    "seed": seed,
                    "slice_length": slice_length,
                }
                if _supports_indexed_kwarg(CutSet.from_shar) and _has_local_shar_index(location):
                    try:
                        return CutSet.from_shar(indexed=True, **shar_kwargs)
                    except Exception:
                        pass
                return CutSet.from_shar(**shar_kwargs)

            if len(shar_dirs) == 1:
                cuts = _open_single_shar(shar_dirs[0])
            else:
                cut_sets = [_open_single_shar(d) for d in shar_dirs]
                if balance_corpora:
                    stats = [inspect_shar_stats(d) for d in shar_dirs]
                    counts = [s[0] for s in stats]
                    durations = [s[1] for s in stats]
                    cuts = _build_balanced_muxed_cuts(
                        cut_sets=cut_sets,
                        counts=counts,
                        durations_sec=durations,
                        balance_alpha=(0.8 if (balance_alpha is None and corpus_weights is None) else balance_alpha),
                        corpus_weights=corpus_weights,
                        seed=seed,
                    )
                else:
                    cuts = _chain_cutsets_lazy(cut_sets)
    elif cuts_path is not None:
        resolved = _resolve_manifest_paths(cuts_path)
        if not resolved:
            raise FileNotFoundError(f"No Lhotse CutSet manifest matched: {cuts_path}")
        if len(resolved) == 1:
            cuts = _load_cutset_lazy_single(resolved[0])
        else:
            cut_sets = [_load_cutset_lazy_single(p) for p in resolved]
            if balance_corpora and (balance_alpha is not None or corpus_weights is not None):
                stats = [inspect_cutset_stats(p) for p in resolved]
                counts = [s[0] for s in stats]
                durations = [s[1] for s in stats]
                cuts = _build_balanced_muxed_cuts(
                    cut_sets=cut_sets,
                    counts=counts,
                    durations_sec=durations,
                    balance_alpha=balance_alpha,
                    corpus_weights=corpus_weights,
                    seed=seed,
                )
            else:
                cuts = CutSet.mux(*cut_sets) if shuffle_shards else _chain_cutsets_lazy(cut_sets)
    elif recordings_path is not None:
        if not os.path.exists(recordings_path):
            raise FileNotFoundError(f"Lhotse RecordingSet manifest not found: {recordings_path}")
        recs = lhotse.RecordingSet.from_jsonl(recordings_path)
        sups = None
        if supervisions_path is not None:
            if not os.path.exists(supervisions_path):
                raise FileNotFoundError(f"Lhotse SupervisionSet manifest not found: {supervisions_path}")
            sups = lhotse.SupervisionSet.from_jsonl(supervisions_path)
        cuts = CutSet.from_manifests(recordings=recs, supervisions=sups, lazy=False)
    else:
        raise ValueError(
            "Provide one of `shar_dir`, `shar_fields`, `cuts_path`, or `recordings_path`."
        )

    if trim_to_supervisions:
        cuts = cuts.trim_to_supervisions(keep_overlapping=False)
    return cuts


class _ChainedLazyCutSets:
    """Re-iterable lazy chain over multiple CutSets without materializing in RAM."""

    def __init__(self, cut_sets: Sequence[Any]) -> None:
        self.cut_sets = list(cut_sets)

    def __iter__(self):
        for cs in self.cut_sets:
            yield from cs


def _chain_cutsets_lazy(cut_sets: Sequence[Any]):
    """Combine multiple lazy CutSets sequentially without materializing them in RAM."""
    lhotse, _ = _require_lhotse()
    return lhotse.CutSet(_ChainedLazyCutSets(cut_sets))


def filter_cuts_for_ctc(
    cuts: Any,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    tokenizer: Optional[Any] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    allowed_ids: Optional[set] = None,
    normalize_text: bool = True,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
):
    """Apply lazy Lhotse filter predicate for duration, transcript validity, CTC length, and teacher IDs."""

    def _predicate(cut: Any) -> bool:
        dur = float(getattr(cut, "duration", 0.0) or 0.0)
        if dur < min_duration_sec or dur > max_duration_sec:
            return False

        if allowed_ids is not None:
            utt_id = _extract_cut_utt_id(cut)
            if utt_id not in allowed_ids:
                return False

        raw_text = _extract_cut_text(cut)
        custom = getattr(cut, "custom", None) or {}
        custom_toks = custom.get("token_ids") if isinstance(custom, dict) else None

        if tokenizer is not None:
            text = (
                normalize_text_for_mode(raw_text, text_mode=text_mode, numbers_to_words=numbers_to_words)
                if normalize_text
                else raw_text.strip()
            )
            if not text:
                return False
            token_ids = tokenizer.encode(text)
        elif custom_toks is not None:
            token_ids = [int(t) for t in custom_toks]
        else:
            text = (
                normalize_text_for_mode(raw_text, text_mode=text_mode, numbers_to_words=numbers_to_words)
                if normalize_text
                else raw_text.strip()
            )
            if not text:
                return False
            token_ids = None

        if filter_ctc_invalid and token_ids is not None:
            if not is_ctc_length_valid(
                dur,
                token_ids,
                frame_rate_hz=frame_rate_hz,
                max_length_ratio=max_ctc_length_ratio,
            ):
                return False
        return True

    return cuts.filter(_predicate)


def _count_or_peek_cuts(cuts: Any, limit: int) -> int:
    """Count up to `limit` cuts without fully exhausting an infinite or huge CutSet."""
    count = 0
    for _ in cuts:
        count += 1
        if count >= limit:
            break
    return count


def build_lhotse_dynamic_sampler(
    cuts: Any,
    max_duration: float = 180.0,
    max_cuts: Optional[int] = None,
    num_buckets: int = 10,
    shuffle: bool = True,
    drop_last: bool = False,
    buffer_size: int = 20000,
    num_cuts_for_bins_estimate: int = 10000,
    duration_bins: Optional[List[float]] = None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    seed: Union[int, str] = 0,
    sync_buckets: bool = True,
    constraint: Optional[Any] = None,
    extra_cuts: Tuple[Any, ...] = (),
    cuts_for_bins_estimate: Optional[Any] = None,
):
    """Build Lhotse `DynamicBucketingSampler` with safe handling for small datasets."""
    _, DynamicBucketingSampler = _require_lhotse()

    effective_bins = duration_bins
    effective_num_buckets = num_buckets

    if effective_bins is None:
        if cuts_for_bins_estimate is not None:
            from lhotse.dataset.sampling.dynamic_bucketing import (
                TimeConstraint,
                estimate_duration_buckets,
            )

            sample_cuts = list(itertools.islice(cuts_for_bins_estimate, num_cuts_for_bins_estimate))
            if len(sample_cuts) < 2:
                effective_bins = []
            else:
                effective_num_buckets = min(num_buckets, len(sample_cuts))
                if effective_num_buckets < 2:
                    effective_bins = []
                else:
                    eff_constraint = (
                        constraint
                        if constraint is not None
                        else TimeConstraint(max_duration=max_duration, max_cuts=max_cuts)
                    )
                    effective_bins = estimate_duration_buckets(
                        sample_cuts,
                        num_buckets=effective_num_buckets,
                        constraint=eff_constraint,
                    )
        else:
            # DynamicBucketingSampler asserts `num_buckets <= n_estimated_cuts` and `num_buckets > 1`.
            # Peek up to `max(2, num_buckets)` items so small dev/overfit subsets never raise AssertionError.
            n_peek = _count_or_peek_cuts(cuts, max(2, num_buckets))
            if n_peek < 2:
                effective_bins = []
            elif n_peek < num_buckets:
                effective_num_buckets = n_peek

    sampler_kwargs: Dict[str, Any] = {
        "max_duration": max_duration,
        "max_cuts": max_cuts,
        "constraint": constraint,
        "num_buckets": effective_num_buckets,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "duration_bins": effective_bins,
        "num_cuts_for_bins_estimate": num_cuts_for_bins_estimate,
        "buffer_size": buffer_size,
        "world_size": world_size,
        "rank": rank,
        "seed": seed,
        "sync_buckets": sync_buckets,
    }
    return DynamicBucketingSampler(cuts, *extra_cuts, **sampler_kwargs)


def _cut_to_mono_waveform(cut: Any, target_sr: int) -> torch.Tensor:
    """Decode and resample a Lhotse Cut into a 1D float32 torch Tensor."""
    cut_sr = int(getattr(cut, "sampling_rate", target_sr) or target_sr)
    if cut_sr != target_sr:
        cut = cut.resample(target_sr)
    arr = cut.load_audio()
    if arr.ndim > 1:
        arr = arr.mean(axis=0) if arr.shape[0] > 1 else arr[0]
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


class LhotseCTCDataset(Dataset):
    """PyTorch Dataset consuming Lhotse `CutSet` batches yielded by `DynamicBucketingSampler`."""

    def __init__(
        self,
        sample_rate: int = 16000,
        tokenizer: Optional[Any] = None,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        noise_bank: Optional[List[torch.Tensor]] = None,
        robust_pipeline: Optional[RobustDistortionPipeline] = None,
        teacher_store: Optional[TeacherTopKStore] = None,
        require_teacher: bool = False,
        normalize_text: bool = True,
        text_mode: str = "lowercase",
        numbers_to_words: Optional[bool] = None,
        cut_transforms: Optional[Sequence[Callable[[Any], Any]]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.tokenizer = tokenizer
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.noise_bank = noise_bank or []
        self.robust_pipeline = robust_pipeline
        self.teacher_store = teacher_store
        self.require_teacher = require_teacher
        self.normalize_text = normalize_text
        self.text_mode = text_mode
        self.numbers_to_words = numbers_to_words
        self.cut_transforms = list(cut_transforms) if cut_transforms else []

    def _encode_cut(self, cut: Any) -> Tuple[str, List[int]]:
        raw_text = _extract_cut_text(cut)
        norm_text = (
            normalize_text_for_mode(
                raw_text, text_mode=self.text_mode, numbers_to_words=self.numbers_to_words
            )
            if self.normalize_text
            else raw_text.strip()
        )
        if self.tokenizer is not None:
            return norm_text, self.tokenizer.encode(norm_text)

        custom = getattr(cut, "custom", None) or {}
        if isinstance(custom, dict) and custom.get("token_ids") is not None:
            return norm_text, [int(t) for t in custom["token_ids"]]

        raise ValueError(
            "LhotseCTCDataset requires `tokenizer` when cuts do not carry `custom['token_ids']`."
        )

    def _lookup_teacher(self, cut: Any, utt_id: str) -> Optional[Dict[str, torch.Tensor]]:
        if self.teacher_store is not None and utt_id:
            t_data = self.teacher_store.get(utt_id)
            if t_data is not None:
                return t_data

        custom = getattr(cut, "custom", None) or {}
        if isinstance(custom, dict) and (
            "teacher_token_ids" in custom
            and "teacher_topk_ids" in custom
            and "teacher_topk_probs" in custom
        ):
            return {
                "teacher_tokens": torch.tensor(custom["teacher_token_ids"], dtype=torch.long),
                "teacher_topk_ids": torch.tensor(custom["teacher_topk_ids"], dtype=torch.long),
                "teacher_topk_probs": torch.tensor(custom["teacher_topk_probs"], dtype=torch.float32),
            }
        return None

    def __getitem__(self, cuts: Any) -> Dict[str, Any]:
        for tfn in self.cut_transforms:
            cuts = tfn(cuts)

        items: List[Dict[str, object]] = []
        for cut in cuts:
            utt_id = _extract_cut_utt_id(cut)
            teacher_data = self._lookup_teacher(cut, utt_id)
            if self.require_teacher and teacher_data is None:
                continue

            text, token_ids = self._encode_cut(cut)
            if not token_ids:
                continue

            wav = _cut_to_mono_waveform(cut, target_sr=self.sample_rate)

            if self.robust_pipeline is not None:
                clean_wav, distorted_wav = self.robust_pipeline(wav)
                items.append(
                    {
                        "clean_waveform": clean_wav,
                        "distorted_waveform": distorted_wav,
                        "tokens": torch.tensor(token_ids, dtype=torch.long),
                    }
                )
                continue

            if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
                noise = (
                    self.noise_bank[int(torch.randint(len(self.noise_bank), (1,)).item())]
                    if self.noise_bank
                    else None
                )
                wav = add_background_noise(wav, noise=noise, snr_range=self.noise_snr_range)

            item: Dict[str, object] = {
                "waveform": wav,
                "tokens": torch.tensor(token_ids, dtype=torch.long),
                "text": text,
            }
            if teacher_data is not None:
                item.update(teacher_data)
            items.append(item)

        if not items:
            raise RuntimeError(
                "LhotseCTCDataset produced an empty batch; filter cuts upfront with `filter_cuts_for_ctc`."
            )

        if self.robust_pipeline is not None:
            return collate_robust_pair_batch(items)
        return collate_ctc_batch(items)


def has_lhotse_source(cfg: Any, val: bool = False) -> bool:
    """Return True if `cfg` specifies a Lhotse CutSet, RecordingSet, or Shar data source."""
    if val:
        return bool(
            getattr(cfg, "val_lhotse_cuts_path", None)
            or getattr(cfg, "val_lhotse_shar_dir", None)
        )
    return bool(
        getattr(cfg, "lhotse_shar_dir", None)
        or getattr(cfg, "lhotse_cuts_path", None)
        or getattr(cfg, "lhotse_recordings_path", None)
    )


def build_lhotse_dataloader(
    *,
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    sample_rate: int = 16000,
    max_duration: float = 180.0,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    filter_ctc_invalid: bool = True,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    tokenizer: Optional[Any] = None,
    noise_prob: float = 0.0,
    noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
    noise_bank: Optional[List[torch.Tensor]] = None,
    robust_pipeline: Optional[RobustDistortionPipeline] = None,
    teacher_store: Optional[TeacherTopKStore] = None,
    require_teacher: bool = False,
    num_buckets: int = 10,
    buffer_size: int = 20000,
    shuffle: bool = True,
    shuffle_shards: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
    balance_alpha: Optional[float] = None,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
) -> Tuple[DataLoader, Any]:
    """Build a PyTorch `DataLoader` backed by lazy Lhotse `CutSet` + `DynamicBucketingSampler`."""
    cuts = load_lhotse_cuts(
        cuts_path=cuts_path,
        recordings_path=recordings_path,
        supervisions_path=supervisions_path,
        shar_dir=shar_dir,
        split_for_dataloading=False,
        shuffle_shards=shuffle_shards if shuffle else False,
        stateful_shuffle=shuffle,
        seed=seed,
        trim_to_supervisions=bool(recordings_path and not cuts_path and not shar_dir),
        balance_alpha=balance_alpha,
        corpus_weights=corpus_weights,
        balance_corpora=shuffle,
    )
    allowed_ids = (
        teacher_store.existing_ids()
        if (teacher_store is not None and require_teacher)
        else None
    )
    cuts = filter_cuts_for_ctc(
        cuts,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        tokenizer=tokenizer,
        filter_ctc_invalid=filter_ctc_invalid,
        frame_rate_hz=frame_rate_hz,
        max_ctc_length_ratio=max_ctc_length_ratio,
        allowed_ids=allowed_ids,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
    )
    cuts_for_bins = None
    if shar_dir is not None and not cuts_path and not recordings_path:
        cuts_only = load_lhotse_cuts(
            shar_dir=shar_dir,
            split_for_dataloading=False,
            shuffle_shards=shuffle_shards if shuffle else False,
            stateful_shuffle=shuffle,
            seed=seed,
            trim_to_supervisions=False,
            balance_alpha=balance_alpha,
            corpus_weights=corpus_weights,
            balance_corpora=shuffle,
            cuts_only=True,
        )
        cuts_for_bins = filter_cuts_for_ctc(
            cuts_only,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            tokenizer=tokenizer,
            filter_ctc_invalid=filter_ctc_invalid,
            frame_rate_hz=frame_rate_hz,
            max_ctc_length_ratio=max_ctc_length_ratio,
            allowed_ids=allowed_ids,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
    sampler = build_lhotse_dynamic_sampler(
        cuts,
        max_duration=max_duration,
        num_buckets=num_buckets,
        shuffle=shuffle,
        buffer_size=buffer_size,
        rank=rank,
        world_size=max(1, world_size),
        seed=seed,
        cuts_for_bins_estimate=cuts_for_bins,
    )
    dataset = LhotseCTCDataset(
        sample_rate=sample_rate,
        tokenizer=tokenizer,
        noise_prob=noise_prob,
        noise_snr_range=noise_snr_range,
        noise_bank=noise_bank,
        robust_pipeline=robust_pipeline,
        teacher_store=teacher_store,
        require_teacher=require_teacher,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
    )
    loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, sampler


_RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
_HF_STREAM_CHUNK_BYTES = 262144
_DEFAULT_HF_SHAR_CACHE_MAX_GB = 9.0
_DEFAULT_HF_SHAR_MIN_FREE_GB = 2.0
_DEFAULT_HF_SHAR_PREFETCH_AHEAD = 2


class _CrossHostSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve `Range` across 30x redirects while stripping `Authorization` on cross-host hops."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc
        new_host = urllib.parse.urlparse(new_req.full_url).netloc
        if old_host != new_host:
            for hdr_key in list(new_req.headers.keys()):
                if hdr_key.lower() == "authorization":
                    del new_req.headers[hdr_key]
            for hdr_key in list(new_req.unredirected_hdrs.keys()):
                if hdr_key.lower() == "authorization":
                    del new_req.unredirected_hdrs[hdr_key]
        return new_req


def _get_hf_auth_headers() -> Dict[str, str]:
    headers: Dict[str, str] = {}
    token: Optional[str] = None
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _parse_content_range(header_val: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    """Parse HTTP `Content-Range` (`bytes start-end/total` or `bytes */total`)."""
    if not header_val:
        return None, None
    val = header_val.strip()
    if not val.lower().startswith("bytes "):
        return None, None
    spec = val[6:].strip()
    if "/" not in spec:
        return None, None
    range_part, total_part = spec.split("/", 1)
    total: Optional[int] = None if total_part.strip() == "*" else int(total_part.strip())
    if range_part.strip() == "*":
        return None, total
    start_s = range_part.split("-", 1)[0].strip()
    return (int(start_s) if start_s else None), total


def _is_retryable_stream_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_HTTP_CODES
    if isinstance(exc, (FileNotFoundError, PermissionError, BrokenPipeError)):
        return False
    return isinstance(
        exc,
        (
            http.client.HTTPException,
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            ssl.SSLError,
            OSError,
        ),
    )


def _open_hf_url(
    url: str,
    headers: Dict[str, str],
    offset: int = 0,
    timeout: float = 120.0,
) -> Any:
    req_headers = dict(headers)
    req_headers.setdefault("Accept-Encoding", "identity")
    req_headers.setdefault("User-Agent", "turboctc/1.0")
    if offset > 0:
        req_headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=req_headers)
    opener = urllib.request.build_opener(_CrossHostSafeRedirectHandler())
    return opener.open(req, timeout=timeout)


class _ResumableHTTPStream(io.RawIOBase):
    """Seek-free HTTP stream that transparently retries and resumes via `Range` on mid-transfer drops."""

    def __init__(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        start_offset: int = 0,
        timeout: float = 120.0,
        max_retries: int = 12,
        backoff_base_sec: float = 1.5,
        opener_fn: Optional[Callable[[str, Dict[str, str], int, float], Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self.url = url
        self.headers = dict(headers or {})
        self.offset = max(0, int(start_offset))
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = float(backoff_base_sec)
        self._opener_fn = opener_fn or _open_hf_url
        self._sleep_fn = sleep_fn
        self._stop_event = stop_event
        self._resp: Any = None
        self.total_size: Optional[int] = None
        self._eof = False
        self._open_from_offset(initial=True)

    def readable(self) -> bool:
        return True

    def _close_resp(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None

    def _discard_bytes(self, resp: Any, count: int) -> None:
        remaining = count
        while remaining > 0:
            chunk = resp.read(min(_HF_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                raise http.client.IncompleteRead(b"", remaining)
            remaining -= len(chunk)

    def _open_from_offset(self, initial: bool = False) -> None:
        for attempt in range(self.max_retries + 1):
            if self._stop_event is not None and self._stop_event.is_set():
                raise InterruptedError("HF stream aborted by stop_event")
            try:
                resp = self._opener_fn(self.url, self.headers, self.offset, self.timeout)
                status = getattr(resp, "status", None) or getattr(resp, "code", 200)
                resp_headers = getattr(resp, "headers", None)
                content_range = resp_headers.get("Content-Range") if resp_headers else None
                content_len = resp_headers.get("Content-Length") if resp_headers else None

                if status == 206:
                    range_start, range_total = _parse_content_range(content_range)
                    if range_total is not None:
                        self.total_size = range_total
                    elif content_len is not None and self.total_size is None:
                        self.total_size = self.offset + int(content_len)
                    if range_start is not None and range_start < self.offset:
                        self._discard_bytes(resp, self.offset - range_start)
                    elif range_start is not None and range_start > self.offset:
                        resp.close()
                        raise http.client.HTTPException(
                            f"Unexpected Content-Range start {range_start} > {self.offset}"
                        )
                else:
                    if content_len is not None and self.total_size is None:
                        self.total_size = int(content_len)
                    if self.offset > 0:
                        self._discard_bytes(resp, self.offset)

                self._resp = resp
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and self.offset > 0:
                    cr = exc.headers.get("Content-Range") if exc.headers else None
                    _, range_total = _parse_content_range(cr)
                    if range_total is not None and self.offset == range_total:
                        self.total_size = range_total
                        self._eof = True
                        self._resp = None
                        return
                    # Oversized/stale partial offset; restart cleanly from byte 0.
                    self.offset = 0
                    continue
                if not _is_retryable_stream_error(exc) or attempt >= self.max_retries:
                    raise
                delay = min(30.0, self.backoff_base_sec * (2.0 ** min(attempt, 5))) + random.uniform(0.0, 0.4)
                if not _is_hf_shar_quiet():
                    print(
                        f"[HF Shar] HTTP {exc.code} at offset={self.offset}; retrying in {delay:.1f}s "
                        f"({attempt + 1}/{self.max_retries})...",
                        file=sys.stderr,
                        flush=True,
                    )
                self._sleep_fn(delay)
            except Exception as exc:
                if not _is_retryable_stream_error(exc) or attempt >= self.max_retries:
                    raise
                if initial and self.offset == 0 and attempt == 0:
                    delay = min(10.0, self.backoff_base_sec)
                else:
                    delay = min(30.0, self.backoff_base_sec * (2.0 ** min(attempt, 5))) + random.uniform(0.0, 0.4)
                if not _is_hf_shar_quiet():
                    print(
                        f"[HF Shar] Stream error at offset={self.offset} ({exc!r}); retrying in {delay:.1f}s "
                        f"({attempt + 1}/{self.max_retries})...",
                        file=sys.stderr,
                        flush=True,
                    )
                self._sleep_fn(delay)

    def read(self, size: int = -1) -> bytes:
        if self._eof:
            return b""
        if size == 0:
            return b""
        to_read = _HF_STREAM_CHUNK_BYTES if (size is None or size < 0) else size
        retries = 0
        while True:
            if self._eof:
                return b""
            if self._resp is None:
                self._open_from_offset(initial=False)
                if self._eof:
                    return b""
            try:
                chunk = self._resp.read(to_read)
                if chunk:
                    self.offset += len(chunk)
                    return chunk
                if self.total_size is not None and self.offset < self.total_size:
                    raise http.client.IncompleteRead(b"", self.total_size - self.offset)
                self._eof = True
                self._close_resp()
                return b""
            except Exception as exc:
                self._close_resp()
                if not _is_retryable_stream_error(exc) or retries >= self.max_retries:
                    raise
                retries += 1
                delay = min(30.0, self.backoff_base_sec * (2.0 ** min(retries - 1, 5))) + random.uniform(0.0, 0.4)
                if not _is_hf_shar_quiet():
                    print(
                        f"[HF Shar] Connection dropped at offset={self.offset}; resuming via Range in {delay:.1f}s "
                        f"({retries}/{self.max_retries})...",
                        file=sys.stderr,
                        flush=True,
                    )
                self._sleep_fn(delay)
                self._open_from_offset(initial=False)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self._close_resp()
        super().close()


def _sanitize_cache_basename(url: str) -> str:
    path_part = urllib.parse.urlparse(url).path
    base = posixpath.basename(path_part) or "shard.bin"
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
    return safe[:120] or "shard.bin"


def _get_hf_cache_path(cache_dir: str, url: str) -> str:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    return os.path.join(cache_dir, f"{digest}_{_sanitize_cache_basename(url)}")


def _get_hf_shar_cache_settings() -> Tuple[bool, str, int, int, float, int]:
    """Read HF Shar cache & HTTP stream settings from environment variables."""
    timeout = float(os.environ.get("TURBOCTC_HF_STREAM_TIMEOUT", "120"))
    max_retries = int(os.environ.get("TURBOCTC_HF_STREAM_MAX_RETRIES", "12"))
    use_cache = os.environ.get("TURBOCTC_HF_SHAR_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    cache_dir = os.environ.get("TURBOCTC_HF_SHAR_CACHE_DIR") or os.path.join(
        tempfile.gettempdir(), "turboctc_hf_shar_cache"
    )
    max_cache_bytes = int(
        float(os.environ.get("TURBOCTC_HF_SHAR_CACHE_MAX_GB", str(_DEFAULT_HF_SHAR_CACHE_MAX_GB)))
        * (1024 ** 3)
    )
    min_free_bytes = int(
        float(os.environ.get("TURBOCTC_HF_SHAR_MIN_FREE_GB", str(_DEFAULT_HF_SHAR_MIN_FREE_GB)))
        * (1024 ** 3)
    )
    return use_cache, cache_dir, max_cache_bytes, min_free_bytes, timeout, max_retries


def _get_hf_shar_prefetch_ahead() -> int:
    raw = os.environ.get("TURBOCTC_HF_SHAR_PREFETCH", str(_DEFAULT_HF_SHAR_PREFETCH_AHEAD))
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_HF_SHAR_PREFETCH_AHEAD


def _is_hf_shar_quiet() -> bool:
    return os.environ.get("TURBOCTC_HF_SHAR_QUIET", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _suppress_hf_hub_output(hf_hub: Any = None) -> None:
    """Suppress noisy `huggingface_hub` / `hf_xet` progress bars and info logs during shard streaming."""
    if not _is_hf_shar_quiet():
        return
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    if hf_hub is None:
        return
    constants = getattr(hf_hub, "constants", None)
    if getattr(constants, "HF_HUB_DISABLE_PROGRESS_BARS", None) is not False:
        utils = getattr(hf_hub, "utils", None)
        disable_fn = getattr(utils, "disable_progress_bars", None)
        if callable(disable_fn):
            try:
                disable_fn()
            except Exception:
                pass
    hf_logging = getattr(hf_hub, "logging", None)
    set_err = getattr(hf_logging, "set_verbosity_error", None)
    if callable(set_err):
        try:
            set_err()
        except Exception:
            pass


def _parse_hf_pipe_source(source: str) -> Optional[Tuple[str, Optional[str], Optional[str], str]]:
    """Extract `(url, hf_repo, hf_file, hf_revision)` from a `pipe:... --stream-hf-url ...` source."""
    if not isinstance(source, str) or not source.startswith("pipe:"):
        return None
    try:
        tokens = shlex.split(source[len("pipe:") :])
    except ValueError:
        return None

    url: Optional[str] = None
    hf_repo: Optional[str] = None
    hf_file: Optional[str] = None
    hf_revision = "main"
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--stream-hf-url" and i + 1 < len(tokens):
            url = tokens[i + 1]
            i += 2
        elif tok == "--hf-repo" and i + 1 < len(tokens):
            hf_repo = tokens[i + 1]
            i += 2
        elif tok == "--hf-file" and i + 1 < len(tokens):
            hf_file = tokens[i + 1]
            i += 2
        elif tok == "--hf-revision" and i + 1 < len(tokens):
            hf_revision = tokens[i + 1] or "main"
            i += 2
        else:
            i += 1
    if not url:
        return None
    return url, hf_repo, hf_file, hf_revision


def _evict_hf_cache(
    cache_dir: str,
    *,
    max_cache_bytes: int,
    min_free_bytes: int,
    needed_bytes: int,
    keep_paths: Set[str],
) -> int:
    """Evict least-recently-used completed HF Shar cache files to honor size & free-disk budgets."""
    if not os.path.isdir(cache_dir):
        return 0

    completed: List[Tuple[float, int, str]] = []
    stale_parts: List[Tuple[float, int, str]] = []
    total_cached = 0
    for name in os.listdir(cache_dir):
        full = os.path.join(cache_dir, name)
        if full in keep_paths or name.endswith(".lock"):
            continue
        try:
            st = os.stat(full)
        except OSError:
            continue
        if not os.path.isfile(full):
            continue
        if name.endswith(".part"):
            stale_parts.append((st.st_mtime, st.st_size, full))
            total_cached += st.st_size
        else:
            # Prefer evicting large .tar shards before tiny .jsonl.gz cut manifests.
            priority = 0 if ".tar" in name else 1
            completed.append((priority * 1e12 + st.st_mtime, st.st_size, full))
            total_cached += st.st_size

    completed.sort(key=lambda item: item[0])
    for _, fsize, fpath in completed:
        try:
            free_now = shutil.disk_usage(cache_dir).free
        except OSError:
            free_now = min_free_bytes + needed_bytes
        if (total_cached + needed_bytes <= max_cache_bytes) and (
            free_now >= min_free_bytes + needed_bytes
        ):
            return total_cached
        try:
            os.unlink(fpath)
            total_cached = max(0, total_cached - fsize)
        except OSError:
            pass

    # If space is still needed, remove stale unlocked `.part` files from prior crashed runs.
    stale_parts.sort(key=lambda item: item[0])
    for _, fsize, fpath in stale_parts:
        try:
            free_now = shutil.disk_usage(cache_dir).free
        except OSError:
            free_now = min_free_bytes + needed_bytes
        if (total_cached + needed_bytes <= max_cache_bytes) and (
            free_now >= min_free_bytes + needed_bytes
        ):
            return total_cached
        lock_for_part = fpath[: -len(".part")] + ".lock"
        if fcntl is not None:
            try:
                with open(lock_for_part, "a+", encoding="utf-8") as lfh:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os.unlink(fpath)
                    total_cached = max(0, total_cached - fsize)
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
            except OSError:
                continue
        else:
            try:
                os.unlink(fpath)
                total_cached = max(0, total_cached - fsize)
            except OSError:
                pass
    return total_cached


def _should_use_hf_hub_fast_download() -> bool:
    """Return True when `hf_xet` or `hf_transfer` is active to bypass flaky HTTP CAS bridges."""
    if os.environ.get("TURBOCTC_HF_DISABLE_HUB_FAST_DL", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "").strip().lower() in ("1", "true", "yes"):
        try:
            import hf_transfer  # noqa: F401

            return True
        except ImportError:
            pass
    try:
        from huggingface_hub.file_download import is_xet_available

        return bool(is_xet_available())
    except Exception:
        try:
            import hf_xet  # noqa: F401

            return True
        except ImportError:
            return False


def _try_hf_hub_download_to_cache(
    *,
    hf_repo: str,
    hf_file: str,
    hf_revision: str,
    cache_dir: str,
    cached_path: str,
    max_cache_bytes: int,
    min_free_bytes: int,
    keep_paths: Set[str],
    skip_if_cache_full: bool = False,
) -> bool:
    """Download via `hf_hub_download` (`xet_get`/`hf_transfer`) into `cached_path`, returning True on success."""
    if not _should_use_hf_hub_fast_download():
        return False
    _suppress_hf_hub_output()
    try:
        import huggingface_hub as hf_hub
    except ImportError:
        return False
    _suppress_hf_hub_output(hf_hub)

    staging_dir = os.path.join(cache_dir, f".stage_{posixpath.basename(cached_path)}")
    try:
        expected_size: Optional[int] = None
        try:
            url = hf_hub.hf_hub_url(
                repo_id=hf_repo,
                filename=hf_file,
                repo_type="dataset",
                revision=hf_revision or "main",
            )
            meta = hf_hub.get_hf_file_metadata(url)
            if getattr(meta, "size", None) is not None:
                expected_size = int(meta.size)
        except Exception:
            expected_size = None

        if expected_size is not None and expected_size > max_cache_bytes:
            return False
        needed = expected_size if expected_size is not None else min(max_cache_bytes, int(1.8 * (1024 ** 3)))
        remaining_cached = _evict_hf_cache(
            cache_dir,
            max_cache_bytes=max_cache_bytes,
            min_free_bytes=min_free_bytes,
            needed_bytes=needed,
            keep_paths=keep_paths | {staging_dir},
        )
        if skip_if_cache_full and (remaining_cached + needed > max_cache_bytes):
            return False
        try:
            free_bytes = shutil.disk_usage(cache_dir).free
        except OSError:
            free_bytes = min_free_bytes + needed
        if free_bytes < min_free_bytes + needed:
            return False

        shutil.rmtree(staging_dir, ignore_errors=True)
        os.makedirs(staging_dir, exist_ok=True)
        downloaded = hf_hub.hf_hub_download(
            repo_id=hf_repo,
            filename=hf_file,
            repo_type="dataset",
            revision=hf_revision or "main",
            local_dir=staging_dir,
            cache_dir=staging_dir,
        )
        if not downloaded or not os.path.isfile(downloaded):
            return False
        os.replace(downloaded, cached_path)
        try:
            os.utime(cached_path, None)
        except OSError:
            pass
        return True
    except Exception as exc:
        if not _is_hf_shar_quiet():
            print(
                f"[HF Shar] Fast HF Hub download failed for {hf_repo}/{hf_file} ({exc!r}); "
                f"falling back to Range-resumed HTTP stream...",
                file=sys.stderr,
                flush=True,
            )
        return False
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _download_or_open_cached_hf_url(
    url: str,
    headers: Dict[str, str],
    *,
    cache_dir: str,
    max_cache_bytes: int,
    min_free_bytes: int,
    timeout: float,
    max_retries: int,
    opener_fn: Optional[Callable[[str, Dict[str, str], int, float], Any]] = None,
    hf_repo: Optional[str] = None,
    hf_file: Optional[str] = None,
    hf_revision: str = "main",
    extra_keep_paths: Optional[Set[str]] = None,
    stop_event: Optional[threading.Event] = None,
    skip_if_cache_full: bool = False,
) -> Optional[Any]:
    """Download `url` with `hf_xet` or `Range` resume into a file-locked rolling cache and return an open binary handle, or `None` if disk budget is insufficient."""
    if stop_event is not None and stop_event.is_set():
        return None
    os.makedirs(cache_dir, exist_ok=True)
    cached_path = _get_hf_cache_path(cache_dir, url)
    part_path = f"{cached_path}.part"
    lock_path = f"{cached_path}.lock"
    keep_paths = {part_path, cached_path} | (extra_keep_paths or set())

    # Fast lock-free check when another rank/worker already completed this shard.
    if os.path.exists(cached_path):
        try:
            os.utime(cached_path, None)
            return open(cached_path, "rb")
        except OSError:
            pass

    lock_fh = open(lock_path, "a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

        if stop_event is not None and stop_event.is_set():
            return None

        if os.path.exists(cached_path):
            try:
                os.utime(cached_path, None)
                return open(cached_path, "rb")
            except OSError:
                pass

        if hf_repo and hf_file and opener_fn is None:
            if _try_hf_hub_download_to_cache(
                hf_repo=hf_repo,
                hf_file=hf_file,
                hf_revision=hf_revision,
                cache_dir=cache_dir,
                cached_path=cached_path,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                keep_paths=keep_paths,
                skip_if_cache_full=skip_if_cache_full,
            ):
                return open(cached_path, "rb")

        if stop_event is not None and stop_event.is_set():
            return None

        existing_bytes = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        sleep_fn = (lambda d: stop_event.wait(d)) if stop_event is not None else time.sleep
        stream = _ResumableHTTPStream(
            url=url,
            headers=headers,
            start_offset=existing_bytes,
            timeout=timeout,
            max_retries=max_retries,
            opener_fn=opener_fn,
            sleep_fn=sleep_fn,
            stop_event=stop_event,
        )
        try:
            total_size = stream.total_size
            needed = max(0, (total_size - existing_bytes) if total_size is not None else 0)
            if total_size is not None and total_size > max_cache_bytes:
                return None
            remaining_cached = _evict_hf_cache(
                cache_dir,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                needed_bytes=needed,
                keep_paths=keep_paths,
            )
            if skip_if_cache_full and (remaining_cached + needed > max_cache_bytes):
                return None
            try:
                free_bytes = shutil.disk_usage(cache_dir).free
            except OSError:
                free_bytes = min_free_bytes + needed
            if free_bytes < min_free_bytes + needed:
                return None

            # If stream offset was reset (e.g. 416 recovery), rewrite part_path from byte 0.
            mode = "ab" if (existing_bytes > 0 and stream.offset == existing_bytes) else "wb"
            aborted = False
            with open(part_path, mode) as out_f:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        aborted = True
                        break
                    chunk = stream.read(_HF_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    out_f.write(chunk)
                out_f.flush()
                os.fsync(out_f.fileno())
            if aborted or (stop_event is not None and stop_event.is_set()):
                return None
        finally:
            stream.close()

        os.replace(part_path, cached_path)
        try:
            os.utime(cached_path, None)
        except OSError:
            pass
        return open(cached_path, "rb")
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        lock_fh.close()


def _prefetch_hf_shard_to_cache(
    cut_source: str,
    rec_source: str,
    *,
    cache_dir: str,
    max_cache_bytes: int,
    min_free_bytes: int,
    timeout: float,
    max_retries: int,
    keep_paths_fn: Callable[[], Set[str]],
    stop_event: threading.Event,
) -> None:
    """Download a `(cuts, recording)` shard pair into the rolling cache in the background."""
    if stop_event.is_set():
        return
    headers = _get_hf_auth_headers()
    for src in (cut_source, rec_source):
        if stop_event.is_set():
            return
        parsed = _parse_hf_pipe_source(src)
        if parsed is None:
            continue
        url, hf_repo, hf_file, hf_revision = parsed
        try:
            fh = _download_or_open_cached_hf_url(
                url,
                headers,
                cache_dir=cache_dir,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                timeout=timeout,
                max_retries=max_retries,
                hf_repo=hf_repo,
                hf_file=hf_file,
                hf_revision=hf_revision,
                extra_keep_paths=keep_paths_fn(),
                stop_event=stop_event,
                skip_if_cache_full=True,
            )
            if fh is not None:
                fh.close()
        except Exception as exc:
            if not stop_event.is_set() and not _is_hf_shar_quiet():
                print(
                    f"[HF Shar] Background prefetch skipped for {hf_file or url} ({exc!r}); "
                    f"foreground stream will retry if needed.",
                    file=sys.stderr,
                    flush=True,
                )


class _PrefetchingHFSharCutSet:
    """Re-iterable lazy CutSet over HF Shar shards with deterministic shuffling and background next-shard prefetching."""

    def __init__(
        self,
        cut_sources: Sequence[str],
        rec_sources: Sequence[str],
        *,
        shuffle_shards: bool = False,
        stateful_shuffle: bool = True,
        seed: Union[int, str] = 42,
        slice_length: Optional[int] = None,
        prefetch_ahead: Optional[int] = None,
    ) -> None:
        self.cut_sources = list(cut_sources)
        self.rec_sources = list(rec_sources)
        self.shuffle_shards = shuffle_shards
        self.stateful_shuffle = stateful_shuffle
        self.seed = seed
        self.slice_length = slice_length
        self.prefetch_ahead = prefetch_ahead
        self._explicit_epoch: Optional[int] = None
        self._iter_count = 0

    def set_epoch(self, epoch: int) -> None:
        self._explicit_epoch = int(epoch)

    def _shard_order(self, epoch_key: int) -> List[int]:
        indices = list(range(len(self.cut_sources)))
        if self.shuffle_shards:
            rng = random.Random(f"{self.seed}:{epoch_key}")
            rng.shuffle(indices)
        return indices

    def __iter__(self):
        lhotse, _ = _require_lhotse()
        if self._explicit_epoch is not None:
            epoch_key = self._explicit_epoch
            self._explicit_epoch = None
        elif self.stateful_shuffle:
            epoch_key = self._iter_count
        else:
            epoch_key = 0
        self._iter_count += 1

        order = self._shard_order(epoch_key)
        use_cache, cache_dir, max_cache_bytes, min_free_bytes, timeout, max_retries = (
            _get_hf_shar_cache_settings()
        )
        ahead = (
            _get_hf_shar_prefetch_ahead()
            if self.prefetch_ahead is None
            else max(0, int(self.prefetch_ahead))
        )
        eff_ahead = ahead if (use_cache and len(order) > 1) else 0

        stop_event = threading.Event()
        window_lock = threading.Lock()
        active_keep_paths: Set[str] = set()
        pending: Dict[int, Any] = {}
        executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=min(eff_ahead, 4),
                thread_name_prefix="hf-shar-prefetch",
            )
            if eff_ahead > 0
            else None
        )

        def _get_keep_paths() -> Set[str]:
            with window_lock:
                return set(active_keep_paths)

        def _update_window_keep_paths(start_pos: int) -> None:
            keep: Set[str] = set()
            end_pos = min(len(order), start_pos + eff_ahead + 1)
            for p in range(start_pos, end_pos):
                s_idx = order[p]
                for src in (self.cut_sources[s_idx], self.rec_sources[s_idx]):
                    parsed = _parse_hf_pipe_source(src)
                    if parsed is not None:
                        keep.add(_get_hf_cache_path(cache_dir, parsed[0]))
            with window_lock:
                active_keep_paths.clear()
                active_keep_paths.update(keep)

        def _schedule_ahead(cur_pos: int) -> None:
            if executor is None:
                return
            _update_window_keep_paths(cur_pos)
            end_pos = min(len(order), cur_pos + eff_ahead + 1)
            for next_pos in range(cur_pos + 1, end_pos):
                if next_pos in pending:
                    continue
                s_idx = order[next_pos]
                pending[next_pos] = executor.submit(
                    _prefetch_hf_shard_to_cache,
                    self.cut_sources[s_idx],
                    self.rec_sources[s_idx],
                    cache_dir=cache_dir,
                    max_cache_bytes=max_cache_bytes,
                    min_free_bytes=min_free_bytes,
                    timeout=timeout,
                    max_retries=max_retries,
                    keep_paths_fn=_get_keep_paths,
                    stop_event=stop_event,
                )

        try:
            for pos, shard_idx in enumerate(order):
                _schedule_ahead(pos)
                shard_cuts = lhotse.CutSet.from_shar(
                    fields={
                        "cuts": [self.cut_sources[shard_idx]],
                        "recording": [self.rec_sources[shard_idx]],
                    },
                    split_for_dataloading=False,
                    shuffle_shards=False,
                    stateful_shuffle=False,
                    seed=self.seed,
                    slice_length=self.slice_length,
                )
                for cut in shard_cuts:
                    yield cut
                pending.pop(pos, None)
        finally:
            stop_event.set()
            in_flight = []
            for fut in pending.values():
                if not fut.cancel():
                    in_flight.append(fut)
            if in_flight:
                futures_wait(in_flight, timeout=2.0)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)


def _stream_hf_url_to_stdout(
    url: str,
    *,
    opener_fn: Optional[Callable[[str, Dict[str, str], int, float], Any]] = None,
    hf_repo: Optional[str] = None,
    hf_file: Optional[str] = None,
    hf_revision: str = "main",
) -> None:
    """Stream a Hugging Face Hub URL to stdout with `hf_xet`/`Range` resume and bounded shard caching."""
    _suppress_hf_hub_output()
    headers = _get_hf_auth_headers()
    is_gzip = url.split("?", 1)[0].endswith(".gz")
    use_cache, cache_dir, max_cache_bytes, min_free_bytes, timeout, max_retries = (
        _get_hf_shar_cache_settings()
    )

    cached_fh = None
    if use_cache:
        try:
            cached_fh = _download_or_open_cached_hf_url(
                url,
                headers,
                cache_dir=cache_dir,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                timeout=timeout,
                max_retries=max_retries,
                opener_fn=opener_fn,
                hf_repo=hf_repo,
                hf_file=hf_file,
                hf_revision=hf_revision,
            )
        except OSError:
            cached_fh = None

    raw_source: Any = (
        cached_fh
        if cached_fh is not None
        else io.BufferedReader(
            _ResumableHTTPStream(
                url=url,
                headers=headers,
                start_offset=0,
                timeout=timeout,
                max_retries=max_retries,
                opener_fn=opener_fn,
            ),
            buffer_size=_HF_STREAM_CHUNK_BYTES,
        )
    )
    out = sys.stdout.buffer
    try:
        stream = gzip.GzipFile(fileobj=raw_source) if is_gzip else raw_source
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                out.write(chunk)
            out.flush()
        finally:
            if stream is not raw_source:
                stream.close()
    except BrokenPipeError:
        return
    finally:
        try:
            raw_source.close()
        except Exception:
            pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Internal HF streaming helper for Lhotse Shar.")
    parser.add_argument("--hf-repo", default=None, help="Optional HF dataset repo id.")
    parser.add_argument("--hf-file", default=None, help="Optional HF file path in repo.")
    parser.add_argument("--hf-revision", default="main", help="Optional HF revision.")
    parser.add_argument("--stream-hf-url", required=True, help="Resolve URL to stream to stdout.")
    _args = parser.parse_args()
    _stream_hf_url_to_stdout(
        _args.stream_hf_url,
        hf_repo=_args.hf_repo,
        hf_file=_args.hf_file,
        hf_revision=_args.hf_revision,
    )
