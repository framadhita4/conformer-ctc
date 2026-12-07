"""Lhotse lazy CutSet/Shar loading, DynamicBucketingSampler, and PyTorch Dataset."""

import glob
import gzip
import inspect
import json
import math
import os
import posixpath
import shlex
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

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
    url = hf_hub_url_fn(
        repo_id=repo_id,
        filename=rel_path,
        repo_type="dataset",
        revision=revision,
    )
    if not needs_auth:
        return url
    return (
        f"pipe:{shlex.quote(sys.executable)} -m turboctc.data.lhotse "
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
    try:
        import huggingface_hub as hf_hub
    except ImportError as exc:
        raise ImportError(
            "`huggingface_hub` is required to stream Lhotse Shar shards from `hf://` URIs."
        ) from exc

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
):
    """Load a Lhotse `CutSet` lazily from Shar shards (single or comma-separated), CutSet JSONL(.gz), or Recording+Supervision manifests."""
    lhotse, _ = _require_lhotse()
    CutSet = lhotse.CutSet

    if shar_dir is not None or shar_fields is not None:
        if shar_fields is not None:
            cuts = CutSet.from_shar(
                fields=shar_fields,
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
                    resolved_fields, _ = resolve_hf_shar_fields(location)
                    return CutSet.from_shar(
                        fields=resolved_fields,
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
):
    """Build Lhotse `DynamicBucketingSampler` with safe handling for small datasets."""
    _, DynamicBucketingSampler = _require_lhotse()

    effective_bins = duration_bins
    effective_num_buckets = num_buckets

    if effective_bins is None:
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
    sampler = build_lhotse_dynamic_sampler(
        cuts,
        max_duration=max_duration,
        num_buckets=num_buckets,
        shuffle=shuffle,
        buffer_size=buffer_size,
        rank=rank,
        world_size=max(1, world_size),
        seed=seed,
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


def _stream_hf_url_to_stdout(url: str) -> None:
    """Stream an authenticated Hugging Face Hub URL to stdout (gunzipping `.gz` manifests)."""
    headers: Dict[str, str] = {}
    try:
        from huggingface_hub import get_token

        token = get_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    except Exception:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    is_gzip = url.split("?", 1)[0].endswith(".gz")
    with urllib.request.urlopen(req, timeout=120) as resp:
        stream = gzip.GzipFile(fileobj=resp) if is_gzip else resp
        out = sys.stdout.buffer
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            out.write(chunk)
        out.flush()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Internal HF streaming helper for Lhotse Shar.")
    parser.add_argument("--stream-hf-url", required=True, help="Resolve URL to stream to stdout.")
    _args = parser.parse_args()
    _stream_hf_url_to_stdout(_args.stream_hf_url)
