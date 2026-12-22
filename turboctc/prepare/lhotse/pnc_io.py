"""Manifest resolution, cut rewriting, and HF upload helpers for Lhotse P&C passes."""

import glob
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from turboctc.data.lhotse import (
    _extract_shar_shard_key,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    download_hf_shar_cuts_only,
    is_hf_shar_uri,
    parse_hf_shar_uri,
)
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.shar import _write_shar_index_file


def make_batch_uploader(
    hf_repo: Optional[str],
    base_dir: str,
    hf_path_prefix: Optional[str],
    max_pending_uploads: int,
    uploader_factory: Callable[..., Optional[HFShardUploader]],
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    print(
        f"[Restore P&C] Target HF repo: {hf_repo}"
        + (f" (prefix: {hf_path_prefix})" if hf_path_prefix else ""),
        flush=True,
    )
    uploader = uploader_factory(
        hf_repo=hf_repo,
        output_dir=base_dir,
        hf_path_prefix=hf_path_prefix,
        delete_after_upload=False,
        max_pending_uploads=max_pending_uploads,
    )
    if uploader is not None:
        uploader.batch_commit = True
    return uploader


def resolve_pnc_inputs(
    *,
    shar_dir: Optional[str],
    cuts_path: Optional[str],
    output_manifest: Optional[str],
    output_dir: Optional[str],
    uploader: Optional[HFShardUploader],
    hf_repo: Optional[str],
    hf_path_prefix: Optional[str],
    max_pending_uploads: int,
    uploader_factory: Callable[..., Optional[HFShardUploader]],
) -> Tuple[
    List[Tuple[str, str]],
    List[str],
    List[str],
    Optional[HFShardUploader],
    Optional[tempfile.TemporaryDirectory],
]:
    if shar_dir is None:
        assert cuts_path is not None
        resolved = _resolve_manifest_paths(cuts_path)
        if not resolved:
            raise FileNotFoundError(f"No Lhotse CutSet manifest matched: {cuts_path}")
        if output_manifest is not None:
            if len(resolved) > 1:
                raise ValueError("`output_manifest` is only supported when restoring a single `cuts_path` file.")
            manifest_pairs = [(resolved[0], output_manifest)]
        else:
            manifest_pairs = [(p, p) for p in resolved]
        print(f"[Restore P&C] Found {len(manifest_pairs)} CutSet manifest(s) matching {cuts_path}.", flush=True)
        base_dir = os.path.dirname(os.path.abspath(manifest_pairs[0][1]))
        active_uploader = uploader or make_batch_uploader(hf_repo, base_dir, hf_path_prefix, max_pending_uploads, uploader_factory)
        return manifest_pairs, [], [], active_uploader, None

    resolved_sdirs = _resolve_shar_dirs(shar_dir)
    if not resolved_sdirs:
        raise FileNotFoundError(f"No Lhotse Shar directory matched: {shar_dir}")

    hf_sdirs = [s for s in resolved_sdirs if is_hf_shar_uri(s)]
    if hf_sdirs:
        if len(resolved_sdirs) > 1:
            raise ValueError("Restoring P&C from `hf://` supports one `shar_dir` URI per run.")
        hf_uri = hf_sdirs[0]
        src_repo, src_subdir, _ = parse_hf_shar_uri(hf_uri)
        hf_tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        if output_dir is not None:
            work_dir = os.path.abspath(output_dir)
            os.makedirs(work_dir, exist_ok=True)
        else:
            hf_tmp_dir = tempfile.TemporaryDirectory(prefix="turboctc_pnc_")
            work_dir = hf_tmp_dir.name

        target_repo = hf_repo or (src_repo if output_dir is None else None)
        target_prefix = hf_path_prefix if hf_repo else (src_subdir or None)
        active_uploader = uploader or make_batch_uploader(target_repo, work_dir, target_prefix, max_pending_uploads, uploader_factory)
        print(f"[Restore P&C] Downloading HF Shar cut manifests from {hf_uri}...", flush=True)
        manifest_pairs, hf_rec_names = download_hf_shar_cuts_only(hf_uri, work_dir)
        print(f"[Restore P&C] Downloaded {len(manifest_pairs)} cut manifest(s) from {hf_uri}.", flush=True)
        return manifest_pairs, resolved_sdirs, hf_rec_names, active_uploader, hf_tmp_dir

    if (uploader is not None or hf_repo) and len(resolved_sdirs) > 1:
        raise ValueError("Uploading restored manifests supports one `shar_dir` per run to keep HF path prefixes unambiguous.")
    manifest_pairs = []
    for sdir in resolved_sdirs:
        found = sorted(glob.glob(os.path.join(sdir, "cuts*.jsonl*")))
        if not found:
            raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {sdir}")
        for p in found:
            out_p = os.path.join(os.path.abspath(output_dir), os.path.basename(p)) if output_dir is not None else p
            manifest_pairs.append((p, out_p))
    print(f"[Restore P&C] Found {len(manifest_pairs)} local Shar cut manifest(s) across {len(resolved_sdirs)} director(y/ies).", flush=True)
    upload_base = os.path.abspath(output_dir) if output_dir is not None else resolved_sdirs[0]
    active_uploader = uploader or make_batch_uploader(hf_repo, upload_base, hf_path_prefix, max_pending_uploads, uploader_factory)
    return manifest_pairs, resolved_sdirs, [], active_uploader, None


def finalize_pnc_uploader(
    *,
    active_uploader: Optional[HFShardUploader],
    shar_dir: Optional[str],
    resolved_sdirs: List[str],
    manifest_pairs: List[Tuple[str, str]],
    hf_rec_names: List[str],
    updated_cuts: int,
    kept_sec_updated: float,
    log_prefix: str,
) -> int:
    if active_uploader is None:
        return 0
    print(f"{log_prefix} Finalizing HF upload (waiting for pending uploads)...", flush=True)
    extra: List[str] = []
    if shar_dir is not None and len(resolved_sdirs) == 1:
        cut_names = [os.path.basename(out_p) for _, out_p in manifest_pairs]
        rec_names = (
            hf_rec_names
            if hf_rec_names and len(hf_rec_names) == len(cut_names)
            else [
                f"recording.{key}.tar"
                for name in cut_names
                if (key := _extract_shar_shard_key(name, "cuts")) is not None
            ]
        )
        with tempfile.TemporaryDirectory() as meta_tmp:
            if len(rec_names) == len(cut_names) and cut_names:
                extra.append(
                    _write_shar_index_file(
                        output_dir=meta_tmp, audio_format="flac", kept_cuts=updated_cuts,
                        kept_sec=kept_sec_updated, cut_names=cut_names, rec_names=rec_names,
                    )
                )
            active_uploader.close(extra_files=extra)
    else:
        active_uploader.close()
    uploaded_files = len(active_uploader.uploaded_files)
    print(f"{log_prefix} Uploaded {uploaded_files} file(s) to HF.", flush=True)
    return uploaded_files


def update_cut_text(cut: Any, orig_txt: str, new_txt: str, *, set_has_pnc: bool = False) -> None:
    custom = dict(getattr(cut, "custom", None) or {})
    custom.setdefault("raw_text", orig_txt)
    if set_has_pnc:
        custom["has_pnc"] = True
    custom.pop("token_ids", None)
    cut.custom = custom
    if getattr(cut, "supervisions", None):
        for s_idx, sup in enumerate(cut.supervisions):
            sup.text = new_txt if s_idx == 0 else ""


def rewrite_manifest_cuts(
    lhotse: Any,
    manifest_pairs: List[Tuple[str, str]],
    process_fn: Callable[[Any, Any, str], None],
    *,
    active_uploader: Optional[HFShardUploader],
    log_prefix: str,
) -> None:
    """Atomically rewrite each `(in_path, out_path)` CutSet manifest via `process_fn(in_cut_iter, writer, label)`."""
    for manifest_idx, (in_path, out_path) in enumerate(manifest_pairs, start=1):
        t_manifest = time.monotonic()
        label = f"[{manifest_idx}/{len(manifest_pairs)}] {os.path.basename(in_path)}"
        print(f"{log_prefix} {label} -> {out_path}...", flush=True)
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_path = f"{out_path[:-9]}.tmp.jsonl.gz" if out_path.endswith(".jsonl.gz") else f"{out_path}.tmp"
        with lhotse.CutSet.open_writer(tmp_path) as writer:
            process_fn(lhotse.CutSet.from_jsonl_lazy(in_path), writer, label)
        os.replace(tmp_path, out_path)
        suffix = "; enqueued for HF upload." if active_uploader is not None else "."
        if active_uploader is not None:
            active_uploader.enqueue(out_path, allow_delete=False)
        print(f"{log_prefix} {label} wrote {out_path} ({time.monotonic() - t_manifest:.1f}s){suffix}", flush=True)
