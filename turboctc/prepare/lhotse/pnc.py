"""Punctuation & capitalization restoration for existing Lhotse CutSets and Shar manifests."""

import glob
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from turboctc.data.lhotse import (
    _extract_cut_text,
    _extract_cut_utt_id,
    _extract_shar_shard_key,
    _require_lhotse,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    download_hf_shar_cuts_only,
    is_hf_shar_uri,
    parse_hf_shar_uri,
)
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.shar import _maybe_create_uploader, _write_shar_index_file
from turboctc.prepare.pnc import (
    DEFAULT_PNC_MODEL,
    BatchedPunctuationTruecaser,
    PncCacheStore,
    has_pnc_formatting,
)
from turboctc.preprocessing.text import normalize_text_for_mode


def _apply_pnc_to_texts(
    items: Sequence[Tuple[str, str]],
    restorer: Optional[BatchedPunctuationTruecaser],
    pnc_mode: str,
    text_mode: str,
    numbers_to_words: Optional[bool],
    cache_store: Optional[PncCacheStore],
) -> List[str]:
    """Restore P&C where requested (`none`, `always`, `if_missing`) and normalize for `text_mode`."""
    if pnc_mode not in ("none", "always", "if_missing"):
        raise ValueError(f"Unsupported pnc_mode={pnc_mode!r}; expected 'none', 'always', or 'if_missing'.")

    raw_texts = [txt for _, txt in items]
    if restorer is not None and pnc_mode != "none":
        if pnc_mode == "always":
            restored = restorer.restore_with_cache(items, cache_store=cache_store)
        else:
            to_restore_idx = [i for i, txt in enumerate(raw_texts) if not has_pnc_formatting(txt)]
            restored = list(raw_texts)
            if to_restore_idx:
                sub_items = [items[i] for i in to_restore_idx]
                sub_out = restorer.restore_with_cache(sub_items, cache_store=cache_store)
                for idx, val in zip(to_restore_idx, sub_out):
                    restored[idx] = val
    else:
        restored = raw_texts

    return [
        normalize_text_for_mode(txt, text_mode=text_mode, numbers_to_words=numbers_to_words)
        for txt in restored
    ]


def _build_restorer_and_cache(
    pnc_mode: str,
    pnc_model: str,
    pnc_cache_db: Optional[str],
    pnc_batch_size: int,
    pnc_device: Optional[str],
    pnc_dtype: str,
    numbers_to_words: bool,
) -> Tuple[Optional[BatchedPunctuationTruecaser], Optional[PncCacheStore]]:
    if pnc_mode == "none":
        return None, None
    restorer = BatchedPunctuationTruecaser(
        model_name=pnc_model,
        device=pnc_device,
        dtype=pnc_dtype,
        batch_size=pnc_batch_size,
        numbers_to_words=numbers_to_words,
    )
    cache_store = PncCacheStore(pnc_cache_db) if pnc_cache_db else None
    return restorer, cache_store


def _build_restore_uploader(
    hf_repo: Optional[str],
    hf_path_prefix: Optional[str],
    shar_dir: Optional[str],
    fallback_path: Optional[str],
    max_pending_uploads: int = 2,
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    resolved_sdirs = _resolve_shar_dirs(shar_dir) if shar_dir else []
    base_dir = (
        resolved_sdirs[0]
        if resolved_sdirs
        else os.path.dirname(os.path.abspath(fallback_path or "."))
    )
    uploader = _maybe_create_uploader(
        hf_repo=hf_repo,
        output_dir=base_dir,
        hf_path_prefix=hf_path_prefix,
        delete_after_upload=False,
        max_pending_uploads=max_pending_uploads,
    )
    if uploader is not None:
        uploader.batch_commit = True
    return uploader


def restore_pnc_for_lhotse_cuts(
    cuts_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    output_manifest: Optional[str] = None,
    output_dir: Optional[str] = None,
    restorer: Optional[BatchedPunctuationTruecaser] = None,
    pnc_model: str = DEFAULT_PNC_MODEL,
    pnc_mode: str = "always",
    pnc_cache_db: Optional[str] = None,
    pnc_batch_size: int = 128,
    numbers_to_words: bool = True,
    device: Optional[str] = None,
    dtype: str = "auto",
    uploader: Optional[HFShardUploader] = None,
    hf_repo: Optional[str] = None,
    hf_path_prefix: Optional[str] = None,
    max_pending_uploads: int = 2,
) -> Dict[str, Any]:
    """Restore P&C + spoken numbers in Lhotse CutSet or Shar `cuts.*.jsonl*` (local or `hf://`) without rewriting audio `.tar`s."""
    lhotse, _ = _require_lhotse()
    if not cuts_path and not shar_dir:
        raise ValueError("Provide either `cuts_path` or `shar_dir`.")

    t_start = time.monotonic()
    if restorer is None:
        print(
            f"[Restore P&C] Loading P&C model `{pnc_model}` "
            f"(mode={pnc_mode}, device={device or 'auto'}, dtype={dtype}, "
            f"batch_size={pnc_batch_size}, numbers_to_words={numbers_to_words})...",
            flush=True,
        )
        active_restorer = BatchedPunctuationTruecaser(
            model_name=pnc_model,
            device=device,
            dtype=dtype,
            batch_size=pnc_batch_size,
            numbers_to_words=numbers_to_words,
        )
        print(
            f"[Restore P&C] Model ready on {active_restorer.device} ({active_restorer.torch_dtype}).",
            flush=True,
        )
    else:
        active_restorer = restorer
        print(
            f"[Restore P&C] Starting P&C restoration (mode={pnc_mode}, batch_size={pnc_batch_size}, "
            f"numbers_to_words={numbers_to_words})...",
            flush=True,
        )
    if pnc_cache_db:
        print(f"[Restore P&C] Using P&C cache DB: {pnc_cache_db}", flush=True)
    cache_store = PncCacheStore(pnc_cache_db) if pnc_cache_db else None
    resolved_sdirs: List[str] = []
    hf_tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    hf_rec_names: List[str] = []
    active_uploader = uploader

    try:
        if shar_dir is not None:
            manifest_pairs: List[Tuple[str, str]] = []
            resolved_sdirs = _resolve_shar_dirs(shar_dir)
            if not resolved_sdirs:
                raise FileNotFoundError(f"No Lhotse Shar directory matched: {shar_dir}")
            hf_sdirs = [s for s in resolved_sdirs if is_hf_shar_uri(s)]
            if hf_sdirs:
                if len(resolved_sdirs) > 1:
                    raise ValueError(
                        "Restoring P&C from `hf://` supports one `shar_dir` URI per run."
                    )
                hf_uri = hf_sdirs[0]
                src_repo, src_subdir, _ = parse_hf_shar_uri(hf_uri)
                if output_dir is not None:
                    work_dir = os.path.abspath(output_dir)
                    os.makedirs(work_dir, exist_ok=True)
                else:
                    hf_tmp_dir = tempfile.TemporaryDirectory(prefix="turboctc_pnc_")
                    work_dir = hf_tmp_dir.name

                target_repo = hf_repo or (src_repo if output_dir is None else None)
                target_prefix = hf_path_prefix if hf_repo else (src_subdir or None)
                if active_uploader is None and target_repo:
                    print(
                        f"[Restore P&C] Target HF repo: {target_repo}"
                        + (f" (prefix: {target_prefix})" if target_prefix else ""),
                        flush=True,
                    )
                    active_uploader = _maybe_create_uploader(
                        hf_repo=target_repo,
                        output_dir=work_dir,
                        hf_path_prefix=target_prefix,
                        delete_after_upload=False,
                        max_pending_uploads=max_pending_uploads,
                    )
                    if active_uploader is not None:
                        active_uploader.batch_commit = True
                print(f"[Restore P&C] Downloading HF Shar cut manifests from {hf_uri}...", flush=True)
                manifest_pairs, hf_rec_names = download_hf_shar_cuts_only(hf_uri, work_dir)
                print(
                    f"[Restore P&C] Downloaded {len(manifest_pairs)} cut manifest(s) from {hf_uri}.",
                    flush=True,
                )
            else:
                if (active_uploader is not None or hf_repo) and len(resolved_sdirs) > 1:
                    raise ValueError(
                        "Uploading restored manifests supports one `shar_dir` per run to keep HF path prefixes unambiguous."
                    )
                for sdir in resolved_sdirs:
                    found = sorted(glob.glob(os.path.join(sdir, "cuts*.jsonl*")))
                    if not found:
                        raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {sdir}")
                    for p in found:
                        out_p = (
                            os.path.join(os.path.abspath(output_dir), os.path.basename(p))
                            if output_dir is not None
                            else p
                        )
                        manifest_pairs.append((p, out_p))
                print(
                    f"[Restore P&C] Found {len(manifest_pairs)} local Shar cut manifest(s) "
                    f"across {len(resolved_sdirs)} director(y/ies).",
                    flush=True,
                )
                if active_uploader is None and hf_repo:
                    print(
                        f"[Restore P&C] Target HF repo: {hf_repo}"
                        + (f" (prefix: {hf_path_prefix})" if hf_path_prefix else ""),
                        flush=True,
                    )
                    upload_base = os.path.abspath(output_dir) if output_dir is not None else resolved_sdirs[0]
                    active_uploader = _maybe_create_uploader(
                        hf_repo=hf_repo,
                        output_dir=upload_base,
                        hf_path_prefix=hf_path_prefix,
                        delete_after_upload=False,
                        max_pending_uploads=max_pending_uploads,
                    )
                    if active_uploader is not None:
                        active_uploader.batch_commit = True
        else:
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
            print(
                f"[Restore P&C] Found {len(manifest_pairs)} CutSet manifest(s) matching {cuts_path}.",
                flush=True,
            )
            if active_uploader is None and hf_repo:
                print(
                    f"[Restore P&C] Target HF repo: {hf_repo}"
                    + (f" (prefix: {hf_path_prefix})" if hf_path_prefix else ""),
                    flush=True,
                )
                fallback_base = os.path.dirname(os.path.abspath(manifest_pairs[0][1]))
                active_uploader = _maybe_create_uploader(
                    hf_repo=hf_repo,
                    output_dir=fallback_base,
                    hf_path_prefix=hf_path_prefix,
                    delete_after_upload=False,
                    max_pending_uploads=max_pending_uploads,
                )
                if active_uploader is not None:
                    active_uploader.batch_commit = True

        total_cuts = 0
        updated_cuts = 0
        skipped_empty = 0
        kept_sec_updated = 0.0
        eff_batch = max(16384, int(pnc_batch_size) * 32)

        def _flush_cut_batch(buf: List[Any], writer, manifest_label: str) -> None:
            nonlocal updated_cuts, skipped_empty, kept_sec_updated
            if not buf:
                return
            items = [(_extract_cut_utt_id(c), _extract_cut_text(c)) for c in buf]
            out_texts = _apply_pnc_to_texts(
                items=items,
                restorer=active_restorer,
                pnc_mode=pnc_mode,
                text_mode="pnc",
                numbers_to_words=numbers_to_words,
                cache_store=cache_store,
            )
            for cut, (_, orig_txt), new_txt in zip(buf, items, out_texts):
                if not new_txt:
                    skipped_empty += 1
                    continue
                custom = dict(getattr(cut, "custom", None) or {})
                custom.setdefault("raw_text", orig_txt)
                custom["has_pnc"] = True
                custom.pop("token_ids", None)
                cut.custom = custom
                if getattr(cut, "supervisions", None):
                    for s_idx, sup in enumerate(cut.supervisions):
                        sup.text = new_txt if s_idx == 0 else ""
                writer.write(cut)
                updated_cuts += 1
                kept_sec_updated += float(getattr(cut, "duration", 0.0) or 0.0)
            buf.clear()
            print(
                f"[Restore P&C]   {manifest_label}: processed {total_cuts:,} cuts "
                f"(updated={updated_cuts:,}, skipped_empty={skipped_empty:,}, "
                f"{kept_sec_updated / 3600.0:.2f}h, {time.monotonic() - t_start:.1f}s)",
                flush=True,
            )

        for manifest_idx, (in_path, out_path) in enumerate(manifest_pairs, start=1):
            t_manifest = time.monotonic()
            manifest_label = f"[{manifest_idx}/{len(manifest_pairs)}] {os.path.basename(in_path)}"
            print(f"[Restore P&C] {manifest_label} -> {out_path}...", flush=True)
            out_dir = os.path.dirname(os.path.abspath(out_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            tmp_path = (
                f"{out_path[:-9]}.tmp.jsonl.gz"
                if out_path.endswith(".jsonl.gz")
                else f"{out_path}.tmp"
            )
            cut_buf: List[Any] = []
            with lhotse.CutSet.open_writer(tmp_path) as writer:
                for cut in lhotse.CutSet.from_jsonl_lazy(in_path):
                    total_cuts += 1
                    cut_buf.append(cut)
                    if len(cut_buf) >= eff_batch:
                        _flush_cut_batch(cut_buf, writer, manifest_label)
                _flush_cut_batch(cut_buf, writer, manifest_label)
            os.replace(tmp_path, out_path)
            if active_uploader is not None:
                active_uploader.enqueue(out_path, allow_delete=False)
                print(
                    f"[Restore P&C] {manifest_label} wrote {out_path} "
                    f"({time.monotonic() - t_manifest:.1f}s); enqueued for HF upload.",
                    flush=True,
                )
            else:
                print(
                    f"[Restore P&C] {manifest_label} wrote {out_path} "
                    f"({time.monotonic() - t_manifest:.1f}s).",
                    flush=True,
                )

        uploaded_files = 0
        if active_uploader is not None:
            print("[Restore P&C] Finalizing HF upload (waiting for pending uploads)...", flush=True)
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
                        idx_file = _write_shar_index_file(
                            output_dir=meta_tmp,
                            audio_format="flac",
                            kept_cuts=updated_cuts,
                            kept_sec=kept_sec_updated,
                            cut_names=cut_names,
                            rec_names=rec_names,
                        )
                        extra.append(idx_file)
                    active_uploader.close(extra_files=extra)
            else:
                active_uploader.close()
            uploaded_files = len(active_uploader.uploaded_files)
            print(f"[Restore P&C] Uploaded {uploaded_files} file(s) to HF.", flush=True)

        print(
            f"[Restore P&C] Done: manifests={len(manifest_pairs)}, total_cuts={total_cuts:,}, "
            f"updated_cuts={updated_cuts:,}, skipped_empty={skipped_empty:,}, "
            f"duration={kept_sec_updated / 3600.0:.2f}h, uploaded={uploaded_files}, "
            f"elapsed={time.monotonic() - t_start:.1f}s",
            flush=True,
        )

        return {
            "manifests_updated": len(manifest_pairs),
            "total_cuts": total_cuts,
            "updated_cuts": updated_cuts,
            "skipped_empty": skipped_empty,
            "uploaded_files": uploaded_files,
        }
    finally:
        if cache_store is not None:
            cache_store.close()
        if hf_tmp_dir is not None:
            hf_tmp_dir.cleanup()
