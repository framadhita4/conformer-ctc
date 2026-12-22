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
    adjust_trailing_period_bias,
    has_pnc_formatting,
)
from turboctc.preprocessing.text import (
    indonesian_words_to_numbers,
    normalize_indonesian_pnc_text,
    normalize_text_for_mode,
)


def _apply_pnc_to_texts(
    items: Sequence[Tuple[str, str]],
    restorer: Optional[BatchedPunctuationTruecaser],
    pnc_mode: str,
    text_mode: str,
    numbers_to_words: Optional[bool],
    cache_store: Optional[PncCacheStore],
    words_to_numbers: bool = False,
    strip_trailing_period_prob: float = 0.0,
    strip_incomplete_trailing_period: bool = False,
    period_bias_seed: int = 42,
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

    out: List[str] = []
    for (uid, _), txt in zip(items, restored):
        norm = normalize_text_for_mode(
            txt,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
            words_to_numbers=words_to_numbers,
        )
        if text_mode == "pnc" and (strip_incomplete_trailing_period or strip_trailing_period_prob > 0.0):
            norm, _ = adjust_trailing_period_bias(
                norm,
                utt_id=uid,
                strip_trailing_period_prob=strip_trailing_period_prob,
                strip_incomplete_trailing_period=strip_incomplete_trailing_period,
                seed=period_bias_seed,
            )
        out.append(norm)
    return out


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


def _make_batch_uploader(
    hf_repo: Optional[str],
    base_dir: str,
    hf_path_prefix: Optional[str],
    max_pending_uploads: int,
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    print(
        f"[Restore P&C] Target HF repo: {hf_repo}"
        + (f" (prefix: {hf_path_prefix})" if hf_path_prefix else ""),
        flush=True,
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


def _resolve_pnc_inputs(
    *,
    shar_dir: Optional[str],
    cuts_path: Optional[str],
    output_manifest: Optional[str],
    output_dir: Optional[str],
    uploader: Optional[HFShardUploader],
    hf_repo: Optional[str],
    hf_path_prefix: Optional[str],
    max_pending_uploads: int,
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
        print(
            f"[Restore P&C] Found {len(manifest_pairs)} CutSet manifest(s) matching {cuts_path}.",
            flush=True,
        )
        active_uploader = uploader or _make_batch_uploader(
            hf_repo,
            os.path.dirname(os.path.abspath(manifest_pairs[0][1])),
            hf_path_prefix,
            max_pending_uploads,
        )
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
        active_uploader = uploader or _make_batch_uploader(
            target_repo, work_dir, target_prefix, max_pending_uploads
        )
        print(f"[Restore P&C] Downloading HF Shar cut manifests from {hf_uri}...", flush=True)
        manifest_pairs, hf_rec_names = download_hf_shar_cuts_only(hf_uri, work_dir)
        print(
            f"[Restore P&C] Downloaded {len(manifest_pairs)} cut manifest(s) from {hf_uri}.",
            flush=True,
        )
        return manifest_pairs, resolved_sdirs, hf_rec_names, active_uploader, hf_tmp_dir

    if (uploader is not None or hf_repo) and len(resolved_sdirs) > 1:
        raise ValueError(
            "Uploading restored manifests supports one `shar_dir` per run to keep HF path prefixes unambiguous."
        )
    manifest_pairs = []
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
    upload_base = os.path.abspath(output_dir) if output_dir is not None else resolved_sdirs[0]
    active_uploader = uploader or _make_batch_uploader(
        hf_repo, upload_base, hf_path_prefix, max_pending_uploads
    )
    return manifest_pairs, resolved_sdirs, [], active_uploader, None


def _finalize_pnc_uploader(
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
    print(f"{log_prefix} Uploaded {uploaded_files} file(s) to HF.", flush=True)
    return uploaded_files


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
    words_to_numbers: bool = False,
    strip_trailing_period_prob: float = 0.0,
    strip_incomplete_trailing_period: bool = False,
    period_bias_seed: int = 42,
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

    eff_numbers_to_words = False if words_to_numbers else bool(numbers_to_words)
    t_start = time.monotonic()
    if restorer is None:
        print(
            f"[Restore P&C] Loading P&C model `{pnc_model}` "
            f"(mode={pnc_mode}, device={device or 'auto'}, dtype={dtype}, "
            f"batch_size={pnc_batch_size}, numbers_to_words={eff_numbers_to_words}, "
            f"words_to_numbers={words_to_numbers})...",
            flush=True,
        )
        active_restorer = BatchedPunctuationTruecaser(
            model_name=pnc_model,
            device=device,
            dtype=dtype,
            batch_size=pnc_batch_size,
            numbers_to_words=eff_numbers_to_words,
        )
        print(
            f"[Restore P&C] Model ready on {active_restorer.device} ({active_restorer.torch_dtype}).",
            flush=True,
        )
    else:
        active_restorer = restorer
        print(
            f"[Restore P&C] Starting P&C restoration (mode={pnc_mode}, batch_size={pnc_batch_size}, "
            f"numbers_to_words={eff_numbers_to_words}, words_to_numbers={words_to_numbers})...",
            flush=True,
        )
    if pnc_cache_db:
        print(f"[Restore P&C] Using P&C cache DB: {pnc_cache_db}", flush=True)
    cache_store = PncCacheStore(pnc_cache_db) if pnc_cache_db else None
    hf_tmp_dir: Optional[tempfile.TemporaryDirectory] = None

    try:
        (
            manifest_pairs,
            resolved_sdirs,
            hf_rec_names,
            active_uploader,
            hf_tmp_dir,
        ) = _resolve_pnc_inputs(
            shar_dir=shar_dir,
            cuts_path=cuts_path,
            output_manifest=output_manifest,
            output_dir=output_dir,
            uploader=uploader,
            hf_repo=hf_repo,
            hf_path_prefix=hf_path_prefix,
            max_pending_uploads=max_pending_uploads,
        )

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
                numbers_to_words=eff_numbers_to_words,
                cache_store=cache_store,
                words_to_numbers=words_to_numbers,
                strip_trailing_period_prob=strip_trailing_period_prob,
                strip_incomplete_trailing_period=strip_incomplete_trailing_period,
                period_bias_seed=period_bias_seed,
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

        uploaded_files = _finalize_pnc_uploader(
            active_uploader=active_uploader,
            shar_dir=shar_dir,
            resolved_sdirs=resolved_sdirs,
            manifest_pairs=manifest_pairs,
            hf_rec_names=hf_rec_names,
            updated_cuts=updated_cuts,
            kept_sec_updated=kept_sec_updated,
            log_prefix="[Restore P&C]",
        )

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


def adjust_pnc_for_lhotse_cuts(
    cuts_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    output_manifest: Optional[str] = None,
    output_dir: Optional[str] = None,
    words_to_numbers: bool = False,
    convert_single_digit: bool = False,
    strip_trailing_period_prob: float = 0.0,
    strip_incomplete_trailing_period: bool = True,
    period_bias_seed: int = 42,
    uploader: Optional[HFShardUploader] = None,
    hf_repo: Optional[str] = None,
    hf_path_prefix: Optional[str] = None,
    max_pending_uploads: int = 2,
) -> Dict[str, Any]:
    """Post-process existing P&C CutSet/Shar `cuts.*.jsonl*` without re-running the P&C model or rewriting audio `.tar`s.

    Supports:
    - Trailing `.` bias adjustment (`strip_incomplete_trailing_period`, deterministic `strip_trailing_period_prob`).
    - Indonesian spoken number words to Arabic digits (`words_to_numbers`, e.g. `'seribu sembilan ratus sembilan puluh'` -> `'1990'`).
    """
    lhotse, _ = _require_lhotse()
    if not cuts_path and not shar_dir:
        raise ValueError("Provide either `cuts_path` or `shar_dir`.")
    if not (0.0 <= float(strip_trailing_period_prob) <= 1.0):
        raise ValueError(
            f"strip_trailing_period_prob must be in [0.0, 1.0], got {strip_trailing_period_prob!r}."
        )

    t_start = time.monotonic()
    print(
        f"[Adjust P&C] Starting manifest adjustment "
        f"(words_to_numbers={words_to_numbers}, convert_single_digit={convert_single_digit}, "
        f"strip_incomplete_trailing_period={strip_incomplete_trailing_period}, "
        f"strip_trailing_period_prob={strip_trailing_period_prob}, seed={period_bias_seed})...",
        flush=True,
    )
    hf_tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    try:
        (
            manifest_pairs,
            resolved_sdirs,
            hf_rec_names,
            active_uploader,
            hf_tmp_dir,
        ) = _resolve_pnc_inputs(
            shar_dir=shar_dir,
            cuts_path=cuts_path,
            output_manifest=output_manifest,
            output_dir=output_dir,
            uploader=uploader,
            hf_repo=hf_repo,
            hf_path_prefix=hf_path_prefix,
            max_pending_uploads=max_pending_uploads,
        )

        total_cuts = 0
        updated_cuts = 0
        skipped_empty = 0
        trailing_period_before = 0
        trailing_period_after = 0
        stripped_incomplete = 0
        stripped_prob = 0
        words_to_numbers_changed = 0
        kept_sec_updated = 0.0

        for manifest_idx, (in_path, out_path) in enumerate(manifest_pairs, start=1):
            t_manifest = time.monotonic()
            manifest_label = f"[{manifest_idx}/{len(manifest_pairs)}] {os.path.basename(in_path)}"
            print(f"[Adjust P&C] {manifest_label} -> {out_path}...", flush=True)
            out_dir = os.path.dirname(os.path.abspath(out_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            tmp_path = (
                f"{out_path[:-9]}.tmp.jsonl.gz"
                if out_path.endswith(".jsonl.gz")
                else f"{out_path}.tmp"
            )
            with lhotse.CutSet.open_writer(tmp_path) as writer:
                for cut in lhotse.CutSet.from_jsonl_lazy(in_path):
                    total_cuts += 1
                    utt_id = _extract_cut_utt_id(cut)
                    orig_txt = _extract_cut_text(cut)
                    new_txt = normalize_indonesian_pnc_text(orig_txt, numbers_to_words=False)
                    if not new_txt:
                        skipped_empty += 1
                        continue

                    if new_txt.rstrip().endswith("."):
                        trailing_period_before += 1

                    if words_to_numbers:
                        itn_txt = indonesian_words_to_numbers(
                            new_txt, convert_single_digit=convert_single_digit
                        )
                        if itn_txt != new_txt:
                            words_to_numbers_changed += 1
                            new_txt = itn_txt

                    if strip_incomplete_trailing_period or strip_trailing_period_prob > 0.0:
                        new_txt, reason = adjust_trailing_period_bias(
                            new_txt,
                            utt_id=utt_id,
                            strip_trailing_period_prob=strip_trailing_period_prob,
                            strip_incomplete_trailing_period=strip_incomplete_trailing_period,
                            seed=period_bias_seed,
                        )
                        if reason == "incomplete":
                            stripped_incomplete += 1
                        elif reason == "prob":
                            stripped_prob += 1

                    if new_txt.rstrip().endswith("."):
                        trailing_period_after += 1

                    custom = dict(getattr(cut, "custom", None) or {})
                    custom.setdefault("raw_text", orig_txt)
                    custom.pop("token_ids", None)
                    cut.custom = custom
                    if getattr(cut, "supervisions", None):
                        for s_idx, sup in enumerate(cut.supervisions):
                            sup.text = new_txt if s_idx == 0 else ""
                    writer.write(cut)
                    updated_cuts += 1
                    kept_sec_updated += float(getattr(cut, "duration", 0.0) or 0.0)

            os.replace(tmp_path, out_path)
            if active_uploader is not None:
                active_uploader.enqueue(out_path, allow_delete=False)
                print(
                    f"[Adjust P&C] {manifest_label} wrote {out_path} "
                    f"({time.monotonic() - t_manifest:.1f}s); enqueued for HF upload.",
                    flush=True,
                )
            else:
                print(
                    f"[Adjust P&C] {manifest_label} wrote {out_path} "
                    f"({time.monotonic() - t_manifest:.1f}s).",
                    flush=True,
                )

        uploaded_files = _finalize_pnc_uploader(
            active_uploader=active_uploader,
            shar_dir=shar_dir,
            resolved_sdirs=resolved_sdirs,
            manifest_pairs=manifest_pairs,
            hf_rec_names=hf_rec_names,
            updated_cuts=updated_cuts,
            kept_sec_updated=kept_sec_updated,
            log_prefix="[Adjust P&C]",
        )

        print(
            f"[Adjust P&C] Done: manifests={len(manifest_pairs)}, total_cuts={total_cuts:,}, "
            f"updated_cuts={updated_cuts:,}, period={trailing_period_before:,}->{trailing_period_after:,} "
            f"(incomplete={stripped_incomplete:,}, prob={stripped_prob:,}), "
            f"words_to_numbers_changed={words_to_numbers_changed:,}, "
            f"elapsed={time.monotonic() - t_start:.1f}s",
            flush=True,
        )

        return {
            "manifests_updated": len(manifest_pairs),
            "total_cuts": total_cuts,
            "updated_cuts": updated_cuts,
            "skipped_empty": skipped_empty,
            "trailing_period_before": trailing_period_before,
            "trailing_period_after": trailing_period_after,
            "stripped_incomplete_period": stripped_incomplete,
            "stripped_prob_period": stripped_prob,
            "words_to_numbers_changed": words_to_numbers_changed,
            "uploaded_files": uploaded_files,
        }
    finally:
        if hf_tmp_dir is not None:
            hf_tmp_dir.cleanup()
