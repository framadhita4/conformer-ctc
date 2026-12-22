"""Punctuation & capitalization restoration and adjustment for Lhotse CutSets and Shar manifests."""

import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from turboctc.data.lhotse import _extract_cut_text, _extract_cut_utt_id, _require_lhotse
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.pnc_io import (
    finalize_pnc_uploader,
    resolve_pnc_inputs,
    rewrite_manifest_cuts,
    update_cut_text,
)
from turboctc.prepare.lhotse.shar import _maybe_create_uploader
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
                sub_out = restorer.restore_with_cache([items[i] for i in to_restore_idx], cache_store=cache_store)
                for idx, val in zip(to_restore_idx, sub_out):
                    restored[idx] = val
    else:
        restored = raw_texts

    out: List[str] = []
    for (uid, _), txt in zip(items, restored):
        norm = normalize_text_for_mode(
            txt, text_mode=text_mode, numbers_to_words=numbers_to_words, words_to_numbers=words_to_numbers
        )
        if text_mode == "pnc" and (strip_incomplete_trailing_period or strip_trailing_period_prob > 0.0):
            norm, _ = adjust_trailing_period_bias(
                norm, utt_id=uid, strip_trailing_period_prob=strip_trailing_period_prob,
                strip_incomplete_trailing_period=strip_incomplete_trailing_period, seed=period_bias_seed,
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
        model_name=pnc_model, device=pnc_device, dtype=pnc_dtype,
        batch_size=pnc_batch_size, numbers_to_words=numbers_to_words,
    )
    return restorer, (PncCacheStore(pnc_cache_db) if pnc_cache_db else None)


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
    """Restore P&C + spoken numbers in Lhotse CutSet or Shar `cuts.*.jsonl*` (local or `hf://`)."""
    lhotse, _ = _require_lhotse()
    if not cuts_path and not shar_dir:
        raise ValueError("Provide either `cuts_path` or `shar_dir`.")

    eff_numbers_to_words = False if words_to_numbers else bool(numbers_to_words)
    t_start = time.monotonic()
    if restorer is None:
        print(
            f"[Restore P&C] Loading P&C model `{pnc_model}` (mode={pnc_mode}, device={device or 'auto'}, "
            f"dtype={dtype}, batch_size={pnc_batch_size}, numbers_to_words={eff_numbers_to_words}, "
            f"words_to_numbers={words_to_numbers})...",
            flush=True,
        )
        active_restorer = BatchedPunctuationTruecaser(
            model_name=pnc_model, device=device, dtype=dtype,
            batch_size=pnc_batch_size, numbers_to_words=eff_numbers_to_words,
        )
        print(f"[Restore P&C] Model ready on {active_restorer.device} ({active_restorer.torch_dtype}).", flush=True)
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
        manifest_pairs, resolved_sdirs, hf_rec_names, active_uploader, hf_tmp_dir = resolve_pnc_inputs(
            shar_dir=shar_dir, cuts_path=cuts_path, output_manifest=output_manifest, output_dir=output_dir,
            uploader=uploader, hf_repo=hf_repo, hf_path_prefix=hf_path_prefix,
            max_pending_uploads=max_pending_uploads, uploader_factory=_maybe_create_uploader,
        )
        total_cuts = updated_cuts = skipped_empty = 0
        kept_sec_updated = 0.0
        eff_batch = max(16384, int(pnc_batch_size) * 32)

        def _flush_batch(buf: List[Any], writer: Any, label: str) -> None:
            nonlocal updated_cuts, skipped_empty, kept_sec_updated
            if not buf:
                return
            items = [(_extract_cut_utt_id(c), _extract_cut_text(c)) for c in buf]
            out_texts = _apply_pnc_to_texts(
                items=items, restorer=active_restorer, pnc_mode=pnc_mode, text_mode="pnc",
                numbers_to_words=eff_numbers_to_words, cache_store=cache_store,
                words_to_numbers=words_to_numbers, strip_trailing_period_prob=strip_trailing_period_prob,
                strip_incomplete_trailing_period=strip_incomplete_trailing_period, period_bias_seed=period_bias_seed,
            )
            for cut, (_, orig_txt), new_txt in zip(buf, items, out_texts):
                if not new_txt:
                    skipped_empty += 1
                    continue
                update_cut_text(cut, orig_txt, new_txt, set_has_pnc=True)
                writer.write(cut)
                updated_cuts += 1
                kept_sec_updated += float(getattr(cut, "duration", 0.0) or 0.0)
            buf.clear()
            print(
                f"[Restore P&C]   {label}: processed {total_cuts:,} cuts "
                f"(updated={updated_cuts:,}, skipped_empty={skipped_empty:,}, "
                f"{kept_sec_updated / 3600.0:.2f}h, {time.monotonic() - t_start:.1f}s)",
                flush=True,
            )

        def _process_manifest(cuts_iter: Any, writer: Any, label: str) -> None:
            nonlocal total_cuts
            buf: List[Any] = []
            for cut in cuts_iter:
                total_cuts += 1
                buf.append(cut)
                if len(buf) >= eff_batch:
                    _flush_batch(buf, writer, label)
            _flush_batch(buf, writer, label)

        rewrite_manifest_cuts(lhotse, manifest_pairs, _process_manifest, active_uploader=active_uploader, log_prefix="[Restore P&C]")
        uploaded_files = finalize_pnc_uploader(
            active_uploader=active_uploader, shar_dir=shar_dir, resolved_sdirs=resolved_sdirs,
            manifest_pairs=manifest_pairs, hf_rec_names=hf_rec_names,
            updated_cuts=updated_cuts, kept_sec_updated=kept_sec_updated, log_prefix="[Restore P&C]",
        )
        print(
            f"[Restore P&C] Done: manifests={len(manifest_pairs)}, total_cuts={total_cuts:,}, "
            f"updated_cuts={updated_cuts:,}, skipped_empty={skipped_empty:,}, "
            f"duration={kept_sec_updated / 3600.0:.2f}h, uploaded={uploaded_files}, "
            f"elapsed={time.monotonic() - t_start:.1f}s",
            flush=True,
        )
        return {
            "manifests_updated": len(manifest_pairs), "total_cuts": total_cuts,
            "updated_cuts": updated_cuts, "skipped_empty": skipped_empty, "uploaded_files": uploaded_files,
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
    """Post-process existing P&C CutSet/Shar `cuts.*.jsonl*` without re-running the P&C model."""
    lhotse, _ = _require_lhotse()
    if not cuts_path and not shar_dir:
        raise ValueError("Provide either `cuts_path` or `shar_dir`.")
    if not (0.0 <= float(strip_trailing_period_prob) <= 1.0):
        raise ValueError(f"strip_trailing_period_prob must be in [0.0, 1.0], got {strip_trailing_period_prob!r}.")

    t_start = time.monotonic()
    print(
        f"[Adjust P&C] Starting manifest adjustment (words_to_numbers={words_to_numbers}, "
        f"convert_single_digit={convert_single_digit}, strip_incomplete_trailing_period={strip_incomplete_trailing_period}, "
        f"strip_trailing_period_prob={strip_trailing_period_prob}, seed={period_bias_seed})...",
        flush=True,
    )
    hf_tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    try:
        manifest_pairs, resolved_sdirs, hf_rec_names, active_uploader, hf_tmp_dir = resolve_pnc_inputs(
            shar_dir=shar_dir, cuts_path=cuts_path, output_manifest=output_manifest, output_dir=output_dir,
            uploader=uploader, hf_repo=hf_repo, hf_path_prefix=hf_path_prefix,
            max_pending_uploads=max_pending_uploads, uploader_factory=_maybe_create_uploader,
        )
        counters = {
            "total_cuts": 0, "updated_cuts": 0, "skipped_empty": 0,
            "trailing_period_before": 0, "trailing_period_after": 0,
            "stripped_incomplete_period": 0, "stripped_prob_period": 0, "words_to_numbers_changed": 0,
        }
        kept_sec_updated = 0.0

        def _process_manifest(cuts_iter: Any, writer: Any, _label: str) -> None:
            nonlocal kept_sec_updated
            for cut in cuts_iter:
                counters["total_cuts"] += 1
                orig_txt = _extract_cut_text(cut)
                new_txt = normalize_indonesian_pnc_text(orig_txt, numbers_to_words=False)
                if not new_txt:
                    counters["skipped_empty"] += 1
                    continue
                if new_txt.rstrip().endswith("."):
                    counters["trailing_period_before"] += 1
                if words_to_numbers:
                    itn_txt = indonesian_words_to_numbers(new_txt, convert_single_digit=convert_single_digit)
                    if itn_txt != new_txt:
                        counters["words_to_numbers_changed"] += 1
                        new_txt = itn_txt
                if strip_incomplete_trailing_period or strip_trailing_period_prob > 0.0:
                    new_txt, reason = adjust_trailing_period_bias(
                        new_txt, utt_id=_extract_cut_utt_id(cut),
                        strip_trailing_period_prob=strip_trailing_period_prob,
                        strip_incomplete_trailing_period=strip_incomplete_trailing_period, seed=period_bias_seed,
                    )
                    if reason == "incomplete":
                        counters["stripped_incomplete_period"] += 1
                    elif reason == "prob":
                        counters["stripped_prob_period"] += 1
                if new_txt.rstrip().endswith("."):
                    counters["trailing_period_after"] += 1

                update_cut_text(cut, orig_txt, new_txt)
                writer.write(cut)
                counters["updated_cuts"] += 1
                kept_sec_updated += float(getattr(cut, "duration", 0.0) or 0.0)

        rewrite_manifest_cuts(lhotse, manifest_pairs, _process_manifest, active_uploader=active_uploader, log_prefix="[Adjust P&C]")
        uploaded_files = finalize_pnc_uploader(
            active_uploader=active_uploader, shar_dir=shar_dir, resolved_sdirs=resolved_sdirs,
            manifest_pairs=manifest_pairs, hf_rec_names=hf_rec_names,
            updated_cuts=counters["updated_cuts"], kept_sec_updated=kept_sec_updated, log_prefix="[Adjust P&C]",
        )
        print(
            f"[Adjust P&C] Done: manifests={len(manifest_pairs)}, total_cuts={counters['total_cuts']:,}, "
            f"updated_cuts={counters['updated_cuts']:,}, "
            f"period={counters['trailing_period_before']:,}->{counters['trailing_period_after']:,} "
            f"(incomplete={counters['stripped_incomplete_period']:,}, prob={counters['stripped_prob_period']:,}), "
            f"words_to_numbers_changed={counters['words_to_numbers_changed']:,}, "
            f"elapsed={time.monotonic() - t_start:.1f}s",
            flush=True,
        )
        return {"manifests_updated": len(manifest_pairs), **counters, "uploaded_files": uploaded_files}
    finally:
        if hf_tmp_dir is not None:
            hf_tmp_dir.cleanup()
