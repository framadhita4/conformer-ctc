"""Action dispatch handlers executing `LhotsePrepConfig` commands."""

from typing import Any, Callable, Dict, Optional

from turboctc.data.lhotse import load_lhotse_cuts
from turboctc.hydra_config import LhotsePrepConfig
from turboctc.prepare.io import resolve_num_workers
from turboctc.prepare.lhotse.export_hf import (
    _build_hf_sample_iterator,
    export_gs2_hf_parallel_to_lhotse_shar,
    export_samples_to_lhotse_shar,
)
from turboctc.prepare.lhotse.multi_turn import augment_shar_multi_turn
from turboctc.prepare.lhotse.noise import augment_shar_noise
from turboctc.prepare.lhotse.pnc import (
    _build_restorer_and_cache,
    adjust_pnc_for_lhotse_cuts,
    restore_pnc_for_lhotse_cuts,
)
from turboctc.prepare.lhotse.shar import (
    _maybe_create_uploader,
    convert_tar_shards_to_lhotse_shar,
    export_lhotse_shar,
)
from turboctc.prepare.lhotse.subset import (
    create_lhotse_proxy_subset,
    prepare_gigaspeech2_lhotse,
)
from turboctc.prepare.lhotse.tokenizer import (
    export_lhotse_text_corpus,
    train_tokenizer_from_lhotse,
)
from turboctc.preprocessing.text import IndonesianBPETokenizer


def _make_uploader(cfg: LhotsePrepConfig):
    return _maybe_create_uploader(
        hf_repo=cfg.hf_repo, output_dir=cfg.output_dir, hf_path_prefix=cfg.hf_path_prefix,
        delete_after_upload=cfg.delete_after_upload, max_pending_uploads=cfg.max_pending_uploads,
    )


def _load_tok(cfg: LhotsePrepConfig) -> Optional[IndonesianBPETokenizer]:
    return IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None


def _pnc_output_dir(cfg: LhotsePrepConfig) -> Optional[str]:
    return None if cfg.output_dir == "data/lhotse_gs2" and cfg.shar_dir is not None else cfg.output_dir


def _run_prepare_gs2(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if not cfg.corpus_dir:
        raise ValueError("`lhotse.corpus_dir` is required for action='prepare-gs2'.")
    res = prepare_gigaspeech2_lhotse(
        corpus_dir=cfg.corpus_dir, output_dir=cfg.output_dir,
        languages=cfg.languages, num_jobs=cfg.num_jobs, write_cuts=cfg.write_cuts,
    )
    return {
        lang: {part: {"cuts_path": info.get("cuts_path")} for part, info in parts.items()}
        for lang, parts in res.items()
    }


def _run_subset(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    return create_lhotse_proxy_subset(
        cuts_path=cfg.cuts_path, recordings_path=cfg.recordings_path,
        supervisions_path=cfg.supervisions_path, shar_dir=cfg.shar_dir,
        output_manifest=cfg.output_manifest, min_duration_sec=cfg.min_duration_sec,
        max_duration_sec=cfg.max_duration_sec, max_hours=cfg.max_hours,
        max_cuts=cfg.max_cuts, shuffle=cfg.shuffle, seed=cfg.seed,
        tokenizer=_load_tok(cfg), filter_ctc_invalid=cfg.filter_ctc_invalid,
        text_mode=cfg.text_mode, numbers_to_words=cfg.numbers_to_words,
    )


def _run_to_shar(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if cfg.shard_urls:
        return convert_tar_shards_to_lhotse_shar(
            shard_urls=cfg.shard_urls, output_dir=cfg.output_dir,
            audio_format=cfg.audio_format, shard_size=cfg.shard_size, max_hours=cfg.max_hours,
            uploader=_make_uploader(cfg), keep_cuts_local=cfg.keep_cuts_local, shard_offset=cfg.shard_offset,
        )
    cuts = load_lhotse_cuts(
        cuts_path=cfg.cuts_path, recordings_path=cfg.recordings_path,
        supervisions_path=cfg.supervisions_path, trim_to_supervisions=bool(cfg.recordings_path),
    )
    out = export_lhotse_shar(
        cuts=cuts, output_dir=cfg.output_dir, audio_format=cfg.audio_format,
        shard_size=cfg.shard_size, num_jobs=cfg.num_jobs,
    )
    return {k: len(v) for k, v in out.items()}


def _run_export_hf_shar(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    num_to_words = True if cfg.numbers_to_words is None else bool(cfg.numbers_to_words)
    eff_workers = resolve_num_workers(cfg.num_jobs)
    samples, default_ds = _build_hf_sample_iterator(
        source=cfg.source, split=cfg.split, max_samples=cfg.max_samples, hf_slice_spec=cfg.hf_slice,
        yodas_repo=cfg.yodas_repo, yodas_subset=cfg.yodas_subset, yodas_config=cfg.yodas_config,
        yodas_require_pnc=cfg.yodas_require_pnc, lemas_repo=cfg.lemas_repo, lemas_config=cfg.lemas_config,
        max_duration_sec=cfg.max_duration_sec, decode_workers=eff_workers,
        cv_source=cfg.cv_source, cv_dir=cfg.cv_dir, cv_tsv=cfg.cv_tsv,
        cv_hf_repo=cfg.cv_hf_repo, cv_hf_config=cfg.cv_hf_config,
        cv_min_up_votes=cfg.cv_min_up_votes, cv_max_down_votes=cfg.cv_max_down_votes,
        hf_dataset=cfg.hf_dataset, hf_config=cfg.hf_config,
        hf_text_column=cfg.hf_text_column, hf_audio_column=cfg.hf_audio_column,
        hf_dataset_name=cfg.hf_dataset_name, hf_trust_remote_code=cfg.hf_trust_remote_code,
        hf_streaming=cfg.hf_streaming,
    )
    restorer, cache_store = _build_restorer_and_cache(
        pnc_mode=cfg.pnc_mode, pnc_model=cfg.pnc_model, pnc_cache_db=cfg.pnc_cache_db,
        pnc_batch_size=cfg.pnc_batch_size, pnc_device=cfg.pnc_device,
        pnc_dtype=cfg.pnc_dtype, numbers_to_words=num_to_words,
    )
    uploader = _make_uploader(cfg)
    try:
        if (
            cfg.source.strip().lower() == "gs2"
            and cfg.pnc_mode == "none"
            and eff_workers > 1
            and cfg.max_samples is None
        ):
            par_stats = export_gs2_hf_parallel_to_lhotse_shar(
                split=(cfg.split or "train"), output_dir=cfg.output_dir, hf_slice_spec=cfg.hf_slice,
                audio_format=cfg.audio_format, shard_size=cfg.shard_size, max_hours=cfg.max_hours,
                min_duration_sec=cfg.min_duration_sec, max_duration_sec=cfg.max_duration_sec,
                text_mode=cfg.text_mode, numbers_to_words=num_to_words,
                tokenizer_model_path=cfg.tokenizer_path, filter_ctc_invalid=cfg.filter_ctc_invalid,
                uploader=uploader, keep_cuts_local=cfg.keep_cuts_local,
                shard_offset=cfg.shard_offset, num_workers=eff_workers, resume=cfg.resume,
            )
            if par_stats is not None:
                return par_stats

        return export_samples_to_lhotse_shar(
            samples=samples, output_dir=cfg.output_dir, audio_format=cfg.audio_format,
            shard_size=cfg.shard_size, max_hours=cfg.max_hours, max_samples=cfg.max_samples,
            min_duration_sec=cfg.min_duration_sec, max_duration_sec=cfg.max_duration_sec,
            text_mode=cfg.text_mode, numbers_to_words=num_to_words, pnc_restorer=restorer,
            pnc_mode=cfg.pnc_mode, pnc_cache=cache_store, pnc_batch_size=cfg.pnc_batch_size,
            tokenizer=_load_tok(cfg), filter_ctc_invalid=cfg.filter_ctc_invalid,
            default_dataset=default_ds, uploader=uploader, keep_cuts_local=cfg.keep_cuts_local,
            shard_offset=cfg.shard_offset, num_workers=eff_workers, resume=cfg.resume,
        )
    finally:
        if cache_store is not None:
            cache_store.close()


def _run_restore_pnc(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    return restore_pnc_for_lhotse_cuts(
        cuts_path=cfg.cuts_path, shar_dir=cfg.shar_dir, output_manifest=cfg.output_manifest,
        output_dir=_pnc_output_dir(cfg), pnc_model=cfg.pnc_model,
        pnc_mode=("always" if cfg.pnc_mode == "none" else cfg.pnc_mode),
        pnc_cache_db=cfg.pnc_cache_db, pnc_batch_size=cfg.pnc_batch_size,
        numbers_to_words=(True if cfg.numbers_to_words is None else bool(cfg.numbers_to_words)),
        words_to_numbers=cfg.words_to_numbers,
        strip_trailing_period_prob=cfg.strip_trailing_period_prob,
        strip_incomplete_trailing_period=cfg.strip_incomplete_trailing_period,
        period_bias_seed=cfg.period_bias_seed, device=cfg.pnc_device, dtype=cfg.pnc_dtype,
        hf_repo=cfg.hf_repo, hf_path_prefix=cfg.hf_path_prefix, max_pending_uploads=cfg.max_pending_uploads,
    )


def _run_adjust_pnc(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    return adjust_pnc_for_lhotse_cuts(
        cuts_path=cfg.cuts_path, shar_dir=cfg.shar_dir, output_manifest=cfg.output_manifest,
        output_dir=_pnc_output_dir(cfg), words_to_numbers=cfg.words_to_numbers,
        convert_single_digit=cfg.convert_single_digit,
        strip_trailing_period_prob=cfg.strip_trailing_period_prob,
        strip_incomplete_trailing_period=cfg.strip_incomplete_trailing_period,
        period_bias_seed=cfg.period_bias_seed,
        hf_repo=cfg.hf_repo, hf_path_prefix=cfg.hf_path_prefix, max_pending_uploads=cfg.max_pending_uploads,
    )


def _common_augment_kwargs(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if not cfg.shar_dir:
        raise ValueError(f"`lhotse.shar_dir` is required for action={cfg.action!r}.")
    return {
        "shar_dir": cfg.shar_dir, "output_dir": cfg.output_dir,
        "audio_format": cfg.audio_format, "shard_size": cfg.shard_size,
        "max_hours": cfg.max_hours, "max_samples": cfg.max_samples,
        "min_duration_sec": cfg.min_duration_sec, "max_duration_sec": cfg.max_duration_sec,
        "repeat_source": cfg.repeat_source, "max_source_passes": cfg.max_source_passes,
        "shuffle_shards": cfg.shuffle_shards, "balance_alpha": cfg.balance_alpha,
        "corpus_weights": cfg.corpus_weights, "text_mode": cfg.text_mode,
        "numbers_to_words": cfg.numbers_to_words, "tokenizer": _load_tok(cfg),
        "filter_ctc_invalid": cfg.filter_ctc_invalid, "seed": cfg.seed,
        "uploader": _make_uploader(cfg), "keep_cuts_local": cfg.keep_cuts_local,
        "shard_offset": cfg.shard_offset,
    }


def _run_augment_multi_turn(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    return augment_shar_multi_turn(
        **_common_augment_kwargs(cfg),
        min_turns=cfg.min_turns, max_turns=cfg.max_turns,
        min_turn_duration_sec=cfg.min_turn_duration_sec, max_turn_duration_sec=cfg.max_turn_duration_sec,
        gap_sec_range=(cfg.gap_min_sec, cfg.gap_max_sec), fade_sec=cfg.fade_sec,
        normalize_rms=cfg.normalize_rms, target_rms=cfg.target_rms,
        max_gain_db=cfg.max_gain_db, pool_size=cfg.pool_size,
    )


def _run_augment_noise(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    return augment_shar_noise(
        **_common_augment_kwargs(cfg),
        musan_dir=cfg.musan_dir, musan_subsets=cfg.musan_subsets,
        download_musan=cfg.download_musan, download_dir=cfg.download_dir,
        noise_bank=cfg.noise_bank, snr_range=(cfg.snr_min_db, cfg.snr_max_db),
        peak_limit=cfg.peak_limit, id_prefix=cfg.id_prefix,
    )


def _run_train_tokenizer(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    shared_corpus = f"{cfg.tokenizer_output_prefix}.corpus.txt"
    export_lhotse_text_corpus(
        corpus_path=shared_corpus, cuts_path=cfg.cuts_path,
        supervisions_path=cfg.supervisions_path, shar_dir=cfg.shar_dir,
        max_lines=cfg.max_lines, text_mode=cfg.text_mode, numbers_to_words=cfg.numbers_to_words,
    )
    return {
        str(vs): train_tokenizer_from_lhotse(
            output_prefix=(cfg.tokenizer_output_prefix if len(cfg.vocab_sizes) == 1 else f"{cfg.tokenizer_output_prefix}_bpe{vs}"),
            vocab_size=int(vs), max_lines=cfg.max_lines, num_threads=cfg.num_threads,
            corpus_txt_path=shared_corpus, text_mode=cfg.text_mode, numbers_to_words=cfg.numbers_to_words,
        )
        for vs in cfg.vocab_sizes
    }


_ACTION_HANDLERS: Dict[str, Callable[[LhotsePrepConfig], Dict[str, Any]]] = {
    "prepare-gs2": _run_prepare_gs2,
    "subset": _run_subset,
    "to-shar": _run_to_shar,
    "export-hf-shar": _run_export_hf_shar,
    "restore-pnc": _run_restore_pnc,
    "adjust-pnc": _run_adjust_pnc,
    "augment-multi-turn": _run_augment_multi_turn,
    "augment-noise": _run_augment_noise,
    "train-tokenizer": _run_train_tokenizer,
}


def run_lhotse_prep_from_config(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    """Execute a Lhotse data-prep, P&C restoration, or SentencePiece action from a `LhotsePrepConfig`."""
    handler = _ACTION_HANDLERS.get(cfg.action)
    if handler is None:
        raise ValueError(f"Unsupported lhotse action {cfg.action!r}; expected one of: {', '.join(_ACTION_HANDLERS)}.")
    return handler(cfg)
