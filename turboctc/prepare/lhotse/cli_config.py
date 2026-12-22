"""Mapping from parsed argparse namespaces onto `LhotsePrepConfig`."""

import argparse

from turboctc.hydra_config import LhotsePrepConfig

_RENAMED_ARGS = {
    "cuts": "cuts_path",
    "recordings": "recordings_path",
    "supervisions": "supervisions_path",
    "min_duration": "min_duration_sec",
    "max_duration": "max_duration_sec",
    "tokenizer": "tokenizer_path",
    "output_prefix": "tokenizer_output_prefix",
    "min_turn_duration": "min_turn_duration_sec",
    "max_turn_duration": "max_turn_duration_sec",
    "num_workers": "num_jobs",
}

_DIRECT_ARGS = (
    "corpus_dir", "output_dir", "shar_dir", "shard_urls", "output_manifest",
    "max_hours", "max_cuts", "max_samples", "seed", "filter_ctc_invalid",
    "audio_format", "shard_size", "max_lines", "num_threads", "text_mode",
    "source", "split", "hf_slice", "yodas_repo", "yodas_subset", "yodas_config",
    "yodas_require_pnc", "lemas_repo", "lemas_config", "cv_source", "cv_dir",
    "cv_tsv", "cv_hf_repo", "cv_hf_config", "cv_min_up_votes", "cv_max_down_votes",
    "hf_dataset", "hf_config", "hf_text_column", "hf_audio_column",
    "hf_dataset_name", "hf_trust_remote_code", "pnc_model", "pnc_mode",
    "pnc_cache_db", "pnc_batch_size", "pnc_device", "pnc_dtype",
    "words_to_numbers", "convert_single_digit", "strip_trailing_period_prob",
    "strip_incomplete_trailing_period", "period_bias_seed", "hf_repo",
    "hf_path_prefix", "keep_cuts_local", "max_pending_uploads", "shard_offset",
    "resume", "min_turns", "max_turns", "gap_min_sec", "gap_max_sec",
    "fade_sec", "target_rms", "max_gain_db", "pool_size", "repeat_source",
    "max_source_passes", "balance_alpha", "corpus_weights", "musan_dir",
    "download_musan", "download_dir", "noise_bank", "snr_min_db", "snr_max_db",
    "peak_limit", "id_prefix", "num_jobs",
)

_NEGATED_ARGS = {
    "no_cuts": "write_cuts",
    "no_shuffle": "shuffle",
    "no_shuffle_shards": "shuffle_shards",
    "no_normalize_rms": "normalize_rms",
    "no_delete_after_upload": "delete_after_upload",
    "hf_no_streaming": "hf_streaming",
}


def namespace_to_config(args: argparse.Namespace) -> LhotsePrepConfig:
    """Map parsed argparse CLI arguments onto a single `LhotsePrepConfig`."""
    d = vars(args)
    cfg = LhotsePrepConfig(action=args.command)

    for key in _DIRECT_ARGS:
        if key in d:
            setattr(cfg, key, d[key])
    for src_key, dst_key in _RENAMED_ARGS.items():
        if src_key in d:
            setattr(cfg, dst_key, d[src_key])
    for src_key, dst_key in _NEGATED_ARGS.items():
        if src_key in d:
            setattr(cfg, dst_key, not d[src_key])

    if "languages" in d:
        cfg.languages = tuple(d["languages"])
    if "vocab_size" in d:
        cfg.vocab_sizes = tuple(int(v) for v in d["vocab_size"])
    if "musan_subsets" in d:
        cfg.musan_subsets = tuple(d["musan_subsets"])
    if "no_numbers_to_words" in d:
        if args.command in ("export-hf-shar", "restore-pnc"):
            cfg.numbers_to_words = not d["no_numbers_to_words"]
        else:
            cfg.numbers_to_words = False if d["no_numbers_to_words"] else None  # type: ignore[assignment]
    return cfg
