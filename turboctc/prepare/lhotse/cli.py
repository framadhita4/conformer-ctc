"""Lhotse data preparation CLI & Hydra dispatcher (unified via `LhotsePrepConfig`)."""

import argparse
import json
import sys
from typing import Any, Callable, Dict

from turboctc.data.lhotse import load_lhotse_cuts
from turboctc.hydra_config import (
    DEFAULT_CONFIG_DIR,
    LhotsePrepConfig,
    is_hydra_argv,
    register_hydra_configs,
    to_dataclass,
)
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
    convert_manifest_to_lhotse_cuts,
    create_lhotse_proxy_subset,
    prepare_gigaspeech2_lhotse,
)
from turboctc.prepare.lhotse.tokenizer import (
    export_lhotse_text_corpus,
    iter_lhotse_texts,
    train_tokenizer_from_lhotse,
)
from turboctc.prepare.pnc import DEFAULT_PNC_MODEL
from turboctc.preprocessing.text import IndonesianBPETokenizer

__all__ = [
    "prepare_gigaspeech2_lhotse",
    "create_lhotse_proxy_subset",
    "convert_manifest_to_lhotse_cuts",
    "export_lhotse_shar",
    "convert_tar_shards_to_lhotse_shar",
    "iter_lhotse_texts",
    "export_lhotse_text_corpus",
    "train_tokenizer_from_lhotse",
    "export_samples_to_lhotse_shar",
    "augment_shar_multi_turn",
    "augment_shar_noise",
    "adjust_pnc_for_lhotse_cuts",
    "restore_pnc_for_lhotse_cuts",
    "run_lhotse_prep_from_config",
    "main",
]


def _add_hf_upload_args(parser: argparse.ArgumentParser) -> None:
    """Register Hugging Face streaming upload + immediate cleanup arguments on a subparser."""
    parser.add_argument("--hf_repo", type=str, default=None, help="Optional HF dataset repo for streaming upload")
    parser.add_argument("--hf_path_prefix", type=str, default=None, help="Subpath inside `--hf_repo`")
    parser.add_argument("--no_delete_after_upload", action="store_true", help="Keep local shards after HF upload")
    parser.add_argument("--keep_cuts_local", action="store_true", help="Keep `cuts.*.jsonl.gz` locally after upload")
    parser.add_argument("--max_pending_uploads", type=int, default=2, help="Max queued shard uploads")
    parser.add_argument("--shard_offset", type=int, default=0, help="Starting Shar shard index")


def _add_common_filter_args(parser: argparse.ArgumentParser, *, default_text_mode: str = "pnc") -> None:
    parser.add_argument("--text_mode", choices=["lowercase", "pnc"], default=default_text_mode)
    parser.add_argument("--no_numbers_to_words", action="store_true")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--filter_ctc_invalid", action="store_true")


def _add_shar_mix_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    parser.add_argument("--shard_size", type=int, default=1000)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--repeat_source", action="store_true", default=None)
    parser.add_argument("--no_repeat_source", action="store_false", dest="repeat_source")
    parser.add_argument("--max_source_passes", type=int, default=100)
    parser.add_argument("--no_shuffle_shards", action="store_true")
    parser.add_argument("--balance_alpha", type=float, default=0.8)
    parser.add_argument("--corpus_weights", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    _add_common_filter_args(parser, default_text_mode="pnc")
    _add_hf_upload_args(parser)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lhotse data preparation & SentencePiece tools for TurboCTC")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gs2 = sub.add_parser("prepare-gs2", help="Run Lhotse's built-in GigaSpeech 2 recipe")
    p_gs2.add_argument("--corpus_dir", type=str, required=True)
    p_gs2.add_argument("--output_dir", type=str, required=True)
    p_gs2.add_argument("--languages", type=str, nargs="+", default=["id"])
    p_gs2.add_argument("--num_jobs", type=int, default=1)
    p_gs2.add_argument("--no_cuts", action="store_true")

    p_sub = sub.add_parser("subset", help="Create a proxy subset manifest without duplicating audio on disk")
    p_sub.add_argument("--cuts", type=str, default=None)
    p_sub.add_argument("--recordings", type=str, default=None)
    p_sub.add_argument("--supervisions", type=str, default=None)
    p_sub.add_argument("--shar_dir", type=str, default=None)
    p_sub.add_argument("--output_manifest", type=str, required=True)
    p_sub.add_argument("--min_duration", type=float, default=2.0)
    p_sub.add_argument("--max_duration", type=float, default=15.0)
    p_sub.add_argument("--max_hours", type=float, default=150.0)
    p_sub.add_argument("--max_cuts", type=int, default=None)
    p_sub.add_argument("--no_shuffle", action="store_true")
    p_sub.add_argument("--seed", type=int, default=42)
    _add_common_filter_args(p_sub, default_text_mode="lowercase")

    p_shar = sub.add_parser("to-shar", help="Export Lhotse CutSet or WebDataset tar shards to Lhotse Shar")
    p_shar.add_argument("--cuts", type=str, default=None)
    p_shar.add_argument("--recordings", type=str, default=None)
    p_shar.add_argument("--supervisions", type=str, default=None)
    p_shar.add_argument("--shard_urls", type=str, default=None, help="Existing WebDataset tar shard glob")
    p_shar.add_argument("--output_dir", type=str, required=True)
    p_shar.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    p_shar.add_argument("--shard_size", type=int, default=1000)
    p_shar.add_argument("--num_jobs", type=int, default=1)
    p_shar.add_argument("--max_hours", type=float, default=None)
    _add_hf_upload_args(p_shar)

    p_tok = sub.add_parser("train-tokenizer", help="Train SentencePiece BPE from Lhotse manifests")
    p_tok.add_argument("--cuts", type=str, default=None)
    p_tok.add_argument("--supervisions", type=str, default=None)
    p_tok.add_argument("--shar_dir", type=str, default=None)
    p_tok.add_argument("--output_prefix", type=str, required=True)
    p_tok.add_argument("--vocab_size", type=int, nargs="+", default=[2560])
    p_tok.add_argument("--max_lines", type=int, default=2_000_000)
    p_tok.add_argument("--num_threads", type=int, default=None)
    p_tok.add_argument("--text_mode", choices=["lowercase", "pnc"], default="lowercase")
    p_tok.add_argument("--no_numbers_to_words", action="store_true")

    p_exp = sub.add_parser("export-hf-shar", help="Stream gs2/cv/yodas/lemas/hf directly into separate Lhotse Shar shards")
    p_exp.add_argument("--source", choices=["gs2", "cv", "yodas", "lemas", "hf"], required=True)
    p_exp.add_argument("--output_dir", type=str, required=True)
    p_exp.add_argument("--split", type=str, default=None)
    p_exp.add_argument("--hf_slice", type=str, default=None)
    p_exp.add_argument(
        "--yodas_repo",
        type=str,
        default="espnet/yodas_owsmv4",
        help="YODAS OWSM v4 HF dataset repo (default: espnet/yodas_owsmv4)",
    )
    p_exp.add_argument(
        "--yodas_subset",
        type=str,
        default="yodas0.10",
        help="YODAS OWSM v4 subset under dump/raw/ (default: yodas0.10)",
    )
    p_exp.add_argument(
        "--yodas_config",
        type=str,
        default="id",
        help="YODAS OWSM v4 language filter (default: 'id', mapped to 'ind')",
    )
    p_exp.add_argument("--yodas_require_pnc", action="store_true")
    p_exp.add_argument(
        "--lemas_repo",
        type=str,
        default="LEMAS-Project/LEMAS-Dataset-train",
        help="LEMAS HF dataset repo (default: LEMAS-Project/LEMAS-Dataset-train)",
    )
    p_exp.add_argument(
        "--lemas_config",
        type=str,
        default="id",
        help="LEMAS language directory under <split>/ (default: 'id')",
    )
    p_exp.add_argument("--cv_source", choices=["hf", "tsv"], default="hf")
    p_exp.add_argument("--cv_dir", type=str, default=None)
    p_exp.add_argument("--cv_tsv", type=str, default="validated.tsv")
    p_exp.add_argument("--cv_hf_repo", type=str, default="fsicoli/common_voice_17_0")
    p_exp.add_argument("--cv_hf_config", type=str, default="id")
    p_exp.add_argument("--cv_min_up_votes", type=int, default=1)
    p_exp.add_argument("--cv_max_down_votes", type=int, default=0)
    p_exp.add_argument("--hf_dataset", type=str, default=None, help="HF dataset repo ID for `--source hf` (e.g. google/fleurs)")
    p_exp.add_argument("--hf_config", type=str, default=None, help="HF dataset config/subset for `--source hf` (e.g. id_id)")
    p_exp.add_argument("--hf_text_column", type=str, default=None, help="Transcript column name for `--source hf` (auto-detected if omitted)")
    p_exp.add_argument("--hf_audio_column", type=str, default=None, help="Audio column name for `--source hf` (defaults to audio/wav)")
    p_exp.add_argument("--hf_dataset_name", type=str, default=None, help="Dataset tag stored in Shar metadata for `--source hf`")
    p_exp.add_argument("--hf_trust_remote_code", action="store_true", help="Pass trust_remote_code=True when loading `--source hf`")
    p_exp.add_argument("--hf_no_streaming", action="store_true", help="Download HF dataset locally instead of streaming for `--source hf`")
    p_exp.add_argument("--min_duration", type=float, default=0.5)
    p_exp.add_argument("--max_duration", type=float, default=25.0)
    p_exp.add_argument("--max_hours", type=float, default=None)
    p_exp.add_argument("--max_samples", type=int, default=None)
    p_exp.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    p_exp.add_argument("--shard_size", type=int, default=1000)
    p_exp.add_argument("--pnc_model", type=str, default=DEFAULT_PNC_MODEL)
    p_exp.add_argument("--pnc_mode", choices=["none", "always", "if_missing"], default="none")
    p_exp.add_argument("--pnc_cache_db", type=str, default=None)
    p_exp.add_argument("--pnc_batch_size", type=int, default=128)
    p_exp.add_argument("--pnc_device", type=str, default=None)
    p_exp.add_argument("--pnc_dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p_exp.add_argument("--num_workers", type=int, default=None)
    p_exp.add_argument("--resume", action="store_true")
    _add_common_filter_args(p_exp, default_text_mode="pnc")
    _add_hf_upload_args(p_exp)

    p_pnc = sub.add_parser("restore-pnc", help="Restore punctuation & capitalization in Lhotse CutSet or Shar metadata")
    p_pnc.add_argument("--cuts", type=str, default=None)
    p_pnc.add_argument("--shar_dir", type=str, default=None)
    p_pnc.add_argument("--output_manifest", type=str, default=None)
    p_pnc.add_argument("--output_dir", type=str, default=None)
    p_pnc.add_argument("--pnc_model", type=str, default=DEFAULT_PNC_MODEL)
    p_pnc.add_argument("--pnc_mode", choices=["always", "if_missing"], default="always")
    p_pnc.add_argument("--pnc_cache_db", type=str, default=None)
    p_pnc.add_argument("--pnc_batch_size", type=int, default=128)
    p_pnc.add_argument("--pnc_device", type=str, default=None)
    p_pnc.add_argument("--pnc_dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p_pnc.add_argument("--no_numbers_to_words", action="store_true")
    p_pnc.add_argument("--words_to_numbers", action="store_true")
    p_pnc.add_argument("--strip_trailing_period_prob", type=float, default=0.0)
    p_pnc.add_argument("--strip_incomplete_trailing_period", action="store_true")
    p_pnc.add_argument("--period_bias_seed", type=int, default=42)
    p_pnc.add_argument("--hf_repo", type=str, default=None)
    p_pnc.add_argument("--hf_path_prefix", type=str, default=None)

    p_adj = sub.add_parser(
        "adjust-pnc",
        help="Adjust trailing `.` bias and convert Indonesian spoken number words to digits in Lhotse CutSet or Shar metadata",
    )
    p_adj.add_argument("--cuts", type=str, default=None)
    p_adj.add_argument("--shar_dir", type=str, default=None)
    p_adj.add_argument("--output_manifest", type=str, default=None)
    p_adj.add_argument("--output_dir", type=str, default=None)
    p_adj.add_argument("--words_to_numbers", action="store_true")
    p_adj.add_argument("--convert_single_digit", action="store_true")
    p_adj.add_argument("--strip_trailing_period_prob", type=float, default=0.0)
    p_adj.add_argument("--strip_incomplete_trailing_period", action="store_true", default=True)
    p_adj.add_argument("--no_strip_incomplete_trailing_period", action="store_false", dest="strip_incomplete_trailing_period")
    p_adj.add_argument("--period_bias_seed", type=int, default=42)
    p_adj.add_argument("--hf_repo", type=str, default=None)
    p_adj.add_argument("--hf_path_prefix", type=str, default=None)
    p_adj.add_argument("--max_pending_uploads", type=int, default=2)

    p_mt = sub.add_parser("augment-multi-turn", help="Concatenate turns from Shar shards into multi-turn Shar shards")
    p_mt.add_argument("--shar_dir", type=str, required=True)
    p_mt.add_argument("--output_dir", type=str, required=True)
    p_mt.add_argument("--max_hours", type=float, default=None)
    p_mt.add_argument("--min_turns", type=int, default=2)
    p_mt.add_argument("--max_turns", type=int, default=4)
    p_mt.add_argument("--min_turn_duration", type=float, default=0.5)
    p_mt.add_argument("--max_turn_duration", type=float, default=10.0)
    p_mt.add_argument("--min_duration", type=float, default=1.0)
    p_mt.add_argument("--max_duration", type=float, default=25.0)
    p_mt.add_argument("--gap_min_sec", type=float, default=0.15)
    p_mt.add_argument("--gap_max_sec", type=float, default=0.8)
    p_mt.add_argument("--fade_sec", type=float, default=0.005)
    p_mt.add_argument("--no_normalize_rms", action="store_true")
    p_mt.add_argument("--target_rms", type=float, default=0.08)
    p_mt.add_argument("--max_gain_db", type=float, default=18.0)
    p_mt.add_argument("--pool_size", type=int, default=256)
    _add_shar_mix_args(p_mt)

    p_ns = sub.add_parser("augment-noise", help="Mix Lhotse Shar utterances with MUSAN noise/music into Shar shards")
    p_ns.add_argument("--shar_dir", type=str, required=True)
    p_ns.add_argument("--output_dir", type=str, required=True)
    p_ns.add_argument("--musan_dir", type=str, default=None)
    p_ns.add_argument("--musan_subsets", nargs="+", default=["noise", "music"], choices=["noise", "music", "speech"])
    p_ns.add_argument("--download_musan", action="store_true")
    p_ns.add_argument("--download_dir", type=str, default=None)
    p_ns.add_argument("--noise_bank", type=str, default=None)
    p_ns.add_argument("--max_hours", type=float, default=None)
    p_ns.add_argument("--min_duration", type=float, default=0.5)
    p_ns.add_argument("--max_duration", type=float, default=25.0)
    p_ns.add_argument("--snr_min_db", type=float, default=0.0)
    p_ns.add_argument("--snr_max_db", type=float, default=20.0)
    p_ns.add_argument("--peak_limit", type=float, default=0.99)
    p_ns.add_argument("--id_prefix", type=str, default="ns")
    _add_shar_mix_args(p_ns)

    return parser.parse_args()


def _namespace_to_config(args: argparse.Namespace) -> LhotsePrepConfig:
    """Map parsed argparse CLI arguments onto a single `LhotsePrepConfig`."""
    d = vars(args)
    cfg = LhotsePrepConfig(action=args.command)

    direct_map = {
        "corpus_dir": "corpus_dir",
        "output_dir": "output_dir",
        "cuts": "cuts_path",
        "recordings": "recordings_path",
        "supervisions": "supervisions_path",
        "shar_dir": "shar_dir",
        "shard_urls": "shard_urls",
        "output_manifest": "output_manifest",
        "min_duration": "min_duration_sec",
        "max_duration": "max_duration_sec",
        "max_hours": "max_hours",
        "max_cuts": "max_cuts",
        "max_samples": "max_samples",
        "seed": "seed",
        "tokenizer": "tokenizer_path",
        "filter_ctc_invalid": "filter_ctc_invalid",
        "audio_format": "audio_format",
        "shard_size": "shard_size",
        "output_prefix": "tokenizer_output_prefix",
        "max_lines": "max_lines",
        "num_threads": "num_threads",
        "text_mode": "text_mode",
        "source": "source",
        "split": "split",
        "hf_slice": "hf_slice",
        "yodas_repo": "yodas_repo",
        "yodas_subset": "yodas_subset",
        "yodas_config": "yodas_config",
        "yodas_require_pnc": "yodas_require_pnc",
        "lemas_repo": "lemas_repo",
        "lemas_config": "lemas_config",
        "cv_source": "cv_source",
        "cv_dir": "cv_dir",
        "cv_tsv": "cv_tsv",
        "cv_hf_repo": "cv_hf_repo",
        "cv_hf_config": "cv_hf_config",
        "cv_min_up_votes": "cv_min_up_votes",
        "cv_max_down_votes": "cv_max_down_votes",
        "hf_dataset": "hf_dataset",
        "hf_config": "hf_config",
        "hf_text_column": "hf_text_column",
        "hf_audio_column": "hf_audio_column",
        "hf_dataset_name": "hf_dataset_name",
        "hf_trust_remote_code": "hf_trust_remote_code",
        "pnc_model": "pnc_model",
        "pnc_mode": "pnc_mode",
        "pnc_cache_db": "pnc_cache_db",
        "pnc_batch_size": "pnc_batch_size",
        "pnc_device": "pnc_device",
        "pnc_dtype": "pnc_dtype",
        "words_to_numbers": "words_to_numbers",
        "convert_single_digit": "convert_single_digit",
        "strip_trailing_period_prob": "strip_trailing_period_prob",
        "strip_incomplete_trailing_period": "strip_incomplete_trailing_period",
        "period_bias_seed": "period_bias_seed",
        "hf_repo": "hf_repo",
        "hf_path_prefix": "hf_path_prefix",
        "keep_cuts_local": "keep_cuts_local",
        "max_pending_uploads": "max_pending_uploads",
        "shard_offset": "shard_offset",
        "resume": "resume",
        "min_turns": "min_turns",
        "max_turns": "max_turns",
        "min_turn_duration": "min_turn_duration_sec",
        "max_turn_duration": "max_turn_duration_sec",
        "gap_min_sec": "gap_min_sec",
        "gap_max_sec": "gap_max_sec",
        "fade_sec": "fade_sec",
        "target_rms": "target_rms",
        "max_gain_db": "max_gain_db",
        "pool_size": "pool_size",
        "repeat_source": "repeat_source",
        "max_source_passes": "max_source_passes",
        "balance_alpha": "balance_alpha",
        "corpus_weights": "corpus_weights",
        "musan_dir": "musan_dir",
        "download_musan": "download_musan",
        "download_dir": "download_dir",
        "noise_bank": "noise_bank",
        "snr_min_db": "snr_min_db",
        "snr_max_db": "snr_max_db",
        "peak_limit": "peak_limit",
        "id_prefix": "id_prefix",
    }
    for src_key, dst_key in direct_map.items():
        if src_key in d:
            setattr(cfg, dst_key, d[src_key])

    if "languages" in d:
        cfg.languages = tuple(d["languages"])
    if "num_jobs" in d:
        cfg.num_jobs = d["num_jobs"]
    if "num_workers" in d:
        cfg.num_jobs = d["num_workers"]
    if "no_cuts" in d:
        cfg.write_cuts = not d["no_cuts"]
    if "no_shuffle" in d:
        cfg.shuffle = not d["no_shuffle"]
    if "no_shuffle_shards" in d:
        cfg.shuffle_shards = not d["no_shuffle_shards"]
    if "no_normalize_rms" in d:
        cfg.normalize_rms = not d["no_normalize_rms"]
    if "no_delete_after_upload" in d:
        cfg.delete_after_upload = not d["no_delete_after_upload"]
    if "hf_no_streaming" in d:
        cfg.hf_streaming = not d["hf_no_streaming"]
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


def _make_uploader_from_cfg(cfg: LhotsePrepConfig):
    return _maybe_create_uploader(
        hf_repo=cfg.hf_repo,
        output_dir=cfg.output_dir,
        hf_path_prefix=cfg.hf_path_prefix,
        delete_after_upload=cfg.delete_after_upload,
        max_pending_uploads=cfg.max_pending_uploads,
    )


def _run_prepare_gs2(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if not cfg.corpus_dir:
        raise ValueError("`lhotse.corpus_dir` is required for action='prepare-gs2'.")
    res = prepare_gigaspeech2_lhotse(
        corpus_dir=cfg.corpus_dir,
        output_dir=cfg.output_dir,
        languages=cfg.languages,
        num_jobs=cfg.num_jobs,
        write_cuts=cfg.write_cuts,
    )
    return {
        lang: {part: {"cuts_path": info.get("cuts_path")} for part, info in parts.items()}
        for lang, parts in res.items()
    }


def _run_subset(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    tok = IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None
    return create_lhotse_proxy_subset(
        cuts_path=cfg.cuts_path,
        recordings_path=cfg.recordings_path,
        supervisions_path=cfg.supervisions_path,
        shar_dir=cfg.shar_dir,
        output_manifest=cfg.output_manifest,
        min_duration_sec=cfg.min_duration_sec,
        max_duration_sec=cfg.max_duration_sec,
        max_hours=cfg.max_hours,
        max_cuts=cfg.max_cuts,
        shuffle=cfg.shuffle,
        seed=cfg.seed,
        tokenizer=tok,
        filter_ctc_invalid=cfg.filter_ctc_invalid,
        text_mode=cfg.text_mode,
        numbers_to_words=cfg.numbers_to_words,
    )


def _run_to_shar(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if cfg.shard_urls:
        return convert_tar_shards_to_lhotse_shar(
            shard_urls=cfg.shard_urls,
            output_dir=cfg.output_dir,
            audio_format=cfg.audio_format,
            shard_size=cfg.shard_size,
            max_hours=cfg.max_hours,
            uploader=_make_uploader_from_cfg(cfg),
            keep_cuts_local=cfg.keep_cuts_local,
            shard_offset=cfg.shard_offset,
        )
    cuts = load_lhotse_cuts(
        cuts_path=cfg.cuts_path,
        recordings_path=cfg.recordings_path,
        supervisions_path=cfg.supervisions_path,
        trim_to_supervisions=bool(cfg.recordings_path),
    )
    out = export_lhotse_shar(
        cuts=cuts,
        output_dir=cfg.output_dir,
        audio_format=cfg.audio_format,
        shard_size=cfg.shard_size,
        num_jobs=cfg.num_jobs,
    )
    return {k: len(v) for k, v in out.items()}


def _run_export_hf_shar(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    num_to_words = True if cfg.numbers_to_words is None else bool(cfg.numbers_to_words)
    samples, default_ds = _build_hf_sample_iterator(
        source=cfg.source,
        split=cfg.split,
        max_samples=cfg.max_samples,
        hf_slice_spec=cfg.hf_slice,
        yodas_repo=cfg.yodas_repo,
        yodas_subset=cfg.yodas_subset,
        yodas_config=cfg.yodas_config,
        yodas_require_pnc=cfg.yodas_require_pnc,
        lemas_repo=cfg.lemas_repo,
        lemas_config=cfg.lemas_config,
        max_duration_sec=cfg.max_duration_sec,
        decode_workers=resolve_num_workers(cfg.num_jobs),
        cv_source=cfg.cv_source,
        cv_dir=cfg.cv_dir,
        cv_tsv=cfg.cv_tsv,
        cv_hf_repo=cfg.cv_hf_repo,
        cv_hf_config=cfg.cv_hf_config,
        cv_min_up_votes=cfg.cv_min_up_votes,
        cv_max_down_votes=cfg.cv_max_down_votes,
        hf_dataset=cfg.hf_dataset,
        hf_config=cfg.hf_config,
        hf_text_column=cfg.hf_text_column,
        hf_audio_column=cfg.hf_audio_column,
        hf_dataset_name=cfg.hf_dataset_name,
        hf_trust_remote_code=cfg.hf_trust_remote_code,
        hf_streaming=cfg.hf_streaming,
    )
    tok = IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None
    restorer, cache_store = _build_restorer_and_cache(
        pnc_mode=cfg.pnc_mode,
        pnc_model=cfg.pnc_model,
        pnc_cache_db=cfg.pnc_cache_db,
        pnc_batch_size=cfg.pnc_batch_size,
        pnc_device=cfg.pnc_device,
        pnc_dtype=cfg.pnc_dtype,
        numbers_to_words=num_to_words,
    )
    uploader = _make_uploader_from_cfg(cfg)
    eff_workers = resolve_num_workers(cfg.num_jobs)
    try:
        if (
            cfg.source.strip().lower() == "gs2"
            and cfg.pnc_mode == "none"
            and eff_workers > 1
            and cfg.max_samples is None
        ):
            par_stats = export_gs2_hf_parallel_to_lhotse_shar(
                split=(cfg.split or "train"),
                output_dir=cfg.output_dir,
                hf_slice_spec=cfg.hf_slice,
                audio_format=cfg.audio_format,
                shard_size=cfg.shard_size,
                max_hours=cfg.max_hours,
                min_duration_sec=cfg.min_duration_sec,
                max_duration_sec=cfg.max_duration_sec,
                text_mode=cfg.text_mode,
                numbers_to_words=num_to_words,
                tokenizer_model_path=cfg.tokenizer_path,
                filter_ctc_invalid=cfg.filter_ctc_invalid,
                uploader=uploader,
                keep_cuts_local=cfg.keep_cuts_local,
                shard_offset=cfg.shard_offset,
                num_workers=eff_workers,
                resume=cfg.resume,
            )
            if par_stats is not None:
                return par_stats

        return export_samples_to_lhotse_shar(
            samples=samples,
            output_dir=cfg.output_dir,
            audio_format=cfg.audio_format,
            shard_size=cfg.shard_size,
            max_hours=cfg.max_hours,
            max_samples=cfg.max_samples,
            min_duration_sec=cfg.min_duration_sec,
            max_duration_sec=cfg.max_duration_sec,
            text_mode=cfg.text_mode,
            numbers_to_words=num_to_words,
            pnc_restorer=restorer,
            pnc_mode=cfg.pnc_mode,
            pnc_cache=cache_store,
            pnc_batch_size=cfg.pnc_batch_size,
            tokenizer=tok,
            filter_ctc_invalid=cfg.filter_ctc_invalid,
            default_dataset=default_ds,
            uploader=uploader,
            keep_cuts_local=cfg.keep_cuts_local,
            shard_offset=cfg.shard_offset,
            num_workers=eff_workers,
            resume=cfg.resume,
        )
    finally:
        if cache_store is not None:
            cache_store.close()


def _run_restore_pnc(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    num_to_words = True if cfg.numbers_to_words is None else bool(cfg.numbers_to_words)
    return restore_pnc_for_lhotse_cuts(
        cuts_path=cfg.cuts_path,
        shar_dir=cfg.shar_dir,
        output_manifest=cfg.output_manifest,
        output_dir=(None if cfg.output_dir == "data/lhotse_gs2" and cfg.shar_dir is not None else cfg.output_dir),
        pnc_model=cfg.pnc_model,
        pnc_mode=("always" if cfg.pnc_mode == "none" else cfg.pnc_mode),
        pnc_cache_db=cfg.pnc_cache_db,
        pnc_batch_size=cfg.pnc_batch_size,
        numbers_to_words=num_to_words,
        words_to_numbers=cfg.words_to_numbers,
        strip_trailing_period_prob=cfg.strip_trailing_period_prob,
        strip_incomplete_trailing_period=cfg.strip_incomplete_trailing_period,
        period_bias_seed=cfg.period_bias_seed,
        device=cfg.pnc_device,
        dtype=cfg.pnc_dtype,
        hf_repo=cfg.hf_repo,
        hf_path_prefix=cfg.hf_path_prefix,
        max_pending_uploads=cfg.max_pending_uploads,
    )


def _run_adjust_pnc(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    return adjust_pnc_for_lhotse_cuts(
        cuts_path=cfg.cuts_path,
        shar_dir=cfg.shar_dir,
        output_manifest=cfg.output_manifest,
        output_dir=(None if cfg.output_dir == "data/lhotse_gs2" and cfg.shar_dir is not None else cfg.output_dir),
        words_to_numbers=cfg.words_to_numbers,
        convert_single_digit=cfg.convert_single_digit,
        strip_trailing_period_prob=cfg.strip_trailing_period_prob,
        strip_incomplete_trailing_period=cfg.strip_incomplete_trailing_period,
        period_bias_seed=cfg.period_bias_seed,
        hf_repo=cfg.hf_repo,
        hf_path_prefix=cfg.hf_path_prefix,
        max_pending_uploads=cfg.max_pending_uploads,
    )


def _run_augment_multi_turn(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if not cfg.shar_dir:
        raise ValueError("`lhotse.shar_dir` is required for action='augment-multi-turn'.")
    tok = IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None
    return augment_shar_multi_turn(
        shar_dir=cfg.shar_dir,
        output_dir=cfg.output_dir,
        audio_format=cfg.audio_format,
        shard_size=cfg.shard_size,
        max_hours=cfg.max_hours,
        max_samples=cfg.max_samples,
        min_turns=cfg.min_turns,
        max_turns=cfg.max_turns,
        min_turn_duration_sec=cfg.min_turn_duration_sec,
        max_turn_duration_sec=cfg.max_turn_duration_sec,
        min_duration_sec=cfg.min_duration_sec,
        max_duration_sec=cfg.max_duration_sec,
        gap_sec_range=(cfg.gap_min_sec, cfg.gap_max_sec),
        fade_sec=cfg.fade_sec,
        normalize_rms=cfg.normalize_rms,
        target_rms=cfg.target_rms,
        max_gain_db=cfg.max_gain_db,
        pool_size=cfg.pool_size,
        repeat_source=cfg.repeat_source,
        max_source_passes=cfg.max_source_passes,
        shuffle_shards=cfg.shuffle_shards,
        balance_alpha=cfg.balance_alpha,
        corpus_weights=cfg.corpus_weights,
        text_mode=cfg.text_mode,
        numbers_to_words=cfg.numbers_to_words,
        tokenizer=tok,
        filter_ctc_invalid=cfg.filter_ctc_invalid,
        seed=cfg.seed,
        uploader=_make_uploader_from_cfg(cfg),
        keep_cuts_local=cfg.keep_cuts_local,
        shard_offset=cfg.shard_offset,
    )


def _run_augment_noise(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    if not cfg.shar_dir:
        raise ValueError("`lhotse.shar_dir` is required for action='augment-noise'.")
    tok = IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None
    return augment_shar_noise(
        shar_dir=cfg.shar_dir,
        output_dir=cfg.output_dir,
        musan_dir=cfg.musan_dir,
        musan_subsets=cfg.musan_subsets,
        download_musan=cfg.download_musan,
        download_dir=cfg.download_dir,
        noise_bank=cfg.noise_bank,
        audio_format=cfg.audio_format,
        shard_size=cfg.shard_size,
        max_hours=cfg.max_hours,
        max_samples=cfg.max_samples,
        min_duration_sec=cfg.min_duration_sec,
        max_duration_sec=cfg.max_duration_sec,
        snr_range=(cfg.snr_min_db, cfg.snr_max_db),
        peak_limit=cfg.peak_limit,
        id_prefix=cfg.id_prefix,
        repeat_source=cfg.repeat_source,
        max_source_passes=cfg.max_source_passes,
        shuffle_shards=cfg.shuffle_shards,
        balance_alpha=cfg.balance_alpha,
        corpus_weights=cfg.corpus_weights,
        text_mode=cfg.text_mode,
        numbers_to_words=cfg.numbers_to_words,
        tokenizer=tok,
        filter_ctc_invalid=cfg.filter_ctc_invalid,
        seed=cfg.seed,
        uploader=_make_uploader_from_cfg(cfg),
        keep_cuts_local=cfg.keep_cuts_local,
        shard_offset=cfg.shard_offset,
    )


def _run_train_tokenizer(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    shared_corpus = f"{cfg.tokenizer_output_prefix}.corpus.txt"
    export_lhotse_text_corpus(
        corpus_path=shared_corpus,
        cuts_path=cfg.cuts_path,
        supervisions_path=cfg.supervisions_path,
        shar_dir=cfg.shar_dir,
        max_lines=cfg.max_lines,
        text_mode=cfg.text_mode,
        numbers_to_words=cfg.numbers_to_words,
    )
    trained: Dict[str, str] = {}
    for vs in cfg.vocab_sizes:
        prefix = (
            cfg.tokenizer_output_prefix
            if len(cfg.vocab_sizes) == 1
            else f"{cfg.tokenizer_output_prefix}_bpe{vs}"
        )
        trained[str(vs)] = train_tokenizer_from_lhotse(
            output_prefix=prefix,
            vocab_size=int(vs),
            max_lines=cfg.max_lines,
            num_threads=cfg.num_threads,
            corpus_txt_path=shared_corpus,
            text_mode=cfg.text_mode,
            numbers_to_words=cfg.numbers_to_words,
        )
    return trained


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
        supported = ", ".join(_ACTION_HANDLERS.keys())
        raise ValueError(f"Unsupported lhotse action {cfg.action!r}; expected one of: {supported}.")
    return handler(cfg)


def _hydra_main() -> None:
    import hydra

    register_hydra_configs()

    @hydra.main(version_base=None, config_path=DEFAULT_CONFIG_DIR, config_name="lhotse_prep")
    def _run(cfg) -> None:
        result = run_lhotse_prep_from_config(to_dataclass(cfg.lhotse, LhotsePrepConfig))
        print(json.dumps(result, indent=2), flush=True)

    _run()


def main() -> None:
    if is_hydra_argv(sys.argv[1:]):
        _hydra_main()
        return

    args = _parse_args()
    cfg = _namespace_to_config(args)
    result = run_lhotse_prep_from_config(cfg)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
