"""Lhotse data preparation CLI & Hydra dispatcher (re-exports command submodules)."""

import argparse
import json
import sys
from typing import Any, Dict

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
    _write_sample_batch_to_shar,
    export_gs2_hf_parallel_to_lhotse_shar,
    export_samples_to_lhotse_shar,
)
from turboctc.prepare.lhotse.multi_turn import augment_shar_multi_turn
from turboctc.prepare.lhotse.noise import augment_shar_noise
from turboctc.prepare.lhotse.pnc import (
    _apply_pnc_to_texts,
    _build_restore_uploader,
    _build_restorer_and_cache,
    restore_pnc_for_lhotse_cuts,
)
from turboctc.prepare.lhotse.shar import (
    _SharUploadTracker,
    _maybe_create_uploader,
    _write_shar_index_file,
    convert_tar_shards_to_lhotse_shar,
    export_lhotse_shar,
)
from turboctc.prepare.lhotse.stage2 import prepare_stage2_shar
from turboctc.prepare.lhotse.subset import (
    convert_manifest_to_lhotse_cuts,
    create_lhotse_proxy_subset,
    prepare_gigaspeech2_lhotse,
)
from turboctc.prepare.lhotse.tokenizer import (
    _iter_shar_cut_entries,
    _round_robin_iters,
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
    "restore_pnc_for_lhotse_cuts",
    "prepare_stage2_shar",
    "run_lhotse_prep_from_config",
    "main",
]


def _add_hf_upload_args(parser: argparse.ArgumentParser) -> None:
    """Register Hugging Face streaming upload + immediate cleanup arguments on a subparser."""
    parser.add_argument(
        "--hf_repo",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo (e.g. `user/indo-asr-shar`) for streaming shard upload",
    )
    parser.add_argument(
        "--hf_path_prefix",
        type=str,
        default=None,
        help="Subpath inside `--hf_repo` (e.g. `gs2`, `cv`, `yodas`) so corpora stay separated",
    )
    parser.add_argument(
        "--no_delete_after_upload",
        action="store_true",
        help="Keep local `recording.*.tar` and `cuts.*.jsonl.gz` after HF upload instead of freeing disk immediately",
    )
    parser.add_argument(
        "--keep_cuts_local",
        action="store_true",
        help="Delete large `recording.*.tar` after upload while keeping lightweight `cuts.*.jsonl.gz` locally",
    )
    parser.add_argument(
        "--max_pending_uploads",
        type=int,
        default=2,
        help="Maximum closed shard files queued for background HF upload before backpressuring generation",
    )
    parser.add_argument(
        "--shard_offset",
        type=int,
        default=0,
        help="Starting Shar shard index (useful when uploading non-overlapping `--hf_slice` chunks cleanly)",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lhotse data preparation & SentencePiece tools for TurboCTC")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gs2 = sub.add_parser("prepare-gs2", help="Run Lhotse's built-in GigaSpeech 2 recipe (`lhotse prepare gigaspeech2`)")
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
    p_sub.add_argument("--tokenizer", type=str, default=None)
    p_sub.add_argument("--filter_ctc_invalid", action="store_true")
    p_sub.add_argument("--text_mode", choices=["lowercase", "pnc"], default="lowercase")
    p_sub.add_argument("--no_numbers_to_words", action="store_true")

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

    p_tok = sub.add_parser("train-tokenizer", help="Train SentencePiece BPE (512/1024/2048/2560/4096) from Lhotse manifests")
    p_tok.add_argument("--cuts", type=str, default=None)
    p_tok.add_argument("--supervisions", type=str, default=None)
    p_tok.add_argument("--shar_dir", type=str, default=None)
    p_tok.add_argument("--output_prefix", type=str, required=True)
    p_tok.add_argument("--vocab_size", type=int, nargs="+", default=[2560])
    p_tok.add_argument("--max_lines", type=int, default=2_000_000)
    p_tok.add_argument("--num_threads", type=int, default=None)
    p_tok.add_argument("--text_mode", choices=["lowercase", "pnc"], default="lowercase")
    p_tok.add_argument("--no_numbers_to_words", action="store_true")

    p_exp = sub.add_parser("export-hf-shar", help="Stream gs2/cv/yodas directly into separate Lhotse Shar shards")
    p_exp.add_argument("--source", choices=["gs2", "cv", "yodas"], required=True)
    p_exp.add_argument("--output_dir", type=str, required=True)
    p_exp.add_argument("--split", type=str, default=None)
    p_exp.add_argument("--hf_slice", type=str, default=None)
    p_exp.add_argument("--yodas_config", type=str, default="id000")
    p_exp.add_argument("--yodas_require_pnc", action="store_true")
    p_exp.add_argument("--cv_source", choices=["hf", "tsv"], default="hf")
    p_exp.add_argument("--cv_dir", type=str, default=None)
    p_exp.add_argument("--cv_tsv", type=str, default="validated.tsv")
    p_exp.add_argument("--cv_hf_repo", type=str, default="fsicoli/common_voice_17_0")
    p_exp.add_argument("--cv_hf_config", type=str, default="id")
    p_exp.add_argument("--cv_min_up_votes", type=int, default=1)
    p_exp.add_argument("--cv_max_down_votes", type=int, default=0)
    p_exp.add_argument("--min_duration", type=float, default=0.5)
    p_exp.add_argument("--max_duration", type=float, default=25.0)
    p_exp.add_argument("--max_hours", type=float, default=None)
    p_exp.add_argument("--max_samples", type=int, default=None)
    p_exp.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    p_exp.add_argument("--shard_size", type=int, default=1000)
    p_exp.add_argument("--text_mode", choices=["lowercase", "pnc"], default="pnc")
    p_exp.add_argument("--no_numbers_to_words", action="store_true")
    p_exp.add_argument("--pnc_model", type=str, default=DEFAULT_PNC_MODEL)
    p_exp.add_argument("--pnc_mode", choices=["none", "always", "if_missing"], default="none")
    p_exp.add_argument("--pnc_cache_db", type=str, default=None)
    p_exp.add_argument("--pnc_batch_size", type=int, default=128)
    p_exp.add_argument("--pnc_device", type=str, default=None)
    p_exp.add_argument("--pnc_dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p_exp.add_argument("--tokenizer", type=str, default=None)
    p_exp.add_argument("--filter_ctc_invalid", action="store_true")
    p_exp.add_argument("--num_workers", type=int, default=None, help="Parallel worker processes/threads for HF streaming & audio encoding (default: all CPUs)")
    p_exp.add_argument("--resume", action="store_true", help="Resume export-hf-shar from export_state.json in output_dir")
    _add_hf_upload_args(p_exp)

    p_pnc = sub.add_parser("restore-pnc", help="Restore punctuation & capitalization in Lhotse CutSet or Shar metadata")
    p_pnc.add_argument("--cuts", type=str, default=None)
    p_pnc.add_argument("--shar_dir", type=str, default=None)
    p_pnc.add_argument("--output_manifest", type=str, default=None)
    p_pnc.add_argument("--output_dir", type=str, default=None, help="Optional local output dir for restored `cuts.*.jsonl*` (useful with `hf://` without re-uploading)")
    p_pnc.add_argument("--pnc_model", type=str, default=DEFAULT_PNC_MODEL)
    p_pnc.add_argument("--pnc_mode", choices=["always", "if_missing"], default="always")
    p_pnc.add_argument("--pnc_cache_db", type=str, default=None)
    p_pnc.add_argument("--pnc_batch_size", type=int, default=128)
    p_pnc.add_argument("--pnc_device", type=str, default=None)
    p_pnc.add_argument("--pnc_dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p_pnc.add_argument("--no_numbers_to_words", action="store_true")
    p_pnc.add_argument("--hf_repo", type=str, default=None, help="Optional HF dataset repo to re-upload updated cuts/manifests")
    p_pnc.add_argument("--hf_path_prefix", type=str, default=None, help="Optional subpath inside `--hf_repo` (e.g. `gs2`)")

    p_mt = sub.add_parser(
        "augment-multi-turn",
        help="Concatenate turns from existing Lhotse Shar shards into multi-turn speech Shar shards",
    )
    p_mt.add_argument("--shar_dir", type=str, required=True, help="Input Lhotse Shar dir(s) (comma-separated or hf://)")
    p_mt.add_argument("--output_dir", type=str, required=True)
    p_mt.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    p_mt.add_argument("--shard_size", type=int, default=1000)
    p_mt.add_argument("--max_hours", type=float, default=None, help="Maximum total hours of generated multi-turn audio (e.g. 1200)")
    p_mt.add_argument("--max_samples", type=int, default=None, help="Maximum number of generated multi-turn cuts")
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
    p_mt.add_argument("--repeat_source", action="store_true", default=None)
    p_mt.add_argument("--no_repeat_source", action="store_false", dest="repeat_source")
    p_mt.add_argument("--max_source_passes", type=int, default=100)
    p_mt.add_argument("--no_shuffle_shards", action="store_true")
    p_mt.add_argument("--balance_alpha", type=float, default=0.8)
    p_mt.add_argument("--corpus_weights", type=str, default=None)
    p_mt.add_argument("--text_mode", choices=["lowercase", "pnc"], default="pnc")
    p_mt.add_argument("--no_numbers_to_words", action="store_true")
    p_mt.add_argument("--tokenizer", type=str, default=None)
    p_mt.add_argument("--filter_ctc_invalid", action="store_true")
    p_mt.add_argument("--seed", type=int, default=42)
    _add_hf_upload_args(p_mt)

    p_ns = sub.add_parser(
        "augment-noise",
        help="Mix basic Lhotse Shar utterances with MUSAN noise/music into new Shar shards",
    )
    p_ns.add_argument("--shar_dir", type=str, required=True, help="Input Lhotse Shar dir(s) (comma-separated or hf://)")
    p_ns.add_argument("--output_dir", type=str, required=True)
    p_ns.add_argument("--musan_dir", type=str, default=None, help="Path to MUSAN root or subset directory")
    p_ns.add_argument("--musan_subsets", nargs="+", default=["noise", "music"], choices=["noise", "music", "speech"])
    p_ns.add_argument("--download_musan", action="store_true", help="Download OpenSLR MUSAN archive if --musan_dir is omitted")
    p_ns.add_argument("--download_dir", type=str, default=None)
    p_ns.add_argument("--noise_bank", type=str, default=None, help="Optional noise folder, .pt bank, or .jsonl manifest")
    p_ns.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    p_ns.add_argument("--shard_size", type=int, default=1000)
    p_ns.add_argument("--max_hours", type=float, default=None, help="Maximum total hours of generated noisy audio (e.g. 300)")
    p_ns.add_argument("--max_samples", type=int, default=None, help="Maximum number of generated noisy cuts")
    p_ns.add_argument("--min_duration", type=float, default=0.5)
    p_ns.add_argument("--max_duration", type=float, default=25.0)
    p_ns.add_argument("--snr_min_db", type=float, default=0.0)
    p_ns.add_argument("--snr_max_db", type=float, default=20.0)
    p_ns.add_argument("--peak_limit", type=float, default=0.99)
    p_ns.add_argument("--id_prefix", type=str, default="ns", help="Unique utterance ID prefix (distinct from multi-turn `mt`)")
    p_ns.add_argument("--repeat_source", action="store_true", default=None)
    p_ns.add_argument("--no_repeat_source", action="store_false", dest="repeat_source")
    p_ns.add_argument("--max_source_passes", type=int, default=100)
    p_ns.add_argument("--no_shuffle_shards", action="store_true")
    p_ns.add_argument("--balance_alpha", type=float, default=0.8)
    p_ns.add_argument("--corpus_weights", type=str, default=None)
    p_ns.add_argument("--text_mode", choices=["lowercase", "pnc"], default="pnc")
    p_ns.add_argument("--no_numbers_to_words", action="store_true")
    p_ns.add_argument("--tokenizer", type=str, default=None)
    p_ns.add_argument("--filter_ctc_invalid", action="store_true")
    p_ns.add_argument("--seed", type=int, default=42)
    _add_hf_upload_args(p_ns)

    p_s2 = sub.add_parser(
        "prepare-stage2",
        help="Filter Lhotse Shar/CutSet data for Stage 2 distillation (duration, text quality, optional DNSMOS) and export Shar",
    )
    p_s2.add_argument("--shar_dir", type=str, default=None, help="Input Lhotse Shar dir(s) (comma-separated or hf://)")
    p_s2.add_argument("--cuts", type=str, default=None, help="Optional input CutSet manifest")
    p_s2.add_argument("--output_dir", type=str, required=True)
    p_s2.add_argument("--audio_format", choices=["flac", "wav", "mp3"], default="flac")
    p_s2.add_argument("--shard_size", type=int, default=1000)
    p_s2.add_argument("--max_hours", type=float, default=2000.0, help="Target max hours for Stage 2 (e.g. 2000)")
    p_s2.add_argument("--max_samples", type=int, default=None)
    p_s2.add_argument("--min_duration", type=float, default=2.0)
    p_s2.add_argument("--max_duration", type=float, default=20.0)
    p_s2.add_argument("--min_words", type=int, default=5)
    p_s2.add_argument("--max_consecutive_repeats", type=int, default=3)
    p_s2.add_argument("--max_word_dominance", type=float, default=0.6)
    p_s2.add_argument("--min_dnsmos", type=float, default=None, help="Optional minimum DNSMOS score (requires `speechmos`)")
    p_s2.add_argument("--dnsmos_field", type=str, default="OVRL", choices=["OVRL", "SIG", "BAK", "P808_MOS"])
    p_s2.add_argument("--text_mode", choices=["lowercase", "pnc"], default="pnc")
    p_s2.add_argument("--no_numbers_to_words", action="store_true")
    p_s2.add_argument("--tokenizer", type=str, default=None)
    p_s2.add_argument("--no_filter_ctc_invalid", action="store_false", dest="filter_ctc_invalid")
    p_s2.add_argument("--no_shuffle_shards", action="store_true")
    p_s2.add_argument("--balance_alpha", type=float, default=0.8)
    p_s2.add_argument("--corpus_weights", type=str, default=None)
    p_s2.add_argument("--resume", action="store_true", help="Resume prepare-stage2 from stage2_state.json in output_dir")
    _add_hf_upload_args(p_s2)

    return parser.parse_args()


def run_lhotse_prep_from_config(cfg: LhotsePrepConfig) -> Dict[str, Any]:
    """Execute a Lhotse data-prep, P&C restoration, or SentencePiece action from a `LhotsePrepConfig`."""
    num_to_words = cfg.numbers_to_words
    if cfg.action == "prepare-gs2":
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

    if cfg.action == "subset":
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
            numbers_to_words=num_to_words,
        )

    if cfg.action == "to-shar":
        if cfg.shard_urls:
            uploader = _maybe_create_uploader(
                hf_repo=cfg.hf_repo,
                output_dir=cfg.output_dir,
                hf_path_prefix=cfg.hf_path_prefix,
                delete_after_upload=cfg.delete_after_upload,
                max_pending_uploads=cfg.max_pending_uploads,
            )
            return convert_tar_shards_to_lhotse_shar(
                shard_urls=cfg.shard_urls,
                output_dir=cfg.output_dir,
                audio_format=cfg.audio_format,
                shard_size=cfg.shard_size,
                max_hours=cfg.max_hours,
                uploader=uploader,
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

    if cfg.action == "export-hf-shar":
        samples, default_ds = _build_hf_sample_iterator(
            source=cfg.source,
            split=cfg.split,
            max_samples=cfg.max_samples,
            hf_slice_spec=cfg.hf_slice,
            yodas_config=cfg.yodas_config,
            yodas_require_pnc=cfg.yodas_require_pnc,
            cv_source=cfg.cv_source,
            cv_dir=cfg.cv_dir,
            cv_tsv=cfg.cv_tsv,
            cv_hf_repo=cfg.cv_hf_repo,
            cv_hf_config=cfg.cv_hf_config,
            cv_min_up_votes=cfg.cv_min_up_votes,
            cv_max_down_votes=cfg.cv_max_down_votes,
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
        uploader = _maybe_create_uploader(
            hf_repo=cfg.hf_repo,
            output_dir=cfg.output_dir,
            hf_path_prefix=cfg.hf_path_prefix,
            delete_after_upload=cfg.delete_after_upload,
            max_pending_uploads=cfg.max_pending_uploads,
        )
        eff_workers = resolve_num_workers(cfg.num_jobs)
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
        try:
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
                num_workers=cfg.num_jobs,
                resume=cfg.resume,
            )
        finally:
            if cache_store is not None:
                cache_store.close()

    if cfg.action == "restore-pnc":
        return restore_pnc_for_lhotse_cuts(
            cuts_path=cfg.cuts_path,
            shar_dir=cfg.shar_dir,
            output_manifest=cfg.output_manifest,
            pnc_model=cfg.pnc_model,
            pnc_mode=("always" if cfg.pnc_mode == "none" else cfg.pnc_mode),
            pnc_cache_db=cfg.pnc_cache_db,
            pnc_batch_size=cfg.pnc_batch_size,
            numbers_to_words=num_to_words,
            device=cfg.pnc_device,
            dtype=cfg.pnc_dtype,
            hf_repo=cfg.hf_repo,
            hf_path_prefix=cfg.hf_path_prefix,
            max_pending_uploads=cfg.max_pending_uploads,
        )

    if cfg.action == "augment-multi-turn":
        if not cfg.shar_dir:
            raise ValueError("`lhotse.shar_dir` is required for action='augment-multi-turn'.")
        tok = IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None
        uploader = _maybe_create_uploader(
            hf_repo=cfg.hf_repo,
            output_dir=cfg.output_dir,
            hf_path_prefix=cfg.hf_path_prefix,
            delete_after_upload=cfg.delete_after_upload,
            max_pending_uploads=cfg.max_pending_uploads,
        )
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
            numbers_to_words=num_to_words,
            tokenizer=tok,
            filter_ctc_invalid=cfg.filter_ctc_invalid,
            seed=cfg.seed,
            uploader=uploader,
            keep_cuts_local=cfg.keep_cuts_local,
            shard_offset=cfg.shard_offset,
        )

    if cfg.action == "augment-noise":
        if not cfg.shar_dir:
            raise ValueError("`lhotse.shar_dir` is required for action='augment-noise'.")
        tok = IndonesianBPETokenizer(cfg.tokenizer_path) if cfg.tokenizer_path else None
        uploader = _maybe_create_uploader(
            hf_repo=cfg.hf_repo,
            output_dir=cfg.output_dir,
            hf_path_prefix=cfg.hf_path_prefix,
            delete_after_upload=cfg.delete_after_upload,
            max_pending_uploads=cfg.max_pending_uploads,
        )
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
            numbers_to_words=num_to_words,
            tokenizer=tok,
            filter_ctc_invalid=cfg.filter_ctc_invalid,
            seed=cfg.seed,
            uploader=uploader,
            keep_cuts_local=cfg.keep_cuts_local,
            shard_offset=cfg.shard_offset,
        )

    if cfg.action == "train-tokenizer":
        shared_corpus = f"{cfg.tokenizer_output_prefix}.corpus.txt"
        export_lhotse_text_corpus(
            corpus_path=shared_corpus,
            cuts_path=cfg.cuts_path,
            supervisions_path=cfg.supervisions_path,
            shar_dir=cfg.shar_dir,
            max_lines=cfg.max_lines,
            text_mode=cfg.text_mode,
            numbers_to_words=num_to_words,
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
                numbers_to_words=num_to_words,
            )
        return trained

    raise ValueError(
        f"Unsupported lhotse action {cfg.action!r}; expected prepare-gs2, subset, to-shar, export-hf-shar, restore-pnc, augment-multi-turn, augment-noise, or train-tokenizer."
    )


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
    if args.command == "prepare-gs2":
        res = prepare_gigaspeech2_lhotse(
            corpus_dir=args.corpus_dir,
            output_dir=args.output_dir,
            languages=args.languages,
            num_jobs=args.num_jobs,
            write_cuts=not args.no_cuts,
        )
        summary = {
            lang: {part: {"cuts_path": info.get("cuts_path")} for part, info in parts.items()}
            for lang, parts in res.items()
        }
        print(json.dumps(summary, indent=2), flush=True)
    elif args.command == "subset":
        tok = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
        stats = create_lhotse_proxy_subset(
            cuts_path=args.cuts,
            recordings_path=args.recordings,
            supervisions_path=args.supervisions,
            shar_dir=args.shar_dir,
            output_manifest=args.output_manifest,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            max_hours=args.max_hours,
            max_cuts=args.max_cuts,
            shuffle=not args.no_shuffle,
            seed=args.seed,
            tokenizer=tok,
            filter_ctc_invalid=args.filter_ctc_invalid,
            text_mode=args.text_mode,
            numbers_to_words=(False if args.no_numbers_to_words else None),
        )
        print(json.dumps(stats), flush=True)
    elif args.command == "to-shar":
        if args.shard_urls:
            uploader = _maybe_create_uploader(
                hf_repo=args.hf_repo,
                output_dir=args.output_dir,
                hf_path_prefix=args.hf_path_prefix,
                delete_after_upload=(not args.no_delete_after_upload),
                max_pending_uploads=args.max_pending_uploads,
            )
            stats = convert_tar_shards_to_lhotse_shar(
                shard_urls=args.shard_urls,
                output_dir=args.output_dir,
                audio_format=args.audio_format,
                shard_size=args.shard_size,
                max_hours=args.max_hours,
                uploader=uploader,
                keep_cuts_local=args.keep_cuts_local,
                shard_offset=args.shard_offset,
            )
            print(json.dumps(stats), flush=True)
        else:
            cuts = load_lhotse_cuts(
                cuts_path=args.cuts,
                recordings_path=args.recordings,
                supervisions_path=args.supervisions,
                trim_to_supervisions=bool(args.recordings),
            )
            out = export_lhotse_shar(
                cuts=cuts,
                output_dir=args.output_dir,
                audio_format=args.audio_format,
                shard_size=args.shard_size,
                num_jobs=args.num_jobs,
            )
            print(json.dumps({k: len(v) for k, v in out.items()}), flush=True)
    elif args.command == "export-hf-shar":
        num_to_words = not args.no_numbers_to_words
        samples, default_ds = _build_hf_sample_iterator(
            source=args.source,
            split=args.split,
            max_samples=args.max_samples,
            hf_slice_spec=args.hf_slice,
            yodas_config=args.yodas_config,
            yodas_require_pnc=args.yodas_require_pnc,
            cv_source=args.cv_source,
            cv_dir=args.cv_dir,
            cv_tsv=args.cv_tsv,
            cv_hf_repo=args.cv_hf_repo,
            cv_hf_config=args.cv_hf_config,
            cv_min_up_votes=args.cv_min_up_votes,
            cv_max_down_votes=args.cv_max_down_votes,
        )
        tok = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
        restorer, cache_store = _build_restorer_and_cache(
            pnc_mode=args.pnc_mode,
            pnc_model=args.pnc_model,
            pnc_cache_db=args.pnc_cache_db,
            pnc_batch_size=args.pnc_batch_size,
            pnc_device=args.pnc_device,
            pnc_dtype=args.pnc_dtype,
            numbers_to_words=num_to_words,
        )
        uploader = _maybe_create_uploader(
            hf_repo=args.hf_repo,
            output_dir=args.output_dir,
            hf_path_prefix=args.hf_path_prefix,
            delete_after_upload=(not args.no_delete_after_upload),
            max_pending_uploads=args.max_pending_uploads,
        )
        eff_workers = resolve_num_workers(args.num_workers)
        par_stats: Optional[Dict[str, Any]] = None
        if (
            args.source.strip().lower() == "gs2"
            and args.pnc_mode == "none"
            and eff_workers > 1
            and args.max_samples is None
        ):
            par_stats = export_gs2_hf_parallel_to_lhotse_shar(
                split=(args.split or "train"),
                output_dir=args.output_dir,
                hf_slice_spec=args.hf_slice,
                audio_format=args.audio_format,
                shard_size=args.shard_size,
                max_hours=args.max_hours,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                text_mode=args.text_mode,
                numbers_to_words=num_to_words,
                tokenizer_model_path=args.tokenizer,
                filter_ctc_invalid=args.filter_ctc_invalid,
                uploader=uploader,
                keep_cuts_local=args.keep_cuts_local,
                shard_offset=args.shard_offset,
                num_workers=eff_workers,
                resume=args.resume,
            )
        if par_stats is not None:
            if cache_store is not None:
                cache_store.close()
            print(json.dumps(par_stats), flush=True)
            return
        try:
            stats = export_samples_to_lhotse_shar(
                samples=samples,
                output_dir=args.output_dir,
                audio_format=args.audio_format,
                shard_size=args.shard_size,
                max_hours=args.max_hours,
                max_samples=args.max_samples,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                text_mode=args.text_mode,
                numbers_to_words=num_to_words,
                pnc_restorer=restorer,
                pnc_mode=args.pnc_mode,
                pnc_cache=cache_store,
                pnc_batch_size=args.pnc_batch_size,
                tokenizer=tok,
                filter_ctc_invalid=args.filter_ctc_invalid,
                default_dataset=default_ds,
                uploader=uploader,
                keep_cuts_local=args.keep_cuts_local,
                shard_offset=args.shard_offset,
                num_workers=eff_workers,
                resume=args.resume,
            )
        finally:
            if cache_store is not None:
                cache_store.close()
        print(json.dumps(stats), flush=True)
    elif args.command == "restore-pnc":
        stats = restore_pnc_for_lhotse_cuts(
            cuts_path=args.cuts,
            shar_dir=args.shar_dir,
            output_manifest=args.output_manifest,
            output_dir=args.output_dir,
            pnc_model=args.pnc_model,
            pnc_mode=args.pnc_mode,
            pnc_cache_db=args.pnc_cache_db,
            pnc_batch_size=args.pnc_batch_size,
            numbers_to_words=(not args.no_numbers_to_words),
            device=args.pnc_device,
            dtype=args.pnc_dtype,
            hf_repo=args.hf_repo,
            hf_path_prefix=args.hf_path_prefix,
        )
        print(json.dumps(stats), flush=True)
    elif args.command == "train-tokenizer":
        num_to_words = False if args.no_numbers_to_words else None
        shared_corpus = f"{args.output_prefix}.corpus.txt"
        export_lhotse_text_corpus(
            corpus_path=shared_corpus,
            cuts_path=args.cuts,
            supervisions_path=args.supervisions,
            shar_dir=args.shar_dir,
            max_lines=args.max_lines,
            text_mode=args.text_mode,
            numbers_to_words=num_to_words,
        )
        trained: Dict[int, str] = {}
        for vs in args.vocab_size:
            prefix = (
                args.output_prefix
                if len(args.vocab_size) == 1
                else f"{args.output_prefix}_bpe{vs}"
            )
            model_path = train_tokenizer_from_lhotse(
                output_prefix=prefix,
                vocab_size=vs,
                max_lines=args.max_lines,
                num_threads=args.num_threads,
                corpus_txt_path=shared_corpus,
                text_mode=args.text_mode,
                numbers_to_words=num_to_words,
            )
            trained[vs] = model_path
        print(json.dumps(trained, indent=2), flush=True)
    elif args.command == "augment-multi-turn":
        tok = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
        uploader = _maybe_create_uploader(
            hf_repo=args.hf_repo,
            output_dir=args.output_dir,
            hf_path_prefix=args.hf_path_prefix,
            delete_after_upload=(not args.no_delete_after_upload),
            max_pending_uploads=args.max_pending_uploads,
        )
        stats = augment_shar_multi_turn(
            shar_dir=args.shar_dir,
            output_dir=args.output_dir,
            audio_format=args.audio_format,
            shard_size=args.shard_size,
            max_hours=args.max_hours,
            max_samples=args.max_samples,
            min_turns=args.min_turns,
            max_turns=args.max_turns,
            min_turn_duration_sec=args.min_turn_duration,
            max_turn_duration_sec=args.max_turn_duration,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            gap_sec_range=(args.gap_min_sec, args.gap_max_sec),
            fade_sec=args.fade_sec,
            normalize_rms=(not args.no_normalize_rms),
            target_rms=args.target_rms,
            max_gain_db=args.max_gain_db,
            pool_size=args.pool_size,
            repeat_source=args.repeat_source,
            max_source_passes=args.max_source_passes,
            shuffle_shards=(not args.no_shuffle_shards),
            balance_alpha=args.balance_alpha,
            corpus_weights=args.corpus_weights,
            text_mode=args.text_mode,
            numbers_to_words=(False if args.no_numbers_to_words else None),
            tokenizer=tok,
            filter_ctc_invalid=args.filter_ctc_invalid,
            seed=args.seed,
            uploader=uploader,
            keep_cuts_local=args.keep_cuts_local,
            shard_offset=args.shard_offset,
        )
        print(json.dumps(stats), flush=True)
    elif args.command == "prepare-stage2":
        tok = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
        uploader = _maybe_create_uploader(
            hf_repo=args.hf_repo,
            output_dir=args.output_dir,
            hf_path_prefix=args.hf_path_prefix,
            delete_after_upload=(not args.no_delete_after_upload),
            max_pending_uploads=args.max_pending_uploads,
        )
        stats = prepare_stage2_shar(
            shar_dir=args.shar_dir,
            cuts_path=args.cuts,
            output_dir=args.output_dir,
            audio_format=args.audio_format,
            shard_size=args.shard_size,
            max_hours=args.max_hours,
            max_samples=args.max_samples,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            min_words=args.min_words,
            max_consecutive_repeats=args.max_consecutive_repeats,
            max_word_dominance=args.max_word_dominance,
            min_dnsmos=args.min_dnsmos,
            dnsmos_field=args.dnsmos_field,
            text_mode=args.text_mode,
            numbers_to_words=(False if args.no_numbers_to_words else None),
            tokenizer=tok,
            filter_ctc_invalid=args.filter_ctc_invalid,
            shuffle_shards=(not args.no_shuffle_shards),
            balance_alpha=args.balance_alpha,
            corpus_weights=args.corpus_weights,
            uploader=uploader,
            keep_cuts_local=args.keep_cuts_local,
            shard_offset=args.shard_offset,
            resume=args.resume,
        )
        print(json.dumps(stats), flush=True)
    elif args.command == "augment-noise":
        tok = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
        uploader = _maybe_create_uploader(
            hf_repo=args.hf_repo,
            output_dir=args.output_dir,
            hf_path_prefix=args.hf_path_prefix,
            delete_after_upload=(not args.no_delete_after_upload),
            max_pending_uploads=args.max_pending_uploads,
        )
        stats = augment_shar_noise(
            shar_dir=args.shar_dir,
            output_dir=args.output_dir,
            musan_dir=args.musan_dir,
            musan_subsets=args.musan_subsets,
            download_musan=args.download_musan,
            download_dir=args.download_dir,
            noise_bank=args.noise_bank,
            audio_format=args.audio_format,
            shard_size=args.shard_size,
            max_hours=args.max_hours,
            max_samples=args.max_samples,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            snr_range=(args.snr_min_db, args.snr_max_db),
            peak_limit=args.peak_limit,
            id_prefix=args.id_prefix,
            repeat_source=args.repeat_source,
            max_source_passes=args.max_source_passes,
            shuffle_shards=(not args.no_shuffle_shards),
            balance_alpha=args.balance_alpha,
            corpus_weights=args.corpus_weights,
            text_mode=args.text_mode,
            numbers_to_words=(False if args.no_numbers_to_words else None),
            tokenizer=tok,
            filter_ctc_invalid=args.filter_ctc_invalid,
            seed=args.seed,
            uploader=uploader,
            keep_cuts_local=args.keep_cuts_local,
            shard_offset=args.shard_offset,
        )
        print(json.dumps(stats), flush=True)
    elif args.command == "prepare-stage2":
        tok = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
        uploader = _maybe_create_uploader(
            hf_repo=args.hf_repo,
            output_dir=args.output_dir,
            hf_path_prefix=args.hf_path_prefix,
            delete_after_upload=(not args.no_delete_after_upload),
            max_pending_uploads=args.max_pending_uploads,
        )
        stats = prepare_stage2_shar(
            shar_dir=args.shar_dir,
            cuts_path=args.cuts,
            output_dir=args.output_dir,
            audio_format=args.audio_format,
            shard_size=args.shard_size,
            max_hours=args.max_hours,
            max_samples=args.max_samples,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            min_words=args.min_words,
            max_consecutive_repeats=args.max_consecutive_repeats,
            max_word_dominance=args.max_word_dominance,
            min_dnsmos=args.min_dnsmos,
            dnsmos_field=args.dnsmos_field,
            text_mode=args.text_mode,
            numbers_to_words=(False if args.no_numbers_to_words else None),
            tokenizer=tok,
            filter_ctc_invalid=args.filter_ctc_invalid,
            shuffle_shards=(not args.no_shuffle_shards),
            balance_alpha=args.balance_alpha,
            corpus_weights=args.corpus_weights,
            uploader=uploader,
            keep_cuts_local=args.keep_cuts_local,
            shard_offset=args.shard_offset,
            resume=args.resume,
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

