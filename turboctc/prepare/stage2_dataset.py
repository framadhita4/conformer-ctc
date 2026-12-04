"""Prepare a curated, mixed Stage 2 distillation dataset (GigaSpeech 2 subset + Mozilla Common Voice)."""

import argparse
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.sources import (
    export_interleaved_speech_sources,
    is_stage2_text_clean,
    iter_common_voice_hf,
    iter_common_voice_tsv,
    iter_gigaspeech2_manifest,
    iter_gigaspeech2_shards,
)
from turboctc.preprocessing.text import IndonesianBPETokenizer


def prepare_stage2_mixed_dataset(
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    gs2_samples: Optional[Iterable[Dict[str, Any]]] = None,
    cv_samples: Optional[Iterable[Dict[str, Any]]] = None,
    gs2_max_hours: Optional[float] = None,
    cv_max_hours: Optional[float] = None,
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 20.0,
    min_words: int = 5,
    max_consecutive_repeats: int = 3,
    max_word_dominance: float = 0.6,
    write_tar_shards: bool = True,
    shard_size_mb: int = 512,
    frame_rate_hz: float = 12.5,
    log_every: int = 500,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Filter, mix, normalize, and export Stage 2 dataset to JSONL + `.tar` shards."""
    source_specs: List[Tuple[str, Iterable[Dict[str, Any]], Optional[float]]] = []
    if gs2_samples is not None:
        source_specs.append(("gigaspeech2_id", gs2_samples, gs2_max_hours))
    if cv_samples is not None:
        source_specs.append(("common_voice_id", cv_samples, cv_max_hours))
    if not source_specs:
        raise ValueError("Provide at least one source (`gs2_samples` or `cv_samples`).")

    stats = export_interleaved_speech_sources(
        source_specs=source_specs,
        tokenizer=tokenizer,
        output_dir=output_dir,
        split_name="stage2_train",
        shard_subdir="stage2_shards",
        manifest_name="stage2_train.jsonl",
        text_filter=lambda norm: is_stage2_text_clean(
            norm,
            min_words=min_words,
            max_consecutive_repeats=max_consecutive_repeats,
            max_word_dominance=max_word_dominance,
        ),
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        frame_rate_hz=frame_rate_hz,
        log_every=log_every,
        on_shard_closed=on_shard_closed,
    )
    stats["dropped_stage2_text"] = stats.pop("dropped_text_filter", 0)
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare mixed Stage 2 distillation dataset (GigaSpeech 2 shards + Mozilla Common Voice)."
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)

    parser.add_argument("--gs2_shard_urls", type=str, default=None)
    parser.add_argument("--gs2_manifest", type=str, default=None)
    parser.add_argument("--gs2_max_hours", type=float, default=75.0)
    parser.add_argument("--gs2_max_samples", type=int, default=None)

    parser.add_argument("--cv_source", choices=["none", "hf", "tsv"], default="hf")
    parser.add_argument("--cv_dir", type=str, default=None)
    parser.add_argument("--cv_tsv", type=str, default="validated.tsv")
    parser.add_argument("--cv_hf_repo", type=str, default="fsicoli/common_voice_17_0")
    parser.add_argument("--cv_hf_config", type=str, default="id")
    parser.add_argument("--cv_split", type=str, default="validated")
    parser.add_argument("--cv_min_up_votes", type=int, default=1)
    parser.add_argument("--cv_max_down_votes", type=int, default=0)
    parser.add_argument("--cv_max_hours", type=float, default=75.0)
    parser.add_argument("--cv_max_samples", type=int, default=None)

    parser.add_argument("--min_duration", type=float, default=2.0)
    parser.add_argument("--max_duration", type=float, default=20.0)
    parser.add_argument("--min_words", type=int, default=5)
    parser.add_argument("--max_consecutive_repeats", type=int, default=3)
    parser.add_argument("--max_word_dominance", type=float, default=0.6)

    parser.add_argument("--no_tar_shards", action="store_true")
    parser.add_argument("--shard_size_mb", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--hf_repo", type=str, default=None)
    parser.add_argument("--no_delete_after_upload", action="store_true")
    parser.add_argument("--max_pending_uploads", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tokenizer = IndonesianBPETokenizer(args.tokenizer)
    write_tar = not args.no_tar_shards

    gs2_iter: Optional[Iterable[Dict[str, Any]]] = None
    if args.gs2_shard_urls:
        gs2_iter = iter_gigaspeech2_shards(args.gs2_shard_urls, max_samples=args.gs2_max_samples)
    elif args.gs2_manifest:
        gs2_iter = iter_gigaspeech2_manifest(args.gs2_manifest, max_samples=args.gs2_max_samples)

    cv_iter: Optional[Iterable[Dict[str, Any]]] = None
    if args.cv_source == "tsv":
        if not args.cv_dir:
            raise ValueError("--cv_dir is required when --cv_source tsv")
        cv_iter = iter_common_voice_tsv(
            cv_dir=args.cv_dir,
            tsv_name=args.cv_tsv,
            min_up_votes=args.cv_min_up_votes,
            max_down_votes=args.cv_max_down_votes,
            max_samples=args.cv_max_samples,
        )
    elif args.cv_source == "hf":
        cv_iter = iter_common_voice_hf(
            repo_id=args.cv_hf_repo,
            config_name=args.cv_hf_config,
            split=args.cv_split,
            min_up_votes=args.cv_min_up_votes,
            max_down_votes=args.cv_max_down_votes,
            max_samples=args.cv_max_samples,
        )

    uploader: Optional[HFShardUploader] = None
    if args.hf_repo:
        if not write_tar:
            raise ValueError("--hf_repo requires tar shards (omit --no_tar_shards).")
        uploader = HFShardUploader(
            repo_id=args.hf_repo,
            base_dir=args.output_dir,
            delete_after_upload=not args.no_delete_after_upload,
            max_pending=args.max_pending_uploads,
        )

    try:
        stats = prepare_stage2_mixed_dataset(
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            gs2_samples=gs2_iter,
            cv_samples=cv_iter,
            gs2_max_hours=args.gs2_max_hours,
            cv_max_hours=args.cv_max_hours,
            min_duration_sec=args.min_duration,
            max_duration_sec=args.max_duration,
            min_words=args.min_words,
            max_consecutive_repeats=args.max_consecutive_repeats,
            max_word_dominance=args.max_word_dominance,
            write_tar_shards=write_tar,
            shard_size_mb=args.shard_size_mb,
            log_every=args.log_every,
            on_shard_closed=(uploader.enqueue if uploader is not None else None),
        )
        if uploader is not None:
            uploader.close(
                extra_files=[os.path.join(args.output_dir, "stage2_train.jsonl"), args.tokenizer]
            )
            uploader = None
    finally:
        if uploader is not None:
            uploader.close()

    print(f"[Stage 2 Dataset] Finished: {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
