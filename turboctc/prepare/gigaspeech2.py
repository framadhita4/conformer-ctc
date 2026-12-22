"""Gate 1 (CPU-only): Prepare, normalize, tokenize, and filter GigaSpeech 2 Indonesian."""

import argparse
import json
import os
from typing import Dict, Iterator, Optional

from turboctc.prepare.gs2_filter import (
    _cpu_worker_task,
    _init_cpu_worker,
    filter_and_prepare_records,
    train_tokenizer_from_texts,
)
from turboctc.prepare.gs2_parallel import _hf_shard_worker, _try_prepare_hf_parallel
from turboctc.prepare.gs2_streams import (
    _iter_hf_gigaspeech2_id,
    _iter_hf_gigaspeech2_texts,
    _iter_tsv_samples,
    _load_hf_tsv_map,
)
from turboctc.prepare.hf_gs2 import GS2_HF_SPLIT_TO_TSV, parse_hf_slice
from turboctc.prepare.io import HFShardUploader, resolve_num_workers
from turboctc.preprocessing.text import IndonesianBPETokenizer

_HF_SPLIT_TO_TSV = GS2_HF_SPLIT_TO_TSV

__all__ = [
    "_HF_SPLIT_TO_TSV",
    "_cpu_worker_task",
    "_hf_shard_worker",
    "_init_cpu_worker",
    "_iter_hf_gigaspeech2_id",
    "_iter_hf_gigaspeech2_texts",
    "_iter_tsv_samples",
    "_load_hf_tsv_map",
    "_try_prepare_hf_parallel",
    "filter_and_prepare_records",
    "main",
    "parse_hf_slice",
    "train_tokenizer_from_texts",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate 1: Prepare GigaSpeech 2 Indonesian (CPU-only)")
    parser.add_argument("--source", choices=["hf", "tsv"], required=True)
    parser.add_argument("--tsv_path", type=str, default=None, help="Input TSV for --source tsv")
    parser.add_argument("--split", type=str, default="train", help="Split name (e.g., train, dev, refined)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tokenizer_model", type=str, default=None, help="Existing .model path")
    parser.add_argument("--train_tokenizer", action="store_true", help="Train SentencePiece BPE first")
    parser.add_argument("--vocab_size", type=int, default=2560)
    parser.add_argument("--min_duration", type=float, default=0.5)
    parser.add_argument("--max_duration", type=float, default=25.0)
    parser.add_argument("--max_hours", type=float, default=None, help="Cap exported hours (e.g., 50 for Gate 3)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--write_tar_shards", action="store_true")
    parser.add_argument("--shard_size_mb", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--hf_repo", type=str, default=None)
    parser.add_argument("--no_delete_after_upload", action="store_true")
    parser.add_argument("--max_pending_uploads", type=int, default=2)
    parser.add_argument("--hf_slice", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    num_workers = resolve_num_workers(args.num_workers)
    hf_slice = parse_hf_slice(args.hf_slice)
    shard_subdir = f"{args.split}_shards/part{hf_slice[0]}" if hf_slice is not None else f"{args.split}_shards"
    manifest_name = f"{args.split}_part{hf_slice[0]}.jsonl" if hf_slice is not None else f"{args.split}.jsonl"

    def _get_iter(defer_audio_info: bool = False) -> Iterator[Dict]:
        if args.source == "hf":
            return _iter_hf_gigaspeech2_id(split=args.split, max_samples=args.max_samples, hf_slice=hf_slice)
        if not args.tsv_path:
            raise ValueError("--tsv_path is required when --source tsv")
        return _iter_tsv_samples(
            args.tsv_path, dataset_name=f"gigaspeech2_id_{args.split}", defer_audio_info=defer_audio_info
        )

    tok_path = args.tokenizer_model
    if args.train_tokenizer or tok_path is None:
        prefix = os.path.join(args.output_dir, f"spm_id_bpe{args.vocab_size}")
        print(f"[Gate 1] Training Indonesian BPE tokenizer (vocab_size={args.vocab_size}, blank_id=0, threads={num_workers})...")
        text_iter = (
            _iter_hf_gigaspeech2_texts(split=args.split, max_samples=args.max_samples)
            if args.source == "hf"
            else (row["text"] for row in _get_iter(defer_audio_info=True))
        )
        tok_path = train_tokenizer_from_texts(text_iter, output_prefix=prefix, vocab_size=args.vocab_size, num_threads=num_workers)
        print(f"[Gate 1] Tokenizer saved to {tok_path}")

    tokenizer = IndonesianBPETokenizer(tok_path)
    uploader: Optional[HFShardUploader] = None
    if args.hf_repo:
        if not args.write_tar_shards:
            raise ValueError("--hf_repo requires --write_tar_shards.")
        uploader = HFShardUploader(
            repo_id=args.hf_repo, base_dir=args.output_dir,
            delete_after_upload=not args.no_delete_after_upload, max_pending=args.max_pending_uploads,
        )

    on_shard_closed = uploader.enqueue if uploader is not None else None
    try:
        stats: Optional[Dict[str, float]] = None
        if args.source == "hf" and num_workers > 1 and args.max_samples is None:
            os.makedirs(args.output_dir, exist_ok=True)
            stats = _try_prepare_hf_parallel(
                split=args.split, tokenizer=tokenizer, output_dir=args.output_dir,
                min_duration_sec=args.min_duration, max_duration_sec=args.max_duration,
                max_hours=args.max_hours, write_tar_shards=args.write_tar_shards,
                shard_size_mb=args.shard_size_mb, frame_rate_hz=12.5, log_every=1000,
                num_workers=num_workers, hf_slice=hf_slice, shard_subdir=shard_subdir,
                manifest_name=manifest_name, on_shard_closed=on_shard_closed,
            )
        if stats is None:
            stats = filter_and_prepare_records(
                samples=_get_iter(defer_audio_info=(args.source == "tsv" and num_workers > 1)),
                tokenizer=tokenizer, output_dir=args.output_dir, split_name=args.split,
                min_duration_sec=args.min_duration, max_duration_sec=args.max_duration,
                max_hours=args.max_hours, write_tar_shards=args.write_tar_shards,
                shard_size_mb=args.shard_size_mb, num_workers=num_workers,
                shard_subdir=shard_subdir, manifest_name=manifest_name, on_shard_closed=on_shard_closed,
            )
        if uploader is not None:
            uploader.close(extra_files=[os.path.join(args.output_dir, manifest_name), tok_path])
            uploader = None
    finally:
        if uploader is not None:
            uploader.close()

    print(f"[Gate 1] Finished `{args.split}`: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
