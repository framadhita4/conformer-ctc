"""Gate 1 (CPU-only): Prepare, normalize, tokenize, and filter GigaSpeech 2 Indonesian.

Supports:
  1. Training a SentencePiece BPE tokenizer (2,048 - 4,096 tokens, ID 0 reserved for <blank>).
  2. Strict filtering:
       - Drop audio < min_duration_sec (0.5 s) or > max_duration_sec (25.0 s).
       - Drop empty transcripts after Indonesian text normalization.
       - Drop samples where token_count + adjacent_repeats >= floor(duration_sec * 12.5).
  3. Writing filtered JSONL manifests (`train.jsonl`, `dev.jsonl`) or WebDataset `.tar` shards
     for disk-safe streaming on Kaggle.
"""

import argparse
import io
import json
import os
import tarfile
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from turboctc.text import (
    IndonesianBPETokenizer,
    is_ctc_length_valid,
    normalize_indonesian_text,
)


def _iter_hf_gigaspeech2_id(split: str = "train", max_samples: Optional[int] = None) -> Iterator[Dict]:
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    ds = load_dataset("speechcolab/gigaspeech2", "id", split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    for i, row in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break
        audio = row["audio"]
        arr = audio["array"]
        sr = int(audio["sampling_rate"])
        dur = float(len(arr) / float(sr))
        yield {
            "id": str(row.get("__key__", row.get("segment_id", f"{split}_{i:08d}"))),
            "audio_array": arr,
            "sample_rate": sr,
            "duration": dur,
            "text": row.get("text", row.get("sentence", "")),
            "dataset": f"gigaspeech2_id_{split}",
        }


def _iter_tsv_samples(tsv_path: str, dataset_name: str = "gigaspeech2_id") -> Iterator[Dict]:
    """Read tab-separated manifest: `audio_path<TAB>text[<TAB>duration_sec]`."""
    with open(tsv_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            audio_path = parts[0].strip()
            text = parts[1].strip()
            if len(parts) >= 3:
                dur = float(parts[2])
            else:
                import soundfile as sf

                info = sf.info(audio_path)
                dur = float(info.frames / float(info.samplerate))
            yield {
                "id": f"utt_{idx:08d}",
                "audio_path": audio_path,
                "duration": dur,
                "text": text,
                "dataset": dataset_name,
            }


def filter_and_prepare_records(
    samples: Iterable[Dict],
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    split_name: str = "train",
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    max_hours: Optional[float] = None,
    write_tar_shards: bool = False,
    shard_size_mb: int = 512,
    frame_rate_hz: float = 12.5,
) -> Dict[str, float]:
    """Filter samples on CPU and export either JSONL manifest or WebDataset `.tar` shards."""
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, f"{split_name}.jsonl")

    stats = {
        "total_seen": 0,
        "kept": 0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "kept_hours": 0.0,
    }
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    kept_sec = 0.0

    shard_idx = 0
    shard_bytes = 0
    max_shard_bytes = shard_size_mb * 1024 * 1024
    tar_fh: Optional[tarfile.TarFile] = None
    if write_tar_shards:
        shard_dir = os.path.join(output_dir, f"{split_name}_shards")
        os.makedirs(shard_dir, exist_ok=True)
        tar_fh = tarfile.open(os.path.join(shard_dir, f"shard-{shard_idx:06d}.tar"), "w")

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for sample in samples:
            stats["total_seen"] += 1
            dur = float(sample["duration"])
            if dur < min_duration_sec or dur > max_duration_sec:
                stats["dropped_duration"] += 1
                continue

            norm_text = normalize_indonesian_text(str(sample["text"]))
            if not norm_text:
                stats["dropped_empty_text"] += 1
                continue

            token_ids = tokenizer.encode(norm_text)
            if not is_ctc_length_valid(dur, token_ids, frame_rate_hz=frame_rate_hz):
                stats["dropped_ctc_length"] += 1
                continue

            if kept_sec + dur > max_sec:
                break

            key = str(sample.get("id", f"{split_name}_{stats['kept']:08d}"))
            record = {
                "id": key,
                "audio_path": sample.get("audio_path", ""),
                "duration": round(dur, 4),
                "dataset": sample.get("dataset", "gigaspeech2_id"),
                "text": norm_text,
                "token_ids": token_ids,
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")

            if tar_fh is not None:
                if "audio_array" in sample:
                    import soundfile as sf

                    audio_buf = io.BytesIO()
                    sf.write(audio_buf, sample["audio_array"], int(sample["sample_rate"]), format="FLAC")
                    audio_bytes = audio_buf.getvalue()
                    audio_ext = "flac"
                elif sample.get("audio_path"):
                    with open(sample["audio_path"], "rb") as af:
                        audio_bytes = af.read()
                    audio_ext = os.path.splitext(sample["audio_path"])[1].lstrip(".") or "wav"
                else:
                    raise ValueError("Tar shard export requires `audio_array` or `audio_path`")

                meta_bytes = json.dumps(record, ensure_ascii=False).encode("utf-8")
                for fname, payload in [(f"{key}.{audio_ext}", audio_bytes), (f"{key}.json", meta_bytes)]:
                    info = tarfile.TarInfo(name=fname)
                    info.size = len(payload)
                    tar_fh.addfile(info, io.BytesIO(payload))
                    shard_bytes += len(payload)

                if shard_bytes >= max_shard_bytes:
                    tar_fh.close()
                    shard_idx += 1
                    shard_bytes = 0
                    tar_fh = tarfile.open(
                        os.path.join(output_dir, f"{split_name}_shards", f"shard-{shard_idx:06d}.tar"),
                        "w",
                    )

            stats["kept"] += 1
            kept_sec += dur

    if tar_fh is not None:
        tar_fh.close()

    stats["kept_hours"] = round(kept_sec / 3600.0, 3)
    return stats


def train_tokenizer_from_texts(
    texts: Iterable[str],
    output_prefix: str,
    vocab_size: int = 2048,
    max_lines: int = 2_000_000,
) -> str:
    """Normalize transcripts to a temporary corpus file and train SentencePiece BPE."""
    out_dir = os.path.dirname(output_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    corpus_path = f"{output_prefix}.corpus.txt"
    count = 0
    with open(corpus_path, "w", encoding="utf-8") as f:
        for raw in texts:
            norm = normalize_indonesian_text(str(raw))
            if norm:
                f.write(norm + "\n")
                count += 1
                if count >= max_lines:
                    break
    return IndonesianBPETokenizer.train(
        input_txt_path=corpus_path,
        model_prefix=output_prefix,
        vocab_size=vocab_size,
        input_sentence_size=min(count, max_lines),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1: Prepare GigaSpeech 2 Indonesian (CPU-only)")
    parser.add_argument("--source", choices=["hf", "tsv"], required=True)
    parser.add_argument("--tsv_path", type=str, default=None, help="Input TSV for --source tsv")
    parser.add_argument("--split", type=str, default="train", help="Split name (e.g., train, dev, refined)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tokenizer_model", type=str, default=None, help="Existing .model path")
    parser.add_argument("--train_tokenizer", action="store_true", help="Train SentencePiece BPE first")
    parser.add_argument("--vocab_size", type=int, default=2048)
    parser.add_argument("--min_duration", type=float, default=0.5)
    parser.add_argument("--max_duration", type=float, default=25.0)
    parser.add_argument("--max_hours", type=float, default=None, help="Cap exported hours (e.g., 50 for Gate 3)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--write_tar_shards", action="store_true")
    parser.add_argument("--shard_size_mb", type=int, default=512)
    args = parser.parse_args()

    def _get_iter() -> Iterator[Dict]:
        if args.source == "hf":
            return _iter_hf_gigaspeech2_id(split=args.split, max_samples=args.max_samples)
        if not args.tsv_path:
            raise ValueError("--tsv_path is required when --source tsv")
        return _iter_tsv_samples(args.tsv_path, dataset_name=f"gigaspeech2_id_{args.split}")

    tok_path = args.tokenizer_model
    if args.train_tokenizer or tok_path is None:
        prefix = os.path.join(args.output_dir, f"spm_id_bpe{args.vocab_size}")
        print(f"[Gate 1] Training Indonesian BPE tokenizer (vocab_size={args.vocab_size}, blank_id=0)...")
        tok_path = train_tokenizer_from_texts(
            (row["text"] for row in _get_iter()),
            output_prefix=prefix,
            vocab_size=args.vocab_size,
        )
        print(f"[Gate 1] Tokenizer saved to {tok_path}")

    tokenizer = IndonesianBPETokenizer(tok_path)
    stats = filter_and_prepare_records(
        samples=_get_iter(),
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        split_name=args.split,
        min_duration_sec=args.min_duration,
        max_duration_sec=args.max_duration,
        max_hours=args.max_hours,
        write_tar_shards=args.write_tar_shards,
        shard_size_mb=args.shard_size_mb,
    )
    print(f"[Gate 1] Finished `{args.split}`: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
