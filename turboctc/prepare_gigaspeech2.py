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


_HF_SPLIT_TO_TSV: Dict[str, Tuple[str, str]] = {
    "train": ("train", "data/id/train_refined.tsv"),
    "train_refined": ("train", "data/id/train_refined.tsv"),
    "train_raw": ("train", "data/id/train_raw.tsv"),
    "dev": ("dev", "data/id/dev.tsv"),
    "test": ("test", "data/id/test.tsv"),
}


def _resolve_hf_split_and_tsv(split: str) -> Tuple[str, Optional[str]]:
    if split in _HF_SPLIT_TO_TSV:
        return _HF_SPLIT_TO_TSV[split]
    return split, None


def _load_hf_tsv_map(tsv_filename: str) -> Dict[str, str]:
    """Download and parse `<segment_id>\\t<text>` TSV from `speechcolab/gigaspeech2`."""
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id="speechcolab/gigaspeech2",
        filename=tsv_filename,
        repo_type="dataset",
    )
    mapping: Dict[str, str] = {}
    with open(local_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            seg_id = parts[0].strip()
            text = parts[1].strip()
            if seg_id:
                mapping[seg_id] = text
    return mapping


def _extract_hf_audio(row: Dict) -> Optional[Dict]:
    """Safely extract audio payload + metadata from an HF dataset row, or `None` if unavailable."""
    audio = row.get("audio")
    if audio is None:
        audio = row.get("wav")
    if audio is None:
        return None

    if isinstance(audio, dict):
        path = audio.get("path")
        arr = audio.get("array")
        sr = audio.get("sampling_rate")
        if arr is not None and sr is not None:
            sr_int = int(sr)
            if sr_int <= 0 or len(arr) == 0:
                return None
            return {
                "audio_array": arr,
                "sample_rate": sr_int,
                "duration": float(len(arr) / float(sr_int)),
                "path": path,
            }
        raw_bytes = audio.get("bytes")
        if raw_bytes:
            import soundfile as sf

            try:
                info = sf.info(io.BytesIO(raw_bytes))
            except Exception:
                return None
            sr_int = int(info.samplerate)
            if sr_int <= 0 or info.frames <= 0:
                return None
            ext = os.path.splitext(str(path or ""))[1].lstrip(".").lower() or "wav"
            return {
                "audio_bytes": raw_bytes,
                "audio_ext": ext,
                "sample_rate": sr_int,
                "channels": int(info.channels),
                "duration": float(info.frames / float(sr_int)),
                "path": path,
            }
        return None

    # Support datasets >= 4.0 torchcodec AudioDecoder objects
    if hasattr(audio, "get_all_samples"):
        try:
            decoded = audio.get_all_samples()
        except Exception:
            return None
        data = decoded.data
        if data.ndim > 1:
            data = data.mean(dim=0)
        arr = data.cpu().numpy()
        sr_int = int(decoded.sample_rate)
        if sr_int <= 0 or len(arr) == 0:
            return None
        return {
            "audio_array": arr,
            "sample_rate": sr_int,
            "duration": float(len(arr) / float(sr_int)),
            "path": getattr(audio, "path", None),
        }

    return None


def _extract_segment_id(row: Dict, audio_path: Optional[str], default_id: str) -> str:
    for key in ("__key__", "segment_id", "id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if audio_path:
        # Handle fsspec chained archive paths such as:
        # "tar://audio/Y0000000000_3141592.wav::https://huggingface.co/.../0.tar.gz"
        inner_path = str(audio_path).split("::", 1)[0]
        stem = os.path.splitext(os.path.basename(inner_path))[0]
        if stem:
            return stem
    return default_id


def _cast_hf_audio_column(ds, decode: bool = True, sampling_rate: int = 16000):
    from datasets import Audio

    col_names = getattr(ds, "column_names", None)
    audio_feat = Audio(sampling_rate=sampling_rate, decode=decode) if decode else Audio(decode=False)
    if isinstance(col_names, (list, tuple)):
        for col in ("audio", "wav"):
            if col in col_names:
                return ds.cast_column(col, audio_feat)
        return ds
    for col in ("audio", "wav"):
        try:
            return ds.cast_column(col, audio_feat)
        except (KeyError, ValueError):
            continue
    return ds


def _iter_hf_gigaspeech2_texts(split: str = "train", max_samples: Optional[int] = None) -> Iterator[str]:
    """Stream transcripts for tokenizer training without downloading/decoding audio when TSV is available."""
    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    if tsv_filename is not None:
        try:
            from huggingface_hub import hf_hub_download

            local_path = hf_hub_download(
                repo_id="speechcolab/gigaspeech2",
                filename=tsv_filename,
                repo_type="dataset",
            )
            yielded = 0
            with open(local_path, "r", encoding="utf-8") as f:
                for line in f:
                    if max_samples is not None and yielded >= max_samples:
                        break
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t", 1)
                    if len(parts) < 2:
                        continue
                    yield parts[1].strip()
                    yielded += 1
            return
        except Exception as exc:
            print(f"[Gate 1] Warning: could not read HF TSV `{tsv_filename}` ({exc}); falling back to dataset stream.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    ds = _cast_hf_audio_column(ds, decode=False)
    for i, row in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break
        yield str(row.get("text") or row.get("sentence") or "")


def _iter_hf_gigaspeech2_id(split: str = "train", max_samples: Optional[int] = None) -> Iterator[Dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required for --source hf. Install with `pip install datasets`."
        ) from exc

    hf_split, tsv_filename = _resolve_hf_split_and_tsv(split)
    ds = load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True)
    # Keep encoded bytes lazy so dropped/unrefined rows skip audio decoding & resampling entirely.
    ds = _cast_hf_audio_column(ds, decode=False)

    tsv_map: Optional[Dict[str, str]] = None
    tsv_load_failed = False
    yielded = 0
    skipped_audio = 0
    matched_tsv = 0
    warned_no_tsv_match = False

    print(f"[Gate 1] Opening HuggingFace stream `speechcolab/gigaspeech2` (id/{hf_split})...", flush=True)
    for i, row in enumerate(ds):
        if max_samples is not None and yielded >= max_samples:
            break
        extracted = _extract_hf_audio(row)
        if extracted is None:
            skipped_audio += 1
            continue
        audio_path = extracted.get("path")
        dur = float(extracted["duration"])
        seg_id = _extract_segment_id(row, audio_path, f"{split}_{i:08d}")

        text = row.get("text") or row.get("sentence") or ""
        if not text and tsv_filename is not None and not tsv_load_failed:
            if tsv_map is None:
                try:
                    print(f"[Gate 1] Loading HF transcript table `{tsv_filename}`...", flush=True)
                    tsv_map = _load_hf_tsv_map(tsv_filename)
                    print(f"[Gate 1] Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.", flush=True)
                except Exception as exc:
                    tsv_load_failed = True
                    tsv_map = {}
                    print(f"[Gate 1] Warning: failed to load `{tsv_filename}` from HuggingFace Hub ({exc}).", flush=True)
            text = tsv_map.get(seg_id, "")
            if not text and audio_path:
                inner_path = str(audio_path).split("::", 1)[0]
                text = tsv_map.get(os.path.splitext(inner_path)[0], "")
            if text:
                matched_tsv += 1
            elif not warned_no_tsv_match and yielded >= 200 and matched_tsv == 0 and tsv_map:
                sample_keys = list(tsv_map.keys())[:3]
                print(
                    f"[Gate 1] Warning: 0/{yielded} rows matched `{tsv_filename}` "
                    f"(last seg_id={seg_id!r}, audio_path={audio_path!r}, sample_tsv_keys={sample_keys!r}).",
                    flush=True,
                )
                warned_no_tsv_match = True

        sample: Dict = {
            "id": seg_id.replace("/", "_"),
            "sample_rate": extracted["sample_rate"],
            "duration": dur,
            "text": text,
            "dataset": f"gigaspeech2_id_{split}",
        }
        if "audio_array" in extracted:
            sample["audio_array"] = extracted["audio_array"]
        else:
            sample["audio_bytes"] = extracted["audio_bytes"]
            sample["audio_ext"] = extracted["audio_ext"]
            sample["channels"] = extracted.get("channels", 1)

        yield sample
        yielded += 1

    if skipped_audio > 0:
        print(f"[Gate 1] Skipped {skipped_audio} HuggingFace rows with missing/corrupt audio.", flush=True)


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


def _encode_audio_bytes_to_16k_flac(raw_bytes: bytes, target_sr: int = 16000) -> bytes:
    """Decode raw audio bytes, normalize to mono `target_sr`, and encode as FLAC."""
    import numpy as np
    import soundfile as sf

    arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(sr) != target_sr and len(arr) > 0:
        new_len = max(1, int(round(len(arr) * float(target_sr) / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    audio_buf = io.BytesIO()
    sf.write(audio_buf, arr, target_sr, format="FLAC")
    return audio_buf.getvalue()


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
    log_every: int = 1000,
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

    print(
        f"[Gate 1] Filtering & preparing `{split_name}` "
        f"(write_tar_shards={write_tar_shards}, max_hours={max_hours})...",
        flush=True,
    )

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for sample in samples:
            stats["total_seen"] += 1
            if log_every > 0 and stats["total_seen"] % log_every == 0:
                print(
                    f"[Gate 1] `{split_name}` progress: seen={stats['total_seen']:,} | "
                    f"kept={stats['kept']:,} ({kept_sec / 3600.0:.2f}h) | "
                    f"dropped(dur={stats['dropped_duration']:,}, "
                    f"text={stats['dropped_empty_text']:,}, "
                    f"ctc={stats['dropped_ctc_length']:,}) | "
                    f"shards={shard_idx + 1}",
                    flush=True,
                )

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

            if tar_fh is not None:
                if "audio_array" in sample:
                    import soundfile as sf

                    audio_buf = io.BytesIO()
                    sf.write(audio_buf, sample["audio_array"], int(sample["sample_rate"]), format="FLAC")
                    audio_bytes = audio_buf.getvalue()
                    audio_ext = "flac"
                elif "audio_bytes" in sample:
                    if (
                        sample.get("audio_ext") == "flac"
                        and int(sample.get("sample_rate", 0)) == 16000
                        and int(sample.get("channels", 1)) == 1
                    ):
                        audio_bytes = sample["audio_bytes"]
                    else:
                        audio_bytes = _encode_audio_bytes_to_16k_flac(sample["audio_bytes"], target_sr=16000)
                    audio_ext = "flac"
                elif sample.get("audio_path"):
                    with open(sample["audio_path"], "rb") as af:
                        audio_bytes = af.read()
                    audio_ext = os.path.splitext(sample["audio_path"])[1].lstrip(".") or "wav"
                else:
                    raise ValueError("Tar shard export requires `audio_array`, `audio_bytes`, or `audio_path`")

                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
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
            else:
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")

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
    if count == 0:
        raise ValueError("No non-empty normalized transcripts were found to train the tokenizer.")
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
        text_iter = (
            _iter_hf_gigaspeech2_texts(split=args.split, max_samples=args.max_samples)
            if args.source == "hf"
            else (row["text"] for row in _get_iter())
        )
        tok_path = train_tokenizer_from_texts(
            text_iter,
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
