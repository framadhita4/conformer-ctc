"""GigaSpeech 2 Hugging Face and local TSV streaming iterators."""

from typing import Dict, Iterator, Optional, Tuple

from turboctc.prepare.hf_gs2 import (
    build_sample_from_extracted_audio,
    resolve_gs2_hf_split_and_tsv,
    slice_hf_dataset,
)
from turboctc.prepare.io import (
    TsvLookup,
    cast_hf_audio_column,
    extract_hf_audio,
    extract_segment_id,
    parse_tsv_map_file,
    peek_hf_audio_path,
)


def _load_hf_tsv_map(tsv_filename: str) -> Dict[str, str]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id="speechcolab/gigaspeech2", filename=tsv_filename, repo_type="dataset"
    )
    return parse_tsv_map_file(local_path)


def _iter_hf_gigaspeech2_texts(split: str = "train", max_samples: Optional[int] = None) -> Iterator[str]:
    """Stream transcripts for tokenizer training without downloading/decoding audio when TSV is available."""
    hf_split, tsv_filename = resolve_gs2_hf_split_and_tsv(split)
    if tsv_filename is not None:
        try:
            from huggingface_hub import hf_hub_download

            local_path = hf_hub_download(
                repo_id="speechcolab/gigaspeech2", filename=tsv_filename, repo_type="dataset"
            )
            yielded = 0
            with open(local_path, "r", encoding="utf-8") as f:
                for line in f:
                    if max_samples is not None and yielded >= max_samples:
                        break
                    parts = line.rstrip("\r\n").split("\t", 1)
                    if len(parts) >= 2:
                        yield parts[1].strip()
                        yielded += 1
            return
        except Exception as exc:
            print(f"[Gate 1] Warning: could not read HF TSV `{tsv_filename}` ({exc}); falling back to dataset stream.")

    from datasets import load_dataset

    ds = cast_hf_audio_column(
        load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True), decode=False
    )
    for i, row in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break
        yield str(row.get("text") or row.get("sentence") or "")


def _iter_hf_gigaspeech2_id(
    split: str = "train",
    max_samples: Optional[int] = None,
    hf_slice: Optional[Tuple[int, int]] = None,
    tsv_lookup: Optional[TsvLookup] = None,
) -> Iterator[Dict]:
    from datasets import load_dataset

    hf_split, tsv_filename = resolve_gs2_hf_split_and_tsv(split)
    ds = cast_hf_audio_column(
        load_dataset("speechcolab/gigaspeech2", "id", split=hf_split, streaming=True), decode=False
    )
    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    ds, row_mod, row_rem = slice_hf_dataset(ds, hf_slice)

    tsv_load_failed = False
    if tsv_lookup is None and tsv_filename is not None:
        try:
            print(f"[Gate 1] Loading HF transcript table `{tsv_filename}`...", flush=True)
            tsv_map = _load_hf_tsv_map(tsv_filename)
            tsv_lookup = TsvLookup(tsv_map=tsv_map)
            print(f"[Gate 1] Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.", flush=True)
        except Exception as exc:
            tsv_load_failed = True
            print(f"[Gate 1] Warning: failed to load `{tsv_filename}` from HuggingFace Hub ({exc}).", flush=True)

    slice_info = (
        f" slice={hf_slice[0]}/{hf_slice[1]} (n_shards={n_shards}, mode={'ds.shard' if row_mod == 1 else f'row%{row_mod}=={row_rem}'})"
        if hf_slice is not None
        else ""
    )
    print(f"[Gate 1] Opening HuggingFace stream `speechcolab/gigaspeech2` (id/{hf_split}){slice_info}...", flush=True)

    yielded = skipped_audio = matched_tsv = unmatched_tsv = 0
    warned_no_tsv_match = False
    for i, row in enumerate(ds):
        if row_mod > 1 and (i % row_mod) != row_rem:
            continue
        if max_samples is not None and yielded >= max_samples:
            break

        has_audio, raw_path = peek_hf_audio_path(row)
        if not has_audio:
            skipped_audio += 1
            continue

        seg_id = extract_segment_id(row, raw_path, f"{split}_{i:08d}")
        text = row.get("text") or row.get("sentence") or ""
        if not text and tsv_lookup is not None and not tsv_load_failed:
            text = tsv_lookup.lookup(seg_id, raw_path)
            if text:
                matched_tsv += 1
            else:
                unmatched_tsv += 1
                if (
                    not warned_no_tsv_match
                    and (matched_tsv + unmatched_tsv) >= 200
                    and matched_tsv == 0
                    and tsv_lookup.is_available
                ):
                    print(
                        f"[Gate 1] Warning: 0/{unmatched_tsv} rows matched `{tsv_filename}` "
                        f"(last seg_id={seg_id!r}, audio_path={raw_path!r}, sample_tsv_keys={tsv_lookup.sample_keys(3)!r}).",
                        flush=True,
                    )
                    warned_no_tsv_match = True
                continue

        extracted = extract_hf_audio(row)
        if extracted is None:
            skipped_audio += 1
            continue

        seg_id = extract_segment_id(row, extracted.get("path"), seg_id)
        yield build_sample_from_extracted_audio(
            seg_id.replace("/", "_"), f"gigaspeech2_id_{split}", text, extracted
        )
        yielded += 1

    if skipped_audio > 0:
        print(f"[Gate 1] Skipped {skipped_audio} HuggingFace rows with missing/corrupt audio.", flush=True)


def _iter_tsv_samples(
    tsv_path: str, dataset_name: str = "gigaspeech2_id", defer_audio_info: bool = False
) -> Iterator[Dict]:
    """Read tab-separated manifest: `audio_path<TAB>text[<TAB>duration_sec]`."""
    with open(tsv_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            audio_path, text = parts[0].strip(), parts[1].strip()
            if len(parts) >= 3:
                dur: Optional[float] = float(parts[2])
            elif defer_audio_info:
                dur = None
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
