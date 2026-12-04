"""Lhotse data preparation: GigaSpeech 2 recipe, proxy subsets, Lhotse Shar, and BPE tokenizer training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from turboctc.data.lhotse import (
    _HF_SHAR_INDEX_FILENAME,
    _extract_cut_text,
    _extract_cut_utt_id,
    _extract_shar_shard_key,
    _require_lhotse,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    filter_cuts_for_ctc,
    is_hf_shar_uri,
    load_lhotse_cuts,
    resolve_hf_shar_fields,
)
from turboctc.data.streaming import open_tar_stream, resolve_shard_urls
from turboctc.hydra_config import (
    DEFAULT_CONFIG_DIR,
    LhotsePrepConfig,
    is_hydra_argv,
    register_hydra_configs,
    to_dataclass,
)
from turboctc.prepare.io import HFShardUploader, encode_sample_audio_to_bytes
from turboctc.prepare.pnc import (
    DEFAULT_PNC_MODEL,
    BatchedPunctuationTruecaser,
    PncCacheStore,
    has_pnc_formatting,
)
from turboctc.preprocessing.audio import AUDIO_EXT_SET, decode_audio_to_float32_mono
from turboctc.preprocessing.text import (
    IndonesianBPETokenizer,
    is_ctc_length_valid,
    normalize_text_for_mode,
)


def prepare_gigaspeech2_lhotse(
    corpus_dir: str,
    output_dir: str,
    languages: Sequence[str] = ("id",),
    num_jobs: int = 1,
    write_cuts: bool = True,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Run Lhotse's built-in GigaSpeech 2 recipe (`lhotse prepare gigaspeech2`) and build lazy CutSets."""
    lhotse, _ = _require_lhotse()
    from lhotse.recipes import prepare_gigaspeech2

    os.makedirs(output_dir, exist_ok=True)
    manifests = prepare_gigaspeech2(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        languages=list(languages),
        num_jobs=max(1, int(num_jobs)),
    )

    result: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for lang, parts in manifests.items():
        result[lang] = {}
        for part, part_manifests in parts.items():
            recs = part_manifests.get("recordings")
            sups = part_manifests.get("supervisions")
            entry: Dict[str, Any] = {
                "recordings": recs,
                "supervisions": sups,
            }
            if write_cuts and recs is not None and sups is not None:
                raw_cuts_path = os.path.join(output_dir, f".raw_gigaspeech2-{lang}_cuts_{part}.jsonl.gz")
                cuts_path = os.path.join(output_dir, f"gigaspeech2-{lang}_cuts_{part}.jsonl.gz")
                try:
                    raw_cuts = lhotse.CutSet.from_manifests(
                        recordings=recs,
                        supervisions=sups,
                        output_path=raw_cuts_path,
                        lazy=True,
                    )
                    trimmed = raw_cuts.trim_to_supervisions(keep_overlapping=False)
                    trimmed.to_file(cuts_path)
                finally:
                    if os.path.exists(raw_cuts_path):
                        os.remove(raw_cuts_path)
                entry["cuts_path"] = cuts_path
            result[lang][part] = entry
    return result


def create_lhotse_proxy_subset(
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    output_manifest: str = "proxy_cuts.jsonl.gz",
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 15.0,
    max_hours: Optional[float] = 150.0,
    max_cuts: Optional[int] = None,
    shuffle: bool = True,
    shuffle_buffer_size: int = 10000,
    seed: int = 42,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> Dict[str, Any]:
    """Filter and sample a proxy subset manifest without duplicating audio files on disk."""
    lhotse, _ = _require_lhotse()
    if cuts is None:
        cuts = load_lhotse_cuts(
            cuts_path=cuts_path,
            recordings_path=recordings_path,
            supervisions_path=supervisions_path,
            shar_dir=shar_dir,
        )

    filtered = filter_cuts_for_ctc(
        cuts,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        tokenizer=tokenizer,
        filter_ctc_invalid=filter_ctc_invalid,
        frame_rate_hz=frame_rate_hz,
        max_ctc_length_ratio=max_ctc_length_ratio,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
    )
    if shuffle:
        filtered = filtered.shuffle(rng=random.Random(seed), buffer_size=shuffle_buffer_size)

    out_dir = os.path.dirname(os.path.abspath(output_manifest))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    kept = 0
    kept_sec = 0.0
    with lhotse.CutSet.open_writer(output_manifest) as writer:
        for cut in filtered:
            if max_cuts is not None and kept >= max_cuts:
                break
            dur = float(cut.duration)
            if kept > 0 and kept_sec + dur > max_sec:
                break
            if kept == 0 and dur > max_sec:
                continue
            writer.write(cut)
            kept += 1
            kept_sec += dur

    return {
        "output_manifest": output_manifest,
        "kept_cuts": kept,
        "kept_hours": round(kept_sec / 3600.0, 4),
    }


def export_lhotse_shar(
    cuts: Any,
    output_dir: str,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    num_jobs: int = 1,
    include_cuts: bool = True,
    fault_tolerant: bool = True,
) -> Dict[str, List[str]]:
    """Export a Lhotse `CutSet` to Lhotse Shar format (`cuts.*.jsonl.gz` + `recording.*.tar`)."""
    os.makedirs(output_dir, exist_ok=True)
    return cuts.to_shar(
        output_dir=output_dir,
        fields={"recording": audio_format},
        shard_size=shard_size,
        include_cuts=include_cuts,
        num_jobs=max(1, int(num_jobs)),
        fault_tolerant=fault_tolerant,
    )


def convert_manifest_to_lhotse_cuts(
    manifest_path: str,
    output_cuts_path: str,
    default_dataset: str = "gigaspeech2_id",
) -> Dict[str, Any]:
    """Convert a `turboctc` JSONL manifest (with local `audio_path`) into a Lhotse CutSet manifest."""
    lhotse, _ = _require_lhotse()
    out_dir = os.path.dirname(os.path.abspath(output_cuts_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    kept = 0
    kept_sec = 0.0
    skipped = 0
    with open(manifest_path, "r", encoding="utf-8") as mf, lhotse.CutSet.open_writer(output_cuts_path) as writer:
        for idx, line in enumerate(mf):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            audio_path = str(obj.get("audio_path") or "").strip()
            if not audio_path or not os.path.exists(audio_path):
                skipped += 1
                continue
            utt_id = str(
                obj.get("id")
                or os.path.splitext(os.path.basename(audio_path))[0]
                or f"utt_{idx:08d}"
            )
            rec = lhotse.Recording.from_file(audio_path, recording_id=utt_id)
            dur = float(obj.get("duration") or rec.duration)
            sup = lhotse.SupervisionSegment(
                id=utt_id,
                recording_id=utt_id,
                start=0.0,
                duration=dur,
                channel=0,
                language="id",
                text=str(obj.get("text") or "").strip(),
            )
            custom: Dict[str, Any] = {"dataset": str(obj.get("dataset") or default_dataset)}
            if obj.get("token_ids") is not None:
                custom["token_ids"] = [int(t) for t in obj["token_ids"]]
            cut = lhotse.MonoCut(
                id=utt_id,
                start=0.0,
                duration=dur,
                channel=0,
                recording=rec,
                supervisions=[sup],
                custom=custom,
            )
            writer.write(cut)
            kept += 1
            kept_sec += dur

    return {
        "output_cuts_path": output_cuts_path,
        "kept_cuts": kept,
        "skipped": skipped,
        "kept_hours": round(kept_sec / 3600.0, 4),
    }


def _write_shar_index_file(
    output_dir: str,
    audio_format: str,
    kept_cuts: int,
    kept_sec: float,
    cut_names: Sequence[str],
    rec_names: Sequence[str],
    shard_offset: int = 0,
) -> str:
    """Write `shar_index.json` (or `shar_index.<offset>.json` when `shard_offset > 0`)."""
    os.makedirs(output_dir, exist_ok=True)
    fname = (
        _HF_SHAR_INDEX_FILENAME
        if shard_offset <= 0
        else f"shar_index.{int(shard_offset):06d}.json"
    )
    index_path = os.path.join(output_dir, fname)
    payload = {
        "format": "lhotse_shar_v1",
        "audio_format": audio_format,
        "kept_cuts": int(kept_cuts),
        "kept_sec": round(float(kept_sec), 4),
        "kept_hours": round(float(kept_sec) / 3600.0, 4),
        "cuts": list(cut_names),
        "recording": list(rec_names),
    }
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return index_path


class _SharUploadTracker:
    """Track rotating Lhotse Shar shard pairs, enqueue closed shards for upload, and emit `shar_index.json`."""

    def __init__(
        self,
        writer: Any,
        output_dir: str,
        audio_format: str,
        uploader: Optional[HFShardUploader] = None,
        keep_cuts_local: bool = False,
        shard_offset: int = 0,
    ) -> None:
        self.writer = writer
        self.output_dir = output_dir
        self.audio_format = audio_format
        self.uploader = uploader
        self.keep_cuts_local = keep_cuts_local
        self.shard_offset = int(shard_offset)
        self.cut_names: List[str] = []
        self.rec_names: List[str] = []
        self._enqueued = 0

    def _enqueue_pair(self, cut_path: str, rec_path: str) -> None:
        self.cut_names.append(os.path.basename(cut_path))
        self.rec_names.append(os.path.basename(rec_path))
        if self.uploader is not None:
            self.uploader.enqueue(rec_path, allow_delete=True)
            self.uploader.enqueue(cut_path, allow_delete=(not self.keep_cuts_local))

    def enqueue_closed(self) -> None:
        cuts_writer = self.writer.writers.get("cuts")
        rec_writer = self.writer.writers.get("recording")
        if cuts_writer is None or rec_writer is None:
            return
        cuts_paths = cuts_writer.output_paths
        rec_paths = rec_writer.output_paths
        closed_limit = min(len(cuts_paths), len(rec_paths)) - 1
        while self._enqueued < closed_limit:
            self._enqueue_pair(cuts_paths[self._enqueued], rec_paths[self._enqueued])
            self._enqueued += 1

    def finalize(self, kept_cuts: int, kept_sec: float) -> Dict[str, Any]:
        cuts_writer = self.writer.writers.get("cuts")
        rec_writer = self.writer.writers.get("recording")
        if cuts_writer is not None and rec_writer is not None:
            cuts_paths = cuts_writer.output_paths
            rec_paths = rec_writer.output_paths
            pair_limit = min(len(cuts_paths), len(rec_paths))
            while self._enqueued < pair_limit:
                cut_p = cuts_paths[self._enqueued]
                rec_p = rec_paths[self._enqueued]
                if os.path.exists(cut_p) and os.path.exists(rec_p):
                    self._enqueue_pair(cut_p, rec_p)
                self._enqueued += 1

        uploaded_count = 0
        if self.uploader is not None:
            # Stage `shar_index.json` in an external temp dir so local `output_dir` contains only pure Lhotse Shar files.
            with tempfile.TemporaryDirectory() as meta_tmp:
                index_path = _write_shar_index_file(
                    output_dir=meta_tmp,
                    audio_format=self.audio_format,
                    kept_cuts=kept_cuts,
                    kept_sec=kept_sec,
                    cut_names=self.cut_names,
                    rec_names=self.rec_names,
                    shard_offset=self.shard_offset,
                )
                self.uploader.close(extra_files=[index_path])
            uploaded_count = len(self.uploader.uploaded_files)
        return {
            "num_shards": len(self.cut_names),
            "uploaded_files": uploaded_count,
        }


def _maybe_create_uploader(
    hf_repo: Optional[str],
    output_dir: str,
    hf_path_prefix: Optional[str] = None,
    delete_after_upload: bool = True,
    max_pending_uploads: int = 2,
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    return HFShardUploader(
        repo_id=hf_repo,
        base_dir=output_dir,
        delete_after_upload=delete_after_upload,
        max_pending=max_pending_uploads,
        path_prefix=hf_path_prefix,
    )


def convert_tar_shards_to_lhotse_shar(
    shard_urls: str,
    output_dir: str,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
) -> Dict[str, Any]:
    """Stream existing WebDataset `.tar` shards directly into Lhotse Shar without intermediate disk audio."""
    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    shards = resolve_shard_urls(shard_urls)
    if not shards:
        raise FileNotFoundError(f"No tar shards matched: {shard_urls}")

    os.makedirs(output_dir, exist_ok=True)
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    kept = 0
    kept_sec = 0.0
    stop_requested = False

    with SharWriter(
        output_dir=output_dir,
        fields={"recording": audio_format},
        shard_size=shard_size,
        shard_offset=shard_offset,
    ) as writer:
        tracker = _SharUploadTracker(
            writer=writer,
            output_dir=output_dir,
            audio_format=audio_format,
            uploader=uploader,
            keep_cuts_local=keep_cuts_local,
            shard_offset=shard_offset,
        )
        for shard_uri in shards:
            if stop_requested:
                break
            grouped: Dict[str, Dict[str, bytes]] = {}
            with open_tar_stream(shard_uri) as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    stem, ext = os.path.splitext(member.name)
                    ext = ext.lower()
                    bucket = grouped.setdefault(stem, {})
                    bucket[ext] = data

                    audio_ext = next((e for e in AUDIO_EXT_SET if e in bucket), None)
                    meta_ext = ".json" if ".json" in bucket else (".txt" if ".txt" in bucket else None)
                    if audio_ext is None or meta_ext is None:
                        continue

                    sample_files = grouped.pop(stem)
                    meta = (
                        json.loads(sample_files[".json"].decode("utf-8"))
                        if meta_ext == ".json"
                        else {"text": sample_files[".txt"].decode("utf-8")}
                    )
                    utt_id = str(meta.get("id") or os.path.basename(stem))
                    raw_audio = sample_files[audio_ext]
                    try:
                        rec = lhotse.Recording.from_bytes(raw_audio, recording_id=utt_id)
                    except Exception:
                        arr, sr, dur_dec = decode_audio_to_float32_mono(raw_audio)
                        rec = lhotse.Recording.from_bytes(raw_audio, recording_id=utt_id) if dur_dec > 0 else None
                        if rec is None:
                            continue

                    dur = float(meta.get("duration") or rec.duration)
                    if kept > 0 and kept_sec + dur > max_sec:
                        stop_requested = True
                        break

                    sup = lhotse.SupervisionSegment(
                        id=utt_id,
                        recording_id=utt_id,
                        start=0.0,
                        duration=dur,
                        channel=0,
                        language="id",
                        text=str(meta.get("text") or "").strip(),
                    )
                    custom: Dict[str, Any] = {"dataset": str(meta.get("dataset") or "gigaspeech2_id")}
                    if meta.get("token_ids") is not None:
                        custom["token_ids"] = [int(t) for t in meta["token_ids"]]

                    cut = lhotse.MonoCut(
                        id=utt_id,
                        start=0.0,
                        duration=dur,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                        custom=custom,
                    )
                    writer.write(cut)
                    kept += 1
                    kept_sec += dur
                    tracker.enqueue_closed()
                    if max_samples is not None and kept >= max_samples:
                        stop_requested = True
                        break

    final_info = tracker.finalize(kept_cuts=kept, kept_sec=kept_sec)
    return {
        "output_dir": output_dir,
        "kept_cuts": kept,
        "kept_hours": round(kept_sec / 3600.0, 4),
        **final_info,
    }


def _iter_shar_cut_entries(shar_dir: str) -> Iterator[Any]:
    lhotse, _ = _require_lhotse()
    if is_hf_shar_uri(shar_dir):
        fields, _ = resolve_hf_shar_fields(shar_dir)
        shar_cuts = fields["cuts"]
    else:
        shar_cuts = sorted(glob.glob(os.path.join(shar_dir, "cuts*.jsonl*")))
        if not shar_cuts:
            raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {shar_dir}")
    for manifest_file in shar_cuts:
        yield from lhotse.CutSet.from_jsonl_lazy(manifest_file)


def _round_robin_iters(iterables: Sequence[Iterable[Any]]) -> Iterator[Any]:
    active = [iter(it) for it in iterables]
    while active:
        next_active = []
        for it in active:
            try:
                yield next(it)
                next_active.append(it)
            except StopIteration:
                continue
        active = next_active


def iter_lhotse_texts(
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    normalize: bool = True,
    max_samples: Optional[int] = None,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> Iterator[Tuple[str, str]]:
    """Yield `(utt_id, text)` lazily from Lhotse manifests or Shar metadata (comma-list aware) without decoding audio."""
    lhotse, _ = _require_lhotse()
    yielded = 0

    def _clean(raw: str) -> str:
        if normalize:
            return normalize_text_for_mode(raw, text_mode=text_mode, numbers_to_words=numbers_to_words)
        return raw.strip()

    if supervisions_path is not None:
        sups = lhotse.SupervisionSet.from_jsonl_lazy(supervisions_path)
        for sup in sups:
            if max_samples is not None and yielded >= max_samples:
                return
            text = _clean(str(getattr(sup, "text", "") or ""))
            if not text:
                continue
            yield str(sup.id), text
            yielded += 1
        return

    if shar_dir is not None and cuts is None:
        # Read only `cuts.*.jsonl.gz` in Shar dir(s) so audio `.tar` archives are never opened.
        shar_dirs = _resolve_shar_dirs(shar_dir)
        if not shar_dirs:
            raise FileNotFoundError(f"No Lhotse Shar directory found: {shar_dir}")
        cut_stream = (
            _iter_shar_cut_entries(shar_dirs[0])
            if len(shar_dirs) == 1
            else _round_robin_iters([_iter_shar_cut_entries(d) for d in shar_dirs])
        )
        for cut in cut_stream:
            if max_samples is not None and yielded >= max_samples:
                return
            text = _clean(_extract_cut_text(cut))
            if not text:
                continue
            yield str(cut.id), text
            yielded += 1
        return

    if cuts is None and cuts_path is not None:
        resolved = _resolve_manifest_paths(cuts_path)
        if not resolved:
            raise FileNotFoundError(f"No Lhotse CutSet manifest matched: {cuts_path}")
        if len(resolved) > 1:
            cut_stream = _round_robin_iters([lhotse.CutSet.from_jsonl_lazy(p) for p in resolved])
            for cut in cut_stream:
                if max_samples is not None and yielded >= max_samples:
                    return
                text = _clean(_extract_cut_text(cut))
                if not text:
                    continue
                yield str(cut.id), text
                yielded += 1
            return

    if cuts is None:
        cuts = load_lhotse_cuts(cuts_path=cuts_path)

    for cut in cuts:
        if max_samples is not None and yielded >= max_samples:
            return
        text = _clean(_extract_cut_text(cut))
        if not text:
            continue
        yield str(cut.id), text
        yielded += 1


def export_lhotse_text_corpus(
    corpus_path: str,
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    max_lines: int = 2_000_000,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> int:
    """Write normalized Lhotse transcripts to a plain-text corpus file for SentencePiece training."""
    out_dir = os.path.dirname(os.path.abspath(corpus_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    count = 0
    with open(corpus_path, "w", encoding="utf-8") as f:
        for _, text in iter_lhotse_texts(
            cuts=cuts,
            cuts_path=cuts_path,
            supervisions_path=supervisions_path,
            shar_dir=shar_dir,
            normalize=True,
            max_samples=max_lines,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        ):
            f.write(text + "\n")
            count += 1
            if count >= max_lines:
                break

    if count == 0:
        raise ValueError("No non-empty normalized transcripts found in Lhotse manifest.")
    return count


def train_tokenizer_from_lhotse(
    output_prefix: str,
    vocab_size: int = 2048,
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    max_lines: int = 2_000_000,
    num_threads: Optional[int] = None,
    corpus_txt_path: Optional[str] = None,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> str:
    """Train a SentencePiece BPE tokenizer (e.g. 512 / 1024 / 2048 / 4096) directly from Lhotse manifests."""
    corpus_path = corpus_txt_path or f"{output_prefix}.corpus.txt"
    if corpus_txt_path is None or not os.path.exists(corpus_path):
        count = export_lhotse_text_corpus(
            corpus_path=corpus_path,
            cuts=cuts,
            cuts_path=cuts_path,
            supervisions_path=supervisions_path,
            shar_dir=shar_dir,
            max_lines=max_lines,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
    else:
        with open(corpus_path, "r", encoding="utf-8") as f:
            count = sum(1 for _ in f)

    return IndonesianBPETokenizer.train(
        input_txt_path=corpus_path,
        model_prefix=output_prefix,
        vocab_size=vocab_size,
        input_sentence_size=(0 if count <= 100 else min(count, max_lines)),
        num_threads=num_threads,
    )


def _apply_pnc_to_texts(
    items: Sequence[Tuple[str, str]],
    restorer: Optional[BatchedPunctuationTruecaser],
    pnc_mode: str,
    text_mode: str,
    numbers_to_words: Optional[bool],
    cache_store: Optional[PncCacheStore],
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
                sub_items = [items[i] for i in to_restore_idx]
                sub_out = restorer.restore_with_cache(sub_items, cache_store=cache_store)
                for idx, val in zip(to_restore_idx, sub_out):
                    restored[idx] = val
    else:
        restored = raw_texts

    return [
        normalize_text_for_mode(txt, text_mode=text_mode, numbers_to_words=numbers_to_words)
        for txt in restored
    ]


def export_samples_to_lhotse_shar(
    samples: Iterable[Dict[str, Any]],
    output_dir: str,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    pnc_restorer: Optional[BatchedPunctuationTruecaser] = None,
    pnc_mode: str = "none",
    pnc_cache: Optional[PncCacheStore] = None,
    pnc_batch_size: int = 128,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    default_dataset: str = "custom",
    log_every: int = 500,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    num_workers: int = 1,
    resume: bool = False,
) -> Dict[str, Any]:
    """Stream speech samples, optionally restore P&C & expand numbers, and write Lhotse Shar shards."""
    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    os.makedirs(output_dir, exist_ok=True)
    state_path = os.path.join(output_dir, "export_state.json")
    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    stats: Dict[str, Any] = {
        "output_dir": output_dir,
        "seen": 0,
        "kept_cuts": 0,
        "kept_hours": 0.0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
    }
    kept_sec = 0.0
    resume_seen = 0
    effective_shard_offset = int(shard_offset)

    if resume and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                saved = json.load(sf)
            resume_seen = int(saved.get("seen", 0))
            stats["seen"] = resume_seen
            stats["kept_cuts"] = int(saved.get("kept_cuts", 0))
            kept_sec = float(saved.get("kept_sec", 0.0))
            stats["dropped_duration"] = int(saved.get("dropped_duration", 0))
            stats["dropped_empty_text"] = int(saved.get("dropped_empty_text", 0))
            stats["dropped_ctc_length"] = int(saved.get("dropped_ctc_length", 0))
            stats["dropped_audio"] = int(saved.get("dropped_audio", 0))
            effective_shard_offset = max(effective_shard_offset, int(saved.get("next_shard_offset", 0)))
            print(
                f"[Lhotse Shar Export] Resuming from seen={resume_seen:,}, "
                f"kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h), "
                f"shard_offset={effective_shard_offset}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Lhotse Shar Export] Warning: failed to load {state_path}: {exc}", flush=True)

    def _save_state(next_offset: int) -> None:
        tmp_path = f"{state_path}.tmp"
        payload = {
            "seen": stats["seen"],
            "kept_cuts": stats["kept_cuts"],
            "kept_sec": kept_sec,
            "next_shard_offset": next_offset,
            "dropped_duration": stats["dropped_duration"],
            "dropped_empty_text": stats["dropped_empty_text"],
            "dropped_ctc_length": stats["dropped_ctc_length"],
            "dropped_audio": stats["dropped_audio"],
        }
        with open(tmp_path, "w", encoding="utf-8") as sf:
            json.dump(payload, sf)
        os.replace(tmp_path, state_path)

    batch_buf: List[Tuple[str, Dict[str, Any]]] = []
    stop_requested = False

    def _encode_one(item: Tuple[str, Dict[str, Any], str]) -> Tuple[str, Dict[str, Any], str, Optional[bytes]]:
        uid, smp, n_txt = item
        try:
            audio_bytes, _ = encode_sample_audio_to_bytes(smp, target_sr=16000)
            return uid, smp, n_txt, audio_bytes
        except Exception:
            return uid, smp, n_txt, None

    def _flush_buffer(
        writer: SharWriter,
        tracker: Optional[_SharUploadTracker] = None,
        pool: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        nonlocal kept_sec, stop_requested
        if not batch_buf:
            return
        text_items = [(uid, str(s.get("text") or "")) for uid, s in batch_buf]
        norm_texts = _apply_pnc_to_texts(
            items=text_items,
            restorer=pnc_restorer,
            pnc_mode=pnc_mode,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
            cache_store=pnc_cache,
        )
        valid_items: List[Tuple[str, Dict[str, Any], str]] = []
        for (utt_id, sample), norm_text in zip(batch_buf, norm_texts):
            if not norm_text:
                stats["dropped_empty_text"] += 1
                continue
            valid_items.append((utt_id, sample, norm_text))

        encoded_results = (
            list(pool.map(_encode_one, valid_items))
            if pool is not None and len(valid_items) > 1
            else [_encode_one(it) for it in valid_items]
        )

        for utt_id, sample, norm_text, audio_bytes in encoded_results:
            if stop_requested:
                break
            if audio_bytes is None:
                stats["dropped_audio"] += 1
                continue
            try:
                rec = lhotse.Recording.from_bytes(audio_bytes, recording_id=utt_id)
            except Exception:
                stats["dropped_audio"] += 1
                continue

            dur = float(sample.get("duration") or rec.duration)
            if dur < min_duration_sec or dur > max_duration_sec:
                stats["dropped_duration"] += 1
                continue

            if filter_ctc_invalid and tokenizer is not None:
                tok_ids = tokenizer.encode(norm_text)
                if not is_ctc_length_valid(
                    dur, tok_ids, frame_rate_hz=frame_rate_hz, max_length_ratio=max_ctc_length_ratio
                ):
                    stats["dropped_ctc_length"] += 1
                    continue

            if stats["kept_cuts"] > 0 and kept_sec + dur > max_sec:
                stop_requested = True
                break
            if stats["kept_cuts"] == 0 and dur > max_sec:
                stats["dropped_duration"] += 1
                continue

            sup = lhotse.SupervisionSegment(
                id=utt_id,
                recording_id=utt_id,
                start=0.0,
                duration=dur,
                channel=0,
                language="id",
                text=norm_text,
            )
            custom: Dict[str, Any] = {
                "dataset": str(sample.get("dataset") or default_dataset),
                "raw_text": str(sample.get("text") or ""),
                "has_pnc": (text_mode == "pnc"),
            }
            cut = lhotse.MonoCut(
                id=utt_id,
                start=0.0,
                duration=dur,
                channel=0,
                recording=rec,
                supervisions=[sup],
                custom=custom,
            )
            writer.write(cut)
            stats["kept_cuts"] += 1
            kept_sec += dur
            if tracker is not None:
                tracker.enqueue_closed()
            if log_every > 0 and stats["kept_cuts"] % log_every == 0:
                print(
                    f"[Lhotse Shar Export] kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h) "
                    f"seen={stats['seen']:,}",
                    flush=True,
                )
            if max_samples is not None and stats["kept_cuts"] >= max_samples:
                stop_requested = True
                break

        batch_buf.clear()

    eff_batch = max(4096, int(pnc_batch_size) * 8)
    eff_workers = max(1, int(num_workers))
    pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=eff_workers) if eff_workers > 1 else None
    try:
        with SharWriter(
            output_dir=output_dir,
            fields={"recording": audio_format},
            shard_size=shard_size,
            shard_offset=effective_shard_offset,
        ) as writer:
            tracker = _SharUploadTracker(
                writer=writer,
                output_dir=output_dir,
                audio_format=audio_format,
                uploader=uploader,
                keep_cuts_local=keep_cuts_local,
                shard_offset=effective_shard_offset,
            )
            for idx, sample in enumerate(samples):
                if idx < resume_seen:
                    continue
                if stop_requested:
                    break
                stats["seen"] += 1
                dur = sample.get("duration")
                if dur is not None and (float(dur) < min_duration_sec or float(dur) > max_duration_sec):
                    stats["dropped_duration"] += 1
                    continue
                raw_txt = str(sample.get("text") or "").strip()
                if not raw_txt:
                    stats["dropped_empty_text"] += 1
                    continue

                utt_id = str(sample.get("id") or f"{default_dataset}_{idx:08d}").replace("/", "_")
                batch_buf.append((utt_id, sample))
                if len(batch_buf) >= eff_batch:
                    _flush_buffer(writer, tracker, pool)
                    _save_state(effective_shard_offset + len(tracker.cut_names))

            if not stop_requested:
                _flush_buffer(writer, tracker, pool)
                _save_state(effective_shard_offset + len(tracker.cut_names))

        final_info = tracker.finalize(kept_cuts=stats["kept_cuts"], kept_sec=kept_sec)
        _save_state(effective_shard_offset + len(tracker.cut_names))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    stats["kept_hours"] = round(kept_sec / 3600.0, 4)
    stats.update(final_info)
    return stats


def _build_restore_uploader(
    hf_repo: Optional[str],
    hf_path_prefix: Optional[str],
    shar_dir: Optional[str],
    fallback_path: Optional[str],
    max_pending_uploads: int = 2,
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    resolved_sdirs = _resolve_shar_dirs(shar_dir) if shar_dir else []
    base_dir = (
        resolved_sdirs[0]
        if resolved_sdirs
        else os.path.dirname(os.path.abspath(fallback_path or "."))
    )
    return _maybe_create_uploader(
        hf_repo=hf_repo,
        output_dir=base_dir,
        hf_path_prefix=hf_path_prefix,
        delete_after_upload=False,
        max_pending_uploads=max_pending_uploads,
    )


def restore_pnc_for_lhotse_cuts(
    cuts_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    output_manifest: Optional[str] = None,
    restorer: Optional[BatchedPunctuationTruecaser] = None,
    pnc_model: str = DEFAULT_PNC_MODEL,
    pnc_mode: str = "always",
    pnc_cache_db: Optional[str] = None,
    pnc_batch_size: int = 128,
    numbers_to_words: bool = True,
    device: Optional[str] = None,
    dtype: str = "auto",
    uploader: Optional[HFShardUploader] = None,
) -> Dict[str, Any]:
    """Restore P&C + spoken numbers in Lhotse CutSet or Shar `cuts.*.jsonl*` without rewriting audio `.tar`s."""
    lhotse, _ = _require_lhotse()
    if not cuts_path and not shar_dir:
        raise ValueError("Provide either `cuts_path` or `shar_dir`.")

    active_restorer = restorer or BatchedPunctuationTruecaser(
        model_name=pnc_model,
        device=device,
        dtype=dtype,
        batch_size=pnc_batch_size,
        numbers_to_words=numbers_to_words,
    )
    cache_store = PncCacheStore(pnc_cache_db) if pnc_cache_db else None
    resolved_sdirs: List[str] = []

    if shar_dir is not None:
        manifest_pairs: List[Tuple[str, str]] = []
        resolved_sdirs = _resolve_shar_dirs(shar_dir)
        if uploader is not None and len(resolved_sdirs) > 1:
            raise ValueError(
                "Uploading restored manifests supports one `shar_dir` per run to keep HF path prefixes unambiguous."
            )
        for sdir in resolved_sdirs:
            found = sorted(glob.glob(os.path.join(sdir, "cuts*.jsonl*")))
            if not found:
                raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {sdir}")
            for p in found:
                manifest_pairs.append((p, p))
    else:
        assert cuts_path is not None
        resolved = _resolve_manifest_paths(cuts_path)
        if not resolved:
            raise FileNotFoundError(f"No Lhotse CutSet manifest matched: {cuts_path}")
        if output_manifest is not None:
            if len(resolved) > 1:
                raise ValueError("`output_manifest` is only supported when restoring a single `cuts_path` file.")
            manifest_pairs = [(resolved[0], output_manifest)]
        else:
            manifest_pairs = [(p, p) for p in resolved]

    total_cuts = 0
    updated_cuts = 0
    skipped_empty = 0
    kept_sec_updated = 0.0
    eff_batch = max(16384, int(pnc_batch_size) * 32)

    def _flush_cut_batch(buf: List[Any], writer) -> None:
        nonlocal updated_cuts, skipped_empty, kept_sec_updated
        if not buf:
            return
        items = [(_extract_cut_utt_id(c), _extract_cut_text(c)) for c in buf]
        out_texts = _apply_pnc_to_texts(
            items=items,
            restorer=active_restorer,
            pnc_mode=pnc_mode,
            text_mode="pnc",
            numbers_to_words=numbers_to_words,
            cache_store=cache_store,
        )
        for cut, (_, orig_txt), new_txt in zip(buf, items, out_texts):
            if not new_txt:
                skipped_empty += 1
                continue
            custom = dict(getattr(cut, "custom", None) or {})
            custom.setdefault("raw_text", orig_txt)
            custom["has_pnc"] = True
            custom.pop("token_ids", None)
            cut.custom = custom
            if getattr(cut, "supervisions", None):
                for s_idx, sup in enumerate(cut.supervisions):
                    sup.text = new_txt if s_idx == 0 else ""
            writer.write(cut)
            updated_cuts += 1
            kept_sec_updated += float(getattr(cut, "duration", 0.0) or 0.0)
        buf.clear()

    try:
        for in_path, out_path in manifest_pairs:
            out_dir = os.path.dirname(os.path.abspath(out_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            tmp_path = (
                f"{out_path[:-9]}.tmp.jsonl.gz"
                if out_path.endswith(".jsonl.gz")
                else f"{out_path}.tmp"
            )
            cut_buf: List[Any] = []
            with lhotse.CutSet.open_writer(tmp_path) as writer:
                for cut in lhotse.CutSet.from_jsonl_lazy(in_path):
                    total_cuts += 1
                    cut_buf.append(cut)
                    if len(cut_buf) >= eff_batch:
                        _flush_cut_batch(cut_buf, writer)
                _flush_cut_batch(cut_buf, writer)
            os.replace(tmp_path, out_path)
            if uploader is not None:
                uploader.enqueue(out_path, allow_delete=False)
    finally:
        if cache_store is not None:
            cache_store.close()

    uploaded_files = 0
    if uploader is not None:
        extra: List[str] = []
        if shar_dir is not None and len(resolved_sdirs) == 1:
            cut_names = [os.path.basename(out_p) for _, out_p in manifest_pairs]
            rec_names = [
                f"recording.{key}.tar"
                for name in cut_names
                if (key := _extract_shar_shard_key(name, "cuts")) is not None
            ]
            with tempfile.TemporaryDirectory() as meta_tmp:
                if len(rec_names) == len(cut_names) and cut_names:
                    idx_file = _write_shar_index_file(
                        output_dir=meta_tmp,
                        audio_format="flac",
                        kept_cuts=updated_cuts,
                        kept_sec=kept_sec_updated,
                        cut_names=cut_names,
                        rec_names=rec_names,
                    )
                    extra.append(idx_file)
                uploader.close(extra_files=extra)
        else:
            uploader.close()
        uploaded_files = len(uploader.uploaded_files)

    return {
        "manifests_updated": len(manifest_pairs),
        "total_cuts": total_cuts,
        "updated_cuts": updated_cuts,
        "skipped_empty": skipped_empty,
        "uploaded_files": uploaded_files,
    }


def _build_hf_sample_iterator(
    source: str,
    split: Optional[str] = None,
    max_samples: Optional[int] = None,
    hf_slice_spec: Optional[str] = None,
    yodas_config: str = "id000",
    yodas_require_pnc: bool = False,
    cv_source: str = "hf",
    cv_dir: Optional[str] = None,
    cv_tsv: str = "validated.tsv",
    cv_hf_repo: str = "fsicoli/common_voice_17_0",
    cv_hf_config: str = "id",
    cv_min_up_votes: int = 1,
    cv_max_down_votes: int = 0,
) -> Tuple[Iterable[Dict[str, Any]], str]:
    from turboctc.prepare.gigaspeech2 import _iter_hf_gigaspeech2_id, parse_hf_slice
    from turboctc.prepare.sources import iter_common_voice_hf, iter_common_voice_tsv, iter_yodas_hf

    hf_slice = parse_hf_slice(hf_slice_spec)
    src = source.strip().lower()
    if src == "gs2":
        resolved_split = split or "train"
        return (
            _iter_hf_gigaspeech2_id(split=resolved_split, max_samples=max_samples, hf_slice=hf_slice),
            f"gigaspeech2_id_{resolved_split}",
        )
    if src == "cv":
        resolved_split = split or "validated"
        if cv_source == "tsv":
            if not cv_dir:
                raise ValueError("--cv_dir is required when --cv_source tsv")
            return (
                iter_common_voice_tsv(
                    cv_dir=cv_dir,
                    tsv_name=cv_tsv,
                    min_up_votes=cv_min_up_votes,
                    max_down_votes=cv_max_down_votes,
                    max_samples=max_samples,
                ),
                "common_voice_id",
            )
        return (
            iter_common_voice_hf(
                repo_id=cv_hf_repo,
                config_name=cv_hf_config,
                split=resolved_split,
                min_up_votes=cv_min_up_votes,
                max_down_votes=cv_max_down_votes,
                max_samples=max_samples,
                hf_slice=hf_slice,
            ),
            "common_voice_id",
        )
    if src == "yodas":
        resolved_split = split or "train"
        return (
            iter_yodas_hf(
                config_names=yodas_config,
                split=resolved_split,
                require_pnc=yodas_require_pnc,
                max_samples=max_samples,
                hf_slice=hf_slice,
            ),
            f"yodas_{yodas_config.split(',')[0].strip()}",
        )
    raise ValueError(f"Unsupported source {source!r}; expected 'gs2', 'cv', or 'yodas'.")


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

    p_tok = sub.add_parser("train-tokenizer", help="Train SentencePiece BPE (512/1024/2048/4096) from Lhotse manifests")
    p_tok.add_argument("--cuts", type=str, default=None)
    p_tok.add_argument("--supervisions", type=str, default=None)
    p_tok.add_argument("--shar_dir", type=str, default=None)
    p_tok.add_argument("--output_prefix", type=str, required=True)
    p_tok.add_argument("--vocab_size", type=int, nargs="+", default=[2048])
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
    p_exp.add_argument("--num_workers", type=int, default=1, help="Parallel worker threads for audio decoding/encoding while sharing 1 PNC GPU model")
    p_exp.add_argument("--num_gpu_workers", type=int, default=1, help="Spawn N parallel export processes, each loading its own PNC GPU model on an independent --hf_slice K/N")
    p_exp.add_argument("--shard_stride", type=int, default=10000, help="Shard offset stride between parallel --num_gpu_workers processes")
    p_exp.add_argument("--resume", action="store_true", help="Resume export-hf-shar from export_state.json in output_dir")
    _add_hf_upload_args(p_exp)

    p_pnc = sub.add_parser("restore-pnc", help="Restore punctuation & capitalization in Lhotse CutSet or Shar metadata")
    p_pnc.add_argument("--cuts", type=str, default=None)
    p_pnc.add_argument("--shar_dir", type=str, default=None)
    p_pnc.add_argument("--output_manifest", type=str, default=None)
    p_pnc.add_argument("--pnc_model", type=str, default=DEFAULT_PNC_MODEL)
    p_pnc.add_argument("--pnc_mode", choices=["always", "if_missing"], default="always")
    p_pnc.add_argument("--pnc_cache_db", type=str, default=None)
    p_pnc.add_argument("--pnc_batch_size", type=int, default=128)
    p_pnc.add_argument("--pnc_device", type=str, default=None)
    p_pnc.add_argument("--pnc_dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p_pnc.add_argument("--no_numbers_to_words", action="store_true")
    p_pnc.add_argument("--hf_repo", type=str, default=None, help="Optional HF dataset repo to re-upload updated cuts/manifests")
    p_pnc.add_argument("--hf_path_prefix", type=str, default=None, help="Optional subpath inside `--hf_repo` (e.g. `gs2`)")

    return parser.parse_args()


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
        model_name=pnc_model,
        device=pnc_device,
        dtype=pnc_dtype,
        batch_size=pnc_batch_size,
        numbers_to_words=numbers_to_words,
    )
    cache_store = PncCacheStore(pnc_cache_db) if pnc_cache_db else None
    return restorer, cache_store


def _build_parallel_worker_cmd(
    *,
    worker_idx: int,
    num_gpu_workers: int,
    shard_stride: int,
    source: str,
    output_dir: str,
    split: Optional[str],
    yodas_config: str,
    yodas_require_pnc: bool,
    cv_source: str,
    cv_dir: Optional[str],
    cv_tsv: str,
    cv_hf_repo: str,
    cv_hf_config: str,
    cv_min_up_votes: int,
    cv_max_down_votes: int,
    min_duration: float,
    max_duration: float,
    max_hours: Optional[float],
    max_samples: Optional[int],
    audio_format: str,
    shard_size: Optional[int],
    text_mode: str,
    no_numbers_to_words: bool,
    pnc_model: str,
    pnc_mode: str,
    pnc_cache_db: Optional[str],
    pnc_batch_size: int,
    pnc_device: Optional[str],
    pnc_dtype: str,
    tokenizer: Optional[str],
    filter_ctc_invalid: bool,
    num_workers: int,
    resume: bool,
    hf_repo: Optional[str],
    hf_path_prefix: Optional[str],
    no_delete_after_upload: bool,
    keep_cuts_local: bool,
    max_pending_uploads: int,
    shard_offset: int,
) -> List[str]:
    """Build CLI command for a single `export-hf-shar` worker process."""
    worker_out = os.path.join(output_dir, f"worker_{worker_idx}")
    worker_offset = int(shard_offset) + worker_idx * int(shard_stride)
    per_worker_threads = max(1, int(num_workers) // max(1, int(num_gpu_workers)))
    cmd = [
        sys.executable,
        "-m",
        "turboctc.prepare.lhotse",
        "export-hf-shar",
        "--source",
        source,
        "--output_dir",
        worker_out,
        "--hf_slice",
        f"{worker_idx}/{num_gpu_workers}",
        "--shard_offset",
        str(worker_offset),
        "--min_duration",
        str(min_duration),
        "--max_duration",
        str(max_duration),
        "--audio_format",
        audio_format,
        "--text_mode",
        text_mode,
        "--pnc_model",
        pnc_model,
        "--pnc_mode",
        pnc_mode,
        "--pnc_batch_size",
        str(pnc_batch_size),
        "--pnc_dtype",
        pnc_dtype,
        "--num_workers",
        str(per_worker_threads),
        "--num_gpu_workers",
        "1",
        "--max_pending_uploads",
        str(max_pending_uploads),
    ]
    if split is not None:
        cmd.extend(["--split", split])
    if source == "yodas":
        cmd.extend(["--yodas_config", yodas_config])
        if yodas_require_pnc:
            cmd.append("--yodas_require_pnc")
    elif source == "cv":
        cmd.extend(
            [
                "--cv_source",
                cv_source,
                "--cv_tsv",
                cv_tsv,
                "--cv_hf_repo",
                cv_hf_repo,
                "--cv_hf_config",
                cv_hf_config,
                "--cv_min_up_votes",
                str(cv_min_up_votes),
                "--cv_max_down_votes",
                str(cv_max_down_votes),
            ]
        )
        if cv_dir is not None:
            cmd.extend(["--cv_dir", cv_dir])
    if shard_size is not None:
        cmd.extend(["--shard_size", str(shard_size)])
    if max_hours is not None:
        cmd.extend(["--max_hours", str(float(max_hours) / num_gpu_workers)])
    if max_samples is not None:
        base_n, rem = divmod(int(max_samples), num_gpu_workers)
        w_samples = base_n + (1 if worker_idx < rem else 0)
        cmd.extend(["--max_samples", str(w_samples)])
    if no_numbers_to_words:
        cmd.append("--no_numbers_to_words")
    if pnc_cache_db is not None:
        cmd.extend(["--pnc_cache_db", pnc_cache_db])
    if pnc_device is not None:
        cmd.extend(["--pnc_device", pnc_device])
    if tokenizer is not None:
        cmd.extend(["--tokenizer", tokenizer])
    if filter_ctc_invalid:
        cmd.append("--filter_ctc_invalid")
    if resume:
        cmd.append("--resume")
    if hf_repo is not None:
        cmd.extend(["--hf_repo", hf_repo])
    if hf_path_prefix is not None:
        cmd.extend(["--hf_path_prefix", hf_path_prefix])
    if no_delete_after_upload:
        cmd.append("--no_delete_after_upload")
    if keep_cuts_local:
        cmd.append("--keep_cuts_local")
    return cmd


def _run_parallel_export_hf_shar(
    *,
    num_gpu_workers: int,
    shard_stride: int,
    hf_slice: Optional[str],
    output_dir: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Spawn N parallel `export-hf-shar` processes across `--hf_slice k/N` with disjoint shard offsets."""
    n_workers = int(num_gpu_workers)
    if hf_slice is not None:
        raise ValueError(
            "--num_gpu_workers > 1 cannot be combined with --hf_slice; slices 0/N..N-1/N are assigned automatically."
        )
    if int(shard_stride) < 1:
        raise ValueError(f"--shard_stride must be >= 1, got {shard_stride}")

    os.makedirs(output_dir, exist_ok=True)
    print(
        f"[Lhotse Parallel Export] Launching {n_workers} GPU worker processes "
        f"(shard_stride={shard_stride}, output_dir={output_dir})...",
        flush=True,
    )

    procs: List[subprocess.Popen] = []
    threads: List[threading.Thread] = []
    worker_stats: List[Optional[Dict[str, Any]]] = [None] * n_workers
    print_lock = threading.Lock()

    def _stream_worker(idx: int, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        last_json: Optional[Dict[str, Any]] = None
        for line in proc.stdout:
            stripped = line.rstrip("\n")
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    last_json = json.loads(stripped)
                except Exception:
                    pass
            with print_lock:
                print(f"[GPU Worker {idx}/{n_workers}] {stripped}", flush=True)
        worker_stats[idx] = last_json

    try:
        for idx in range(n_workers):
            cmd = _build_parallel_worker_cmd(
                worker_idx=idx,
                num_gpu_workers=n_workers,
                shard_stride=shard_stride,
                output_dir=output_dir,
                **kwargs,
            )
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procs.append(proc)
            t = threading.Thread(target=_stream_worker, args=(idx, proc), daemon=True)
            t.start()
            threads.append(t)

        exit_codes = [p.wait() for p in procs]
        for t in threads:
            t.join(timeout=5.0)
    except KeyboardInterrupt:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait()
        raise

    failed = [(idx, rc) for idx, rc in enumerate(exit_codes) if rc != 0]
    if failed:
        raise RuntimeError(f"Parallel export worker(s) failed: {failed}")

    agg: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_gpu_workers": n_workers,
        "seen": 0,
        "kept_cuts": 0,
        "kept_hours": 0.0,
        "dropped_duration": 0,
        "dropped_empty_text": 0,
        "dropped_ctc_length": 0,
        "dropped_audio": 0,
        "uploaded_files": 0,
    }
    for st in worker_stats:
        if not st:
            continue
        for key in (
            "seen",
            "kept_cuts",
            "dropped_duration",
            "dropped_empty_text",
            "dropped_ctc_length",
            "dropped_audio",
            "uploaded_files",
        ):
            agg[key] += int(st.get(key, 0) or 0)
        agg["kept_hours"] = round(agg["kept_hours"] + float(st.get("kept_hours", 0.0) or 0.0), 4)
    return agg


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
        if int(getattr(cfg, "num_gpu_workers", 1)) > 1:
            return _run_parallel_export_hf_shar(
                num_gpu_workers=int(cfg.num_gpu_workers),
                shard_stride=int(getattr(cfg, "shard_stride", 10000)),
                hf_slice=cfg.hf_slice,
                source=cfg.source,
                output_dir=cfg.output_dir,
                split=cfg.split,
                yodas_config=cfg.yodas_config,
                yodas_require_pnc=cfg.yodas_require_pnc,
                cv_source=cfg.cv_source,
                cv_dir=cfg.cv_dir,
                cv_tsv=cfg.cv_tsv,
                cv_hf_repo=cfg.cv_hf_repo,
                cv_hf_config=cfg.cv_hf_config,
                cv_min_up_votes=cfg.cv_min_up_votes,
                cv_max_down_votes=cfg.cv_max_down_votes,
                min_duration=cfg.min_duration_sec,
                max_duration=cfg.max_duration_sec,
                max_hours=cfg.max_hours,
                max_samples=cfg.max_samples,
                audio_format=cfg.audio_format,
                shard_size=cfg.shard_size,
                text_mode=cfg.text_mode,
                no_numbers_to_words=(not num_to_words),
                pnc_model=cfg.pnc_model,
                pnc_mode=cfg.pnc_mode,
                pnc_cache_db=cfg.pnc_cache_db,
                pnc_batch_size=cfg.pnc_batch_size,
                pnc_device=cfg.pnc_device,
                pnc_dtype=cfg.pnc_dtype,
                tokenizer=cfg.tokenizer_path,
                filter_ctc_invalid=cfg.filter_ctc_invalid,
                num_workers=cfg.num_jobs,
                resume=cfg.resume,
                hf_repo=cfg.hf_repo,
                hf_path_prefix=cfg.hf_path_prefix,
                no_delete_after_upload=(not cfg.delete_after_upload),
                keep_cuts_local=cfg.keep_cuts_local,
                max_pending_uploads=cfg.max_pending_uploads,
                shard_offset=cfg.shard_offset,
            )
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
        uploader = _build_restore_uploader(
            hf_repo=cfg.hf_repo,
            hf_path_prefix=cfg.hf_path_prefix,
            shar_dir=cfg.shar_dir,
            fallback_path=(cfg.output_manifest or cfg.cuts_path),
            max_pending_uploads=cfg.max_pending_uploads,
        )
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
            uploader=uploader,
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
        f"Unsupported lhotse action {cfg.action!r}; expected prepare-gs2, subset, to-shar, export-hf-shar, restore-pnc, or train-tokenizer."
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
        if int(args.num_gpu_workers) > 1:
            stats = _run_parallel_export_hf_shar(
                num_gpu_workers=int(args.num_gpu_workers),
                shard_stride=int(args.shard_stride),
                hf_slice=args.hf_slice,
                source=args.source,
                output_dir=args.output_dir,
                split=args.split,
                yodas_config=args.yodas_config,
                yodas_require_pnc=args.yodas_require_pnc,
                cv_source=args.cv_source,
                cv_dir=args.cv_dir,
                cv_tsv=args.cv_tsv,
                cv_hf_repo=args.cv_hf_repo,
                cv_hf_config=args.cv_hf_config,
                cv_min_up_votes=args.cv_min_up_votes,
                cv_max_down_votes=args.cv_max_down_votes,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                max_hours=args.max_hours,
                max_samples=args.max_samples,
                audio_format=args.audio_format,
                shard_size=args.shard_size,
                text_mode=args.text_mode,
                no_numbers_to_words=args.no_numbers_to_words,
                pnc_model=args.pnc_model,
                pnc_mode=args.pnc_mode,
                pnc_cache_db=args.pnc_cache_db,
                pnc_batch_size=args.pnc_batch_size,
                pnc_device=args.pnc_device,
                pnc_dtype=args.pnc_dtype,
                tokenizer=args.tokenizer,
                filter_ctc_invalid=args.filter_ctc_invalid,
                num_workers=args.num_workers,
                resume=args.resume,
                hf_repo=args.hf_repo,
                hf_path_prefix=args.hf_path_prefix,
                no_delete_after_upload=args.no_delete_after_upload,
                keep_cuts_local=args.keep_cuts_local,
                max_pending_uploads=args.max_pending_uploads,
                shard_offset=args.shard_offset,
            )
            print(json.dumps(stats), flush=True)
            return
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
                num_workers=args.num_workers,
                resume=args.resume,
            )
        finally:
            if cache_store is not None:
                cache_store.close()
        print(json.dumps(stats), flush=True)
    elif args.command == "restore-pnc":
        uploader = _build_restore_uploader(
            hf_repo=args.hf_repo,
            hf_path_prefix=args.hf_path_prefix,
            shar_dir=args.shar_dir,
            fallback_path=(args.output_manifest or args.cuts),
        )
        stats = restore_pnc_for_lhotse_cuts(
            cuts_path=args.cuts,
            shar_dir=args.shar_dir,
            output_manifest=args.output_manifest,
            pnc_model=args.pnc_model,
            pnc_mode=args.pnc_mode,
            pnc_cache_db=args.pnc_cache_db,
            pnc_batch_size=args.pnc_batch_size,
            numbers_to_words=(not args.no_numbers_to_words),
            device=args.pnc_device,
            dtype=args.pnc_dtype,
            uploader=uploader,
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


if __name__ == "__main__":
    main()
