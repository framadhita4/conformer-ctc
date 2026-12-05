"""Streaming Hugging Face dataset export to Lhotse Shar ."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue as queue_mod
import threading
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from turboctc.data.lhotse import _require_lhotse
from turboctc.prepare.io import HFShardUploader, encode_sample_audio_to_bytes
from turboctc.prepare.lhotse.pnc import _apply_pnc_to_texts, _build_restorer_and_cache
from turboctc.prepare.lhotse.shar import (
    _SharUploadTracker,
    _maybe_create_uploader,
)
from turboctc.prepare.pnc import BatchedPunctuationTruecaser, PncCacheStore, has_pnc_formatting
from turboctc.preprocessing.text import IndonesianBPETokenizer, is_ctc_length_valid


def _write_sample_batch_to_shar(
    *,
    lhotse: Any,
    writer: Any,
    batch_buf: List[Tuple[str, Dict[str, Any]]],
    stats: Dict[str, Any],
    kept_sec: float,
    max_sec: float,
    max_samples: Optional[int],
    min_duration_sec: float,
    max_duration_sec: float,
    text_mode: str,
    numbers_to_words: Optional[bool],
    pnc_restorer: Optional[BatchedPunctuationTruecaser],
    pnc_mode: str,
    pnc_cache: Optional[PncCacheStore],
    tokenizer: Optional[IndonesianBPETokenizer],
    filter_ctc_invalid: bool,
    frame_rate_hz: float,
    max_ctc_length_ratio: float,
    default_dataset: str,
    log_every: int,
    tracker: Optional[_SharUploadTracker] = None,
    pool: Optional[ThreadPoolExecutor] = None,
) -> Tuple[float, bool]:
    """Run P&C restoration, audio encoding, filtering, and SharWriter output for one buffered batch."""
    if not batch_buf:
        return kept_sec, False

    def _encode_one(item: Tuple[str, Dict[str, Any], str]) -> Tuple[str, Dict[str, Any], str, Optional[Any]]:
        uid, smp, n_txt = item
        try:
            audio_bytes, _ = encode_sample_audio_to_bytes(smp, target_sr=16000)
            rec = lhotse.Recording.from_bytes(audio_bytes, recording_id=uid)
            return uid, smp, n_txt, rec
        except Exception:
            return uid, smp, n_txt, None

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

    stop_requested = False
    for utt_id, sample, norm_text, rec in encoded_results:
        if stop_requested:
            break
        if rec is None:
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
            "has_pnc": (text_mode == "pnc") and (pnc_mode != "none" or has_pnc_formatting(norm_text)),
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
    return kept_sec, stop_requested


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

    def _flush_buffer(
        writer: SharWriter,
        tracker: Optional[_SharUploadTracker] = None,
        pool: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        nonlocal kept_sec, stop_requested
        kept_sec, stop_requested = _write_sample_batch_to_shar(
            lhotse=lhotse,
            writer=writer,
            batch_buf=batch_buf,
            stats=stats,
            kept_sec=kept_sec,
            max_sec=max_sec,
            max_samples=max_samples,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
            pnc_restorer=pnc_restorer,
            pnc_mode=pnc_mode,
            pnc_cache=pnc_cache,
            tokenizer=tokenizer,
            filter_ctc_invalid=filter_ctc_invalid,
            frame_rate_hz=frame_rate_hz,
            max_ctc_length_ratio=max_ctc_length_ratio,
            default_dataset=default_dataset,
            log_every=log_every,
            tracker=tracker,
            pool=pool,
        )

    eff_batch = max(4096, int(pnc_batch_size) * 8)
    eff_workers = max(1, int(num_workers))
    pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=eff_workers) if eff_workers > 1 else None
    stop_prefetch = threading.Event()
    sample_queue: queue_mod.Queue = queue_mod.Queue(maxsize=2048)

    def _prefetch_samples() -> None:
        try:
            for item in samples:
                while not stop_prefetch.is_set():
                    try:
                        sample_queue.put((True, item), timeout=0.5)
                        break
                    except queue_mod.Full:
                        continue
                if stop_prefetch.is_set():
                    break
            if not stop_prefetch.is_set():
                sample_queue.put((False, None))
        except BaseException as exc:
            while not stop_prefetch.is_set():
                try:
                    sample_queue.put((False, exc), timeout=0.5)
                    break
                except queue_mod.Full:
                    continue

    def _iter_prefetched() -> Iterator[Dict[str, Any]]:
        while True:
            ok, payload = sample_queue.get()
            if not ok:
                if payload is not None:
                    raise payload
                break
            yield payload

    prefetch_thread = threading.Thread(target=_prefetch_samples, name="lhotse-sample-prefetch", daemon=True)
    prefetch_thread.start()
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
            for idx, sample in enumerate(_iter_prefetched()):
                if idx < resume_seen:
                    continue
                if stop_requested:
                    stop_prefetch.set()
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
        stop_prefetch.set()
        prefetch_thread.join(timeout=5.0)
        if pool is not None:
            pool.shutdown(wait=True)
    stats["kept_hours"] = round(kept_sec / 3600.0, 4)
    stats.update(final_info)
    return stats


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
