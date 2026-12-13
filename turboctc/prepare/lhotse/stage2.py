"""Curate and filter Lhotse Shar/CutSet datasets for Stage 2 LLM distillation."""

import json
import os
import sys
from typing import Any, Dict, Optional, Sequence, Set, Union

from turboctc.data.lhotse import (
    _extract_cut_text,
    _require_lhotse,
    filter_cuts_for_ctc,
    load_lhotse_cuts,
)
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.export_hf import _write_cut_bytes_to_shar
from turboctc.prepare.lhotse.shar import (
    _SharUploadTracker,
    _write_shar_index_file,
    encode_waveform_bytes,
)
from turboctc.prepare.sources import is_stage2_text_clean
from turboctc.preprocessing.text import IndonesianBPETokenizer, normalize_text_for_mode


def _extract_raw_recording_bytes(cut: Any, target_format: str) -> Optional[bytes]:
    """Return raw encoded audio bytes from a Shar memory recording when format matches."""
    rec = getattr(cut, "recording", None)
    sources = getattr(rec, "sources", None) or []
    if len(sources) != 1:
        return None
    src = sources[0]
    if getattr(src, "type", None) != "memory":
        return None
    data = getattr(src, "source", None)
    if not isinstance(data, (bytes, bytearray)):
        return None
    fmt = target_format.strip().lower()
    if fmt == "flac" and bytes(data[:4]) == b"fLaC":
        return bytes(data)
    if fmt == "wav" and bytes(data[:4]) == b"RIFF":
        return bytes(data)
    return None


def _load_dnsmos_scorer():
    """Lazily import `speechmos.dnsmos` when DNSMOS filtering is enabled."""
    try:
        from speechmos import dnsmos
    except ImportError as exc:
        raise ImportError(
            "DNSMOS filtering requires `speechmos`. Install it with `pip install speechmos`."
        ) from exc
    return dnsmos


def prepare_stage2_shar(
    *,
    shar_dir: Optional[str] = None,
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    output_dir: str,
    audio_format: str = "flac",
    shard_size: int = 1000,
    max_hours: Optional[float] = 2000.0,
    max_samples: Optional[int] = None,
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 20.0,
    min_words: int = 5,
    max_consecutive_repeats: int = 3,
    max_word_dominance: float = 0.6,
    min_dnsmos: Optional[float] = None,
    dnsmos_field: str = "OVRL",
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    filter_ctc_invalid: bool = True,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    shuffle_shards: bool = True,
    balance_alpha: Optional[float] = 0.8,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    resume: bool = False,
    log_every: int = 1000,
) -> Dict[str, Any]:
    """Filter Lhotse cuts for Stage 2 (duration, text quality, optional DNSMOS) and export Shar."""
    if min_duration_sec < 0.0 or max_duration_sec < min_duration_sec:
        raise ValueError(
            f"Expected 0 <= min_duration_sec <= max_duration_sec, got ({min_duration_sec}, {max_duration_sec})."
        )
    if max_hours is not None and max_hours <= 0.0:
        raise ValueError(f"max_hours must be > 0 when set, got {max_hours}.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be > 0 when set, got {max_samples}.")

    if min_dnsmos is not None:
        print(
            f"[Stage2 Prep] Loading DNSMOS model (field={dnsmos_field}, min_score={min_dnsmos})...",
            file=sys.stderr,
            flush=True,
        )
        dnsmos_mod = _load_dnsmos_scorer()
        print("[Stage2 Prep] DNSMOS model loaded.", file=sys.stderr, flush=True)
    else:
        dnsmos_mod = None

    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    print(
        f"[Stage2 Prep] Loading cuts and exporting Shar to {output_dir} "
        f"(shard_size={shard_size}, max_hours={max_hours}, max_samples={max_samples})...",
        file=sys.stderr,
        flush=True,
    )

    cuts = load_lhotse_cuts(
        cuts_path=cuts_path,
        recordings_path=recordings_path,
        supervisions_path=supervisions_path,
        shar_dir=shar_dir,
        shuffle_shards=shuffle_shards,
        balance_alpha=balance_alpha,
        corpus_weights=corpus_weights,
    )
    filtered = filter_cuts_for_ctc(
        cuts,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        tokenizer=tokenizer,
        filter_ctc_invalid=filter_ctc_invalid and (tokenizer is not None),
        frame_rate_hz=frame_rate_hz,
        max_ctc_length_ratio=max_ctc_length_ratio,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
    )

    os.makedirs(output_dir, exist_ok=True)
    max_sec = float(max_hours) * 3600.0 if max_hours is not None else float("inf")
    print(
        "[Stage2 Prep] Input CutSet ready; opening SharWriter and iterating cuts...",
        file=sys.stderr,
        flush=True,
    )

    state_path = os.path.join(output_dir, "stage2_state.json")
    seen_ids_path = os.path.join(output_dir, "stage2_seen_ids.txt")
    seen_cuts = 0
    kept_cuts = 0
    kept_sec = 0.0
    dropped_text_clean = 0
    dropped_dnsmos = 0
    effective_shard_offset = int(shard_offset)
    seen_ids: Set[str] = set()
    index_path: Optional[str] = None

    if resume and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                saved = json.load(sf)
            seen_cuts = int(saved.get("seen_cuts", 0))
            kept_cuts = int(saved.get("kept_cuts", 0))
            kept_sec = float(saved.get("kept_sec", 0.0))
            dropped_text_clean = int(saved.get("dropped_text_clean", 0))
            dropped_dnsmos = int(saved.get("dropped_dnsmos", 0))
            effective_shard_offset = max(effective_shard_offset, int(saved.get("next_shard_offset", 0)))
            if os.path.exists(seen_ids_path):
                with open(seen_ids_path, "r", encoding="utf-8") as idf:
                    seen_ids = {line.strip() for line in idf if line.strip()}
            print(
                f"[Stage2 Prep] Resuming from kept={kept_cuts} ({kept_sec / 3600.0:.2f}h), "
                f"seen={seen_cuts}, shard_offset={effective_shard_offset}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:
            print(f"[Stage2 Prep] Warning: failed to load {state_path}: {exc}", file=sys.stderr, flush=True)

    def _save_state(next_offset: int, new_ids: Sequence[str]) -> None:
        if new_ids:
            with open(seen_ids_path, "a", encoding="utf-8") as idf:
                for uid in new_ids:
                    idf.write(f"{uid}\n")
        tmp_path = f"{state_path}.tmp"
        payload = {
            "seen_cuts": seen_cuts,
            "kept_cuts": kept_cuts,
            "kept_sec": kept_sec,
            "dropped_text_clean": dropped_text_clean,
            "dropped_dnsmos": dropped_dnsmos,
            "next_shard_offset": next_offset,
        }
        with open(tmp_path, "w", encoding="utf-8") as sf:
            json.dump(payload, sf)
        os.replace(tmp_path, state_path)

    if resume and ((max_samples is not None and kept_cuts >= max_samples) or kept_sec >= max_sec):
        print(
            f"[Stage2 Prep] Target already reached ({kept_cuts} cuts, {kept_sec / 3600.0:.2f}h); skipping.",
            file=sys.stderr,
            flush=True,
        )
        return {
            "output_dir": output_dir,
            "shar_index": os.path.join(output_dir, "shar_index.json"),
            "seen_cuts": seen_cuts,
            "kept_cuts": kept_cuts,
            "kept_hours": round(kept_sec / 3600.0, 4),
            "dropped_text_clean": dropped_text_clean,
            "dropped_dnsmos": dropped_dnsmos,
        }

    pending_seen_ids = []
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

        for cut in filtered:
            cut_id = str(cut.id)
            if cut_id in seen_ids:
                continue
            if max_samples is not None and kept_cuts >= max_samples:
                break
            dur = float(cut.duration)
            if kept_cuts > 0 and kept_sec + dur > max_sec:
                break
            if kept_cuts == 0 and dur > max_sec:
                continue

            seen_cuts += 1
            seen_ids.add(cut_id)
            pending_seen_ids.append(cut_id)
            if seen_cuts == 1:
                print(
                    f"[Stage2 Prep] First cut received (id={getattr(cut, 'id', '?')}, dur={dur:.2f}s).",
                    file=sys.stderr,
                    flush=True,
                )
            elif log_every > 0 and seen_cuts % log_every == 0:
                print(
                    f"[Stage2 Prep] Progress: seen={seen_cuts} kept={kept_cuts} ({kept_sec / 3600.0:.2f}h) "
                    f"dropped_text={dropped_text_clean} dropped_dnsmos={dropped_dnsmos}",
                    file=sys.stderr,
                    flush=True,
                )
            raw_text = _extract_cut_text(cut)
            norm_text = normalize_text_for_mode(
                raw_text,
                text_mode=text_mode,
                numbers_to_words=numbers_to_words,
            )
            if not is_stage2_text_clean(
                norm_text,
                min_words=min_words,
                max_consecutive_repeats=max_consecutive_repeats,
                max_word_dominance=max_word_dominance,
            ):
                dropped_text_clean += 1
                continue

            sr = int(getattr(cut, "sampling_rate", 16000) or 16000)
            audio_bytes = _extract_raw_recording_bytes(cut, audio_format)

            if dnsmos_mod is not None and min_dnsmos is not None:
                audio = cut.load_audio()
                if audio.ndim > 1:
                    audio = audio.mean(axis=0)
                scores = dnsmos_mod.run(audio, sr=sr)
                score = float(scores.get(dnsmos_field, 0.0))
                if score < float(min_dnsmos):
                    dropped_dnsmos += 1
                    continue
                if audio_bytes is None:
                    audio_bytes = encode_waveform_bytes(audio, sr, audio_format)
            elif audio_bytes is None:
                audio = cut.load_audio()
                if audio.ndim > 1:
                    audio = audio.mean(axis=0)
                audio_bytes = encode_waveform_bytes(audio, sr, audio_format)
            raw_custom = getattr(cut, "custom", None) or {}
            clean_custom = {
                k: v for k, v in raw_custom.items() if k not in ("shard_origin", "shar_epoch")
            }
            if text_mode == "pnc":
                clean_custom["pnc_text"] = norm_text
            _write_cut_bytes_to_shar(
                lhotse,
                writer,
                utt_id=str(cut.id),
                dur=dur,
                supervisions=list(getattr(cut, "supervisions", None) or []),
                custom=clean_custom,
                audio_bytes=audio_bytes,
                audio_format=audio_format,
                sample_rate=sr,
            )
            kept_cuts += 1
            kept_sec += dur
            prev_shards = len(tracker.cut_names)
            tracker.enqueue_closed()
            if len(tracker.cut_names) > prev_shards:
                _save_state(effective_shard_offset + len(tracker.cut_names), pending_seen_ids)
                pending_seen_ids.clear()
            for idx in range(prev_shards, len(tracker.cut_names)):
                print(
                    f"[Stage2 Prep] Completed shard #{idx + 1}: "
                    f"{tracker.cut_names[idx]} / {tracker.rec_names[idx]} | "
                    f"seen={seen_cuts} kept={kept_cuts} ({kept_sec / 3600.0:.2f}h) "
                    f"dropped_text={dropped_text_clean} dropped_dnsmos={dropped_dnsmos}",
                    file=sys.stderr,
                    flush=True,
                )

            if log_every > 0 and kept_cuts % log_every == 0 and seen_cuts % log_every != 0:
                _save_state(effective_shard_offset + len(tracker.cut_names), pending_seen_ids)
                pending_seen_ids.clear()
                print(
                    f"[Stage2 Prep] seen={seen_cuts} kept={kept_cuts} ({kept_sec / 3600.0:.2f}h) "
                    f"dropped_text={dropped_text_clean} dropped_dnsmos={dropped_dnsmos}",
                    file=sys.stderr,
                    flush=True,
                )

    prev_shards = len(tracker.cut_names)
    tracker.finalize(kept_cuts, kept_sec)
    _save_state(effective_shard_offset + len(tracker.cut_names), pending_seen_ids)
    pending_seen_ids.clear()
    for idx in range(prev_shards, len(tracker.cut_names)):
        print(
            f"[Stage2 Prep] Completed final shard #{idx + 1}: "
            f"{tracker.cut_names[idx]} / {tracker.rec_names[idx]}",
            file=sys.stderr,
            flush=True,
        )
    index_path = _write_shar_index_file(
        output_dir=output_dir,
        audio_format=audio_format,
        kept_cuts=kept_cuts,
        kept_sec=kept_sec,
        cut_names=tracker.cut_names,
        rec_names=tracker.rec_names,
        shard_offset=effective_shard_offset,
    )
    print(
        f"[Stage2 Prep] Done: shards={len(tracker.cut_names)} seen={seen_cuts} "
        f"kept={kept_cuts} ({kept_sec / 3600.0:.2f}h) "
        f"dropped_text={dropped_text_clean} dropped_dnsmos={dropped_dnsmos} "
        f"index={index_path}",
        file=sys.stderr,
        flush=True,
    )

    return {
        "output_dir": output_dir,
        "shar_index": index_path,
        "seen_cuts": seen_cuts,
        "kept_cuts": kept_cuts,
        "kept_hours": round(kept_sec / 3600.0, 4),
        "dropped_text_clean": dropped_text_clean,
        "dropped_dnsmos": dropped_dnsmos,
    }
