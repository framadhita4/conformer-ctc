"""Offline Lhotse Shar-to-Shar multi-turn speech augmentation pipeline."""

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from turboctc.augmentation.multi_turn import compose_multi_turn_speech
from turboctc.data.lhotse import _extract_cut_utt_id, _require_lhotse
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.multi_turn_pool import cut_to_turn, pop_turn_group, resolve_source_group
from turboctc.prepare.lhotse.shar import (
    _SharUploadTracker,
    encode_waveform_bytes,
    write_cut_bytes_to_shar,
)
from turboctc.prepare.lhotse.shar_utils import open_augment_pass_cuts, validate_augment_bounds


def _build_multi_turn_metadata(lhotse: Any, utt_id: str, mixed: Any) -> Tuple[List[Any], Dict[str, Any]]:
    sups = [
        lhotse.SupervisionSegment(
            id=f"{utt_id}_t{idx:02d}", recording_id=utt_id, start=round(seg.start, 6),
            duration=round(seg.duration, 6), channel=0, language="id", text=seg.text,
        )
        for idx, seg in enumerate(mixed.segments)
    ]
    custom: Dict[str, Any] = {
        "dataset": "multi_turn",
        "num_turns": len(mixed.segments),
        "source_datasets": sorted({s.dataset for s in mixed.segments if s.dataset}),
        "turns": [
            {
                "start": round(s.start, 4), "duration": round(s.duration, 4),
                "source_group": s.source_group, "dataset": s.dataset, "utt_id": s.utt_id,
            }
            for s in mixed.segments
        ],
    }
    return sups, custom


def augment_shar_multi_turn(
    shar_dir: str,
    output_dir: str,
    *,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    min_turns: int = 2,
    max_turns: int = 4,
    min_turn_duration_sec: float = 0.5,
    max_turn_duration_sec: float = 10.0,
    min_duration_sec: float = 1.0,
    max_duration_sec: float = 25.0,
    gap_sec_range: Tuple[float, float] = (0.15, 0.8),
    fade_sec: float = 0.005,
    normalize_rms: bool = True,
    target_rms: float = 0.08,
    max_gain_db: float = 18.0,
    sample_rate: int = 16000,
    pool_size: int = 256,
    repeat_source: Optional[bool] = None,
    max_source_passes: int = 100,
    shuffle_shards: bool = True,
    balance_alpha: Optional[float] = 0.8,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    tokenizer: Optional[Any] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    seed: int = 42,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    log_every: int = 500,
) -> Dict[str, Any]:
    """Read existing Lhotse Shar shards, concatenate turns into multi-turn recordings, and write Shar output."""
    if min_turns < 1 or max_turns < min_turns:
        raise ValueError(f"Expected 1 <= min_turns <= max_turns, got ({min_turns}, {max_turns}).")
    if min_turn_duration_sec <= 0.0 or max_turn_duration_sec < min_turn_duration_sec:
        raise ValueError(
            f"Expected 0 < min_turn_duration_sec <= max_turn_duration_sec, got ({min_turn_duration_sec}, {max_turn_duration_sec})."
        )
    eff_max_passes, max_sec = validate_augment_bounds(
        min_duration_sec, max_duration_sec, max_hours, max_samples, repeat_source, max_source_passes
    )

    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    os.makedirs(output_dir, exist_ok=True)
    eff_max_turn_dur = min(float(max_turn_duration_sec), float(max_duration_sec))
    eff_pool_size = max(int(pool_size), max_turns * 4, 16)
    rng = random.Random(int(seed))
    pool: List[Tuple[Any, str, str]] = []
    kept_cuts = source_cuts_seen = evicted_pool_cuts = passes_completed = 0
    kept_sec = 0.0
    stop_requested = False

    with SharWriter(
        output_dir=output_dir, fields={"recording": audio_format},
        shard_size=shard_size, shard_offset=shard_offset,
    ) as writer:
        tracker = _SharUploadTracker(
            writer=writer, output_dir=output_dir, audio_format=audio_format,
            uploader=uploader, keep_cuts_local=keep_cuts_local, shard_offset=shard_offset,
        )

        def _emit_from_pool(flush_partial: bool = False) -> None:
            nonlocal kept_cuts, kept_sec, evicted_pool_cuts, stop_requested
            min_pool_needed = min_turns if flush_partial else eff_pool_size
            while not stop_requested and len(pool) >= min_pool_needed:
                group_cuts = pop_turn_group(
                    pool, min_turns=min_turns, max_turns=max_turns,
                    min_duration_sec=min_duration_sec, max_duration_sec=max_duration_sec,
                    gap_max_sec=float(gap_sec_range[1]), rng=rng,
                )
                if group_cuts is None:
                    if not flush_partial:
                        while len(pool) >= eff_pool_size:
                            pool.pop(0)
                            evicted_pool_cuts += 1
                    break

                turns = [t for c in group_cuts if (t := cut_to_turn(c, target_sr=sample_rate)) is not None]
                if len(turns) < min_turns:
                    continue
                try:
                    mixed = compose_multi_turn_speech(
                        turns, sample_rate=sample_rate, gap_sec_range=gap_sec_range,
                        fade_sec=fade_sec, normalize_rms=normalize_rms, target_rms=target_rms,
                        max_gain_db=max_gain_db, text_mode=text_mode,
                        numbers_to_words=numbers_to_words, rng=rng,
                    )
                except ValueError:
                    continue

                dur = float(mixed.duration)
                if dur < min_duration_sec or dur > max_duration_sec:
                    continue
                if kept_cuts > 0 and kept_sec + dur > max_sec:
                    stop_requested = True
                    break
                if kept_cuts == 0 and dur > max_sec:
                    continue

                utt_id = f"mt_{passes_completed:03d}_{kept_cuts:08d}"
                audio_bytes = encode_waveform_bytes(mixed.waveform, sample_rate=sample_rate, audio_format=audio_format)
                sups, custom = _build_multi_turn_metadata(lhotse, utt_id, mixed)
                write_cut_bytes_to_shar(
                    lhotse, writer, utt_id=utt_id, dur=dur, supervisions=sups, custom=custom,
                    audio_bytes=audio_bytes, audio_format=audio_format, sample_rate=sample_rate,
                )
                kept_cuts += 1
                kept_sec += dur
                tracker.enqueue_closed()
                if log_every > 0 and kept_cuts % log_every == 0:
                    print(
                        f"[Lhotse Multi-Turn] kept={kept_cuts:,} ({kept_sec / 3600.0:.2f}h) "
                        f"source_seen={source_cuts_seen:,} pass={passes_completed + 1}",
                        flush=True,
                    )
                if max_samples is not None and kept_cuts >= max_samples:
                    stop_requested = True
                    break

        consecutive_empty = 0
        for pass_idx in range(eff_max_passes):
            if stop_requested:
                break
            filtered = open_augment_pass_cuts(
                shar_dir=shar_dir, seed=int(seed) + pass_idx, shuffle_shards=shuffle_shards,
                balance_alpha=balance_alpha, corpus_weights=corpus_weights,
                min_duration_sec=min_turn_duration_sec, max_duration_sec=eff_max_turn_dur,
                tokenizer=tokenizer, filter_ctc_invalid=filter_ctc_invalid,
                frame_rate_hz=frame_rate_hz, max_ctc_length_ratio=max_ctc_length_ratio,
                text_mode=text_mode, numbers_to_words=numbers_to_words,
            )
            pass_source_seen = 0
            cuts_before = kept_cuts
            for cut in filtered:
                if stop_requested:
                    break
                pass_source_seen += 1
                source_cuts_seen += 1
                pool.append((cut, resolve_source_group(cut), _extract_cut_utt_id(cut)))
                if len(pool) >= eff_pool_size:
                    _emit_from_pool(flush_partial=False)
            if not stop_requested:
                _emit_from_pool(flush_partial=True)
            passes_completed += 1
            if pass_source_seen == 0:
                break
            consecutive_empty = consecutive_empty + 1 if kept_cuts == cuts_before else 0
            if consecutive_empty >= 2 or (consecutive_empty > 0 and len(pool) < min_turns):
                break

    final_info = tracker.finalize(kept_cuts=kept_cuts, kept_sec=kept_sec)
    return {
        "output_dir": output_dir,
        "kept_cuts": kept_cuts,
        "kept_hours": round(kept_sec / 3600.0, 4),
        "source_cuts_seen": source_cuts_seen,
        "evicted_pool_cuts": evicted_pool_cuts,
        "passes_completed": passes_completed,
        **final_info,
    }
