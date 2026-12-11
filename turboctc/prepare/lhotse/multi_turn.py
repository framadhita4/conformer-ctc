"""Offline Lhotse Shar-to-Shar multi-turn speech augmentation pipeline."""

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from turboctc.augmentation.multi_turn import MultiTurnTurn, compose_multi_turn_speech
from turboctc.data.lhotse import (
    _extract_cut_text,
    _extract_cut_utt_id,
    _require_lhotse,
    filter_cuts_for_ctc,
    load_lhotse_cuts,
)
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.export_hf import _write_cut_bytes_to_shar
from turboctc.prepare.lhotse.shar import _SharUploadTracker, encode_waveform_bytes


def _resolve_source_group(cut: Any) -> str:
    """Infer a speaker/recording grouping key for a Lhotse Cut."""
    sups = getattr(cut, "supervisions", None) or []
    for sup in sups:
        speaker = getattr(sup, "speaker", None)
        if speaker:
            return f"spk:{speaker}"

    custom = getattr(cut, "custom", None) or {}
    dataset = str(custom.get("dataset") or "unknown") if isinstance(custom, dict) else "unknown"
    utt_id = str(getattr(cut, "recording_id", None) or _extract_cut_utt_id(cut) or "")
    prefix = utt_id
    if "-" in utt_id:
        prefix = utt_id.rsplit("-", 1)[0]
    elif "_" in utt_id:
        head, tail = utt_id.rsplit("_", 1)
        if tail.isdigit():
            prefix = head
    return f"{dataset}:{prefix}"


def _cut_to_turn(cut: Any, target_sr: int) -> Optional[MultiTurnTurn]:
    """Decode a Lhotse Cut waveform + metadata into a `MultiTurnTurn`."""
    try:
        arr = cut.load_audio()
    except Exception:
        return None
    if arr is None:
        return None
    arr_np = np.asarray(arr, dtype=np.float32)
    if arr_np.ndim > 1:
        arr_np = arr_np.mean(axis=0) if arr_np.shape[0] <= 8 and arr_np.shape[0] < arr_np.shape[-1] else arr_np.mean(axis=-1)
    if arr_np.size == 0:
        return None

    custom = getattr(cut, "custom", None) or {}
    dataset = str(custom.get("dataset") or "") if isinstance(custom, dict) else ""
    return MultiTurnTurn(
        waveform=arr_np,
        text=_extract_cut_text(cut),
        sample_rate=int(getattr(cut, "sampling_rate", target_sr) or target_sr),
        source_group=_resolve_source_group(cut),
        dataset=dataset or None,
        utt_id=_extract_cut_utt_id(cut) or None,
    )


def _pick_candidate_index(
    pool: Sequence[Tuple[Any, str, str]],
    *,
    prev_group: str,
    used_ids: set,
    remaining_budget_sec: float,
    rng: random.Random,
) -> Optional[int]:
    """Choose next cut index from `pool`, preferring distinct source groups and unseen utt IDs."""
    p1: List[int] = []
    p2: List[int] = []
    p3: List[int] = []
    p4: List[int] = []

    for idx, (cut, group, uid) in enumerate(pool):
        dur = float(getattr(cut, "duration", 0.0) or 0.0)
        if dur > remaining_budget_sec:
            continue
        diff_group = group != prev_group
        unseen_uid = uid not in used_ids
        if diff_group and unseen_uid:
            p1.append(idx)
        elif diff_group:
            p2.append(idx)
        elif unseen_uid:
            p3.append(idx)
        else:
            p4.append(idx)

    for bucket in (p1, p2, p3, p4):
        if bucket:
            return rng.choice(bucket)
    return None


def _pop_turn_group(
    pool: List[Tuple[Any, str, str]],
    *,
    min_turns: int,
    max_turns: int,
    min_duration_sec: float,
    max_duration_sec: float,
    gap_max_sec: float,
    rng: random.Random,
    max_start_attempts: int = 8,
) -> Optional[List[Any]]:
    """Pop a compatible sequence of cuts from `pool` for one multi-turn recording."""
    if len(pool) < min_turns:
        return None

    candidate_starts = rng.sample(range(len(pool)), k=min(len(pool), max(1, max_start_attempts)))
    for start_idx in candidate_starts:
        target_turns = rng.randint(min_turns, max_turns)
        first_cut, first_group, first_uid = pool.pop(start_idx)
        first_dur = float(getattr(first_cut, "duration", 0.0) or 0.0)
        if first_dur > max_duration_sec:
            continue

        chosen_entries: List[Tuple[Any, str, str]] = [(first_cut, first_group, first_uid)]
        est_dur = first_dur
        prev_group = first_group
        used_ids = {first_uid}

        while len(chosen_entries) < target_turns and pool:
            remaining = max_duration_sec - est_dur - gap_max_sec
            if remaining <= 0.0:
                break
            cand_idx = _pick_candidate_index(
                pool,
                prev_group=prev_group,
                used_ids=used_ids,
                remaining_budget_sec=remaining,
                rng=rng,
            )
            if cand_idx is None:
                break
            cand_cut, cand_group, cand_uid = pool.pop(cand_idx)
            chosen_entries.append((cand_cut, cand_group, cand_uid))
            est_dur += gap_max_sec + float(getattr(cand_cut, "duration", 0.0) or 0.0)
            prev_group = cand_group
            used_ids.add(cand_uid)

        if len(chosen_entries) >= min_turns and est_dur >= min_duration_sec:
            return [entry[0] for entry in chosen_entries]

        pool.extend(chosen_entries)

    return None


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
            f"Expected 0 < min_turn_duration_sec <= max_turn_duration_sec, "
            f"got ({min_turn_duration_sec}, {max_turn_duration_sec})."
        )
    if min_duration_sec < 0.0 or max_duration_sec < min_duration_sec:
        raise ValueError(
            f"Expected 0 <= min_duration_sec <= max_duration_sec, got ({min_duration_sec}, {max_duration_sec})."
        )
    if max_hours is not None and max_hours <= 0.0:
        raise ValueError(f"max_hours must be > 0 when set, got {max_hours}.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be > 0 when set, got {max_samples}.")

    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    os.makedirs(output_dir, exist_ok=True)
    eff_max_turn_dur = min(float(max_turn_duration_sec), float(max_duration_sec))
    eff_pool_size = max(int(pool_size), max_turns * 4, 16)
    eff_repeat = bool(max_hours is not None or max_samples is not None) if repeat_source is None else bool(repeat_source)
    eff_max_passes = max(1, int(max_source_passes)) if eff_repeat else 1
    max_sec = float(max_hours) * 3600.0 if max_hours is not None else float("inf")

    rng = random.Random(int(seed))
    pool: List[Tuple[Any, str, str]] = []
    kept_cuts = 0
    kept_sec = 0.0
    source_cuts_seen = 0
    evicted_pool_cuts = 0
    passes_completed = 0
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

        def _emit_from_pool(flush_partial: bool = False) -> bool:
            nonlocal kept_cuts, kept_sec, evicted_pool_cuts, stop_requested
            emitted_any = False
            min_pool_needed = min_turns if flush_partial else eff_pool_size
            while not stop_requested and len(pool) >= min_pool_needed:
                group_cuts = _pop_turn_group(
                    pool,
                    min_turns=min_turns,
                    max_turns=max_turns,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    gap_max_sec=float(gap_sec_range[1]),
                    rng=rng,
                )
                if group_cuts is None:
                    if not flush_partial:
                        while len(pool) >= eff_pool_size:
                            pool.pop(0)
                            evicted_pool_cuts += 1
                    break

                turns = [t for c in group_cuts if (t := _cut_to_turn(c, target_sr=sample_rate)) is not None]
                if len(turns) < min_turns:
                    continue

                try:
                    mixed = compose_multi_turn_speech(
                        turns,
                        sample_rate=sample_rate,
                        gap_sec_range=gap_sec_range,
                        fade_sec=fade_sec,
                        normalize_rms=normalize_rms,
                        target_rms=target_rms,
                        max_gain_db=max_gain_db,
                        text_mode=text_mode,
                        numbers_to_words=numbers_to_words,
                        rng=rng,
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
                sups = [
                    lhotse.SupervisionSegment(
                        id=f"{utt_id}_t{idx:02d}",
                        recording_id=utt_id,
                        start=round(seg.start, 6),
                        duration=round(seg.duration, 6),
                        channel=0,
                        language="id",
                        text=seg.text,
                    )
                    for idx, seg in enumerate(mixed.segments)
                ]
                custom: Dict[str, Any] = {
                    "dataset": "multi_turn",
                    "num_turns": len(mixed.segments),
                    "source_datasets": sorted({s.dataset for s in mixed.segments if s.dataset}),
                    "turns": [
                        {
                            "start": round(s.start, 4),
                            "duration": round(s.duration, 4),
                            "source_group": s.source_group,
                            "dataset": s.dataset,
                            "utt_id": s.utt_id,
                        }
                        for s in mixed.segments
                    ],
                }
                _write_cut_bytes_to_shar(
                    lhotse,
                    writer,
                    utt_id=utt_id,
                    dur=dur,
                    supervisions=sups,
                    custom=custom,
                    audio_bytes=audio_bytes,
                    audio_format=audio_format,
                    sample_rate=sample_rate,
                )
                kept_cuts += 1
                kept_sec += dur
                emitted_any = True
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
            return emitted_any

        consecutive_empty_passes = 0
        for pass_idx in range(eff_max_passes):
            if stop_requested:
                break
            pass_seed = int(seed) + pass_idx
            cuts = load_lhotse_cuts(
                shar_dir=shar_dir,
                split_for_dataloading=False,
                shuffle_shards=shuffle_shards,
                stateful_shuffle=True,
                seed=pass_seed,
                balance_alpha=balance_alpha,
                corpus_weights=corpus_weights,
                balance_corpora=True,
            )
            filtered = filter_cuts_for_ctc(
                cuts,
                min_duration_sec=min_turn_duration_sec,
                max_duration_sec=eff_max_turn_dur,
                tokenizer=tokenizer,
                filter_ctc_invalid=filter_ctc_invalid,
                frame_rate_hz=frame_rate_hz,
                max_ctc_length_ratio=max_ctc_length_ratio,
                text_mode=text_mode,
                numbers_to_words=numbers_to_words,
            )

            pass_source_seen = 0
            cuts_before_pass = kept_cuts
            for cut in filtered:
                if stop_requested:
                    break
                pass_source_seen += 1
                source_cuts_seen += 1
                pool.append((cut, _resolve_source_group(cut), _extract_cut_utt_id(cut)))
                if len(pool) >= eff_pool_size:
                    _emit_from_pool(flush_partial=False)

            if not stop_requested:
                _emit_from_pool(flush_partial=True)

            passes_completed += 1
            if pass_source_seen == 0:
                break
            if kept_cuts == cuts_before_pass:
                consecutive_empty_passes += 1
                if len(pool) < min_turns or consecutive_empty_passes >= 2:
                    break
            else:
                consecutive_empty_passes = 0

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
