"""Turn-grouping pool helpers for offline multi-turn Shar augmentation."""

import random
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from turboctc.augmentation.multi_turn import MultiTurnTurn
from turboctc.data.lhotse import _extract_cut_text, _extract_cut_utt_id


def resolve_source_group(cut: Any) -> str:
    """Infer a speaker/recording grouping key for a Lhotse Cut."""
    for sup in (getattr(cut, "supervisions", None) or []):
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


def cut_to_turn(cut: Any, target_sr: int) -> Optional[MultiTurnTurn]:
    """Decode a Lhotse Cut waveform + metadata into a `MultiTurnTurn`."""
    try:
        arr = cut.load_audio()
    except Exception:
        return None
    if arr is None:
        return None
    arr_np = np.asarray(arr, dtype=np.float32)
    if arr_np.ndim > 1:
        axis = 0 if arr_np.shape[0] <= 8 and arr_np.shape[0] < arr_np.shape[-1] else -1
        arr_np = arr_np.mean(axis=axis)
    if arr_np.size == 0:
        return None

    custom = getattr(cut, "custom", None) or {}
    dataset = str(custom.get("dataset") or "") if isinstance(custom, dict) else ""
    return MultiTurnTurn(
        waveform=arr_np,
        text=_extract_cut_text(cut),
        sample_rate=int(getattr(cut, "sampling_rate", target_sr) or target_sr),
        source_group=resolve_source_group(cut),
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
    buckets: Tuple[List[int], List[int], List[int], List[int]] = ([], [], [], [])
    for idx, (cut, group, uid) in enumerate(pool):
        if float(getattr(cut, "duration", 0.0) or 0.0) > remaining_budget_sec:
            continue
        priority = (0 if group != prev_group else 2) + (0 if uid not in used_ids else 1)
        buckets[priority].append(idx)
    return next((rng.choice(b) for b in buckets if b), None)


def pop_turn_group(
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

    for start_idx in rng.sample(range(len(pool)), k=min(len(pool), max(1, max_start_attempts))):
        target_turns = rng.randint(min_turns, max_turns)
        first_cut, first_group, first_uid = pool.pop(start_idx)
        first_dur = float(getattr(first_cut, "duration", 0.0) or 0.0)
        if first_dur > max_duration_sec:
            continue

        chosen: List[Tuple[Any, str, str]] = [(first_cut, first_group, first_uid)]
        est_dur, prev_group, used_ids = first_dur, first_group, {first_uid}
        while len(chosen) < target_turns and pool:
            remaining = max_duration_sec - est_dur - gap_max_sec
            if remaining <= 0.0:
                break
            cand_idx = _pick_candidate_index(
                pool, prev_group=prev_group, used_ids=used_ids, remaining_budget_sec=remaining, rng=rng
            )
            if cand_idx is None:
                break
            cand = pool.pop(cand_idx)
            chosen.append(cand)
            est_dur += gap_max_sec + float(getattr(cand[0], "duration", 0.0) or 0.0)
            prev_group = cand[1]
            used_ids.add(cand[2])

        if len(chosen) >= min_turns and est_dur >= min_duration_sec:
            return [entry[0] for entry in chosen]
        pool.extend(chosen)

    return None
