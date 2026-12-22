"""Coordinator for multi-process sharded GigaSpeech 2 Hugging Face -> Lhotse Shar export."""

import multiprocessing as mp
import os
import queue as queue_mod
from typing import Any, Dict, List, Optional, Set

from turboctc.data.lhotse import _require_lhotse
from turboctc.prepare.hf_gs2 import open_sharded_gs2_hf_stream, parse_hf_slice, shutdown_mp_workers
from turboctc.prepare.io import HFShardUploader, resolve_num_workers
from turboctc.prepare.lhotse.export_common import (
    apply_saved_export_stats,
    empty_export_stats,
    load_resume_state,
    resolve_export_state_paths,
    write_exported_cut,
)
from turboctc.prepare.lhotse.export_gs2_worker import _gs2_shar_worker
from turboctc.prepare.lhotse.shar import _SharUploadTracker, save_json_state
from turboctc.prepare.tsv import open_gs2_tsv_lookup


def _append_kept_ids(kept_ids_path: str, ids_to_write: List[str]) -> None:
    if ids_to_write:
        with open(kept_ids_path, "a", encoding="utf-8") as kf:
            kf.write("\n".join(ids_to_write) + "\n")
            kf.flush()


def export_gs2_hf_parallel_to_lhotse_shar(
    *,
    split: str = "train",
    output_dir: str,
    hf_slice_spec: Optional[str] = None,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = None,
    tokenizer_model_path: Optional[str] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    log_every: int = 500,
    uploader: Optional[HFShardUploader] = None,
    keep_cuts_local: bool = False,
    shard_offset: int = 0,
    num_workers: Optional[int] = None,
    resume: bool = False,
) -> Optional[Dict[str, Any]]:
    """Multi-process sharded HF streaming + FLAC encoding for GS2 (`pnc_mode='none'`)."""
    workers = resolve_num_workers(num_workers)
    if workers <= 1:
        return None

    state_path, kept_ids_path = resolve_export_state_paths(output_dir)
    saved_state: Optional[Dict[str, Any]] = None
    if resume:
        loaded = load_resume_state(state_path)
        if loaded is not None and int(loaded.get("seen", 0)) > 0:
            if loaded.get("mode") != "gs2_parallel":
                return None
            saved_state = loaded

    from lhotse.shar import SharWriter

    lhotse, _ = _require_lhotse()
    opened = open_sharded_gs2_hf_stream(split=split, num_workers=workers, hf_slice=parse_hf_slice(hf_slice_spec))
    if opened is None:
        return None
    sharded_datasets, tsv_filename, n_shards = opened
    effective_workers = len(sharded_datasets)

    os.makedirs(output_dir, exist_ok=True)
    with open_gs2_tsv_lookup(
        tsv_filename, temp_parent_dir=output_dir, num_workers=effective_workers, log_prefix="[Lhotse Shar Export]"
    ) as (tsv_map, tsv_sqlite_path):
        print(
            f"[Lhotse Shar Export] Parallel GS2 HF streaming across {effective_workers} CPU workers "
            f"({n_shards} dataset shards, max_hours={max_hours})...",
            flush=True,
        )

        max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
        stats = empty_export_stats(output_dir)
        kept_sec = 0.0
        eff_shard_offset = int(shard_offset)
        completed_shards: Set[str] = set()
        skip_utt_ids: Set[str] = set()

        if saved_state is not None:
            kept_sec, eff_shard_offset = apply_saved_export_stats(stats, saved_state, eff_shard_offset)
            if int(saved_state.get("effective_workers", 0)) == effective_workers:
                completed_shards = set(saved_state.get("completed_shards") or [])
            if os.path.exists(kept_ids_path):
                with open(kept_ids_path, "r", encoding="utf-8") as kf:
                    skip_utt_ids = {line.strip() for line in kf if line.strip()}
            print(
                f"[Lhotse Shar Export] Resuming parallel GS2 from seen={stats['seen']:,}, "
                f"kept={stats['kept_cuts']:,} ({kept_sec/3600.0:.2f}h), shard_offset={eff_shard_offset}, "
                f"completed_shards={len(completed_shards)}, skip_ids={len(skip_utt_ids):,}",
                flush=True,
            )

        closed_kept_cuts, closed_kept_sec = stats["kept_cuts"], kept_sec

        def _save_state(next_offset: int, saved_cuts: int, saved_sec: float) -> None:
            save_json_state(state_path, {
                "mode": "gs2_parallel", "effective_workers": effective_workers,
                "seen": stats["seen"], "kept_cuts": saved_cuts, "kept_sec": saved_sec,
                "next_shard_offset": next_offset, "dropped_duration": stats["dropped_duration"],
                "dropped_empty_text": stats["dropped_empty_text"], "dropped_ctc_length": stats["dropped_ctc_length"],
                "dropped_audio": stats["dropped_audio"], "completed_shards": sorted(completed_shards),
            })

        frozen_skip_ids = frozenset(skip_utt_ids) if skip_utt_ids else None
        mp_ctx = mp.get_context("spawn")
        result_queue = mp_ctx.Queue(maxsize=effective_workers * 8)
        stop_event = mp_ctx.Event()
        procs = []
        for wid, ds_shard in enumerate(sharded_datasets):
            worker_completed = frozenset(s for s in completed_shards if s.startswith(f"{wid}:")) if completed_shards else None
            p = mp_ctx.Process(
                target=_gs2_shar_worker,
                args=(
                    wid, ds_shard, split, tsv_map, tsv_sqlite_path, tokenizer_model_path,
                    filter_ctc_invalid, frame_rate_hz, max_ctc_length_ratio, min_duration_sec,
                    max_duration_sec, text_mode, numbers_to_words, result_queue, stop_event,
                    3, 2.0, frozen_skip_ids, worker_completed,
                ),
            )
            p.start()
            procs.append(p)

        done_workers = prev_closed_shards = 0
        pending_ids: List[str] = []
        pending_durs: List[float] = []
        try:
            with SharWriter(
                output_dir=output_dir, fields={"recording": audio_format},
                shard_size=shard_size, shard_offset=eff_shard_offset,
            ) as writer:
                tracker = _SharUploadTracker(
                    writer=writer, output_dir=output_dir, audio_format=audio_format,
                    uploader=uploader, keep_cuts_local=keep_cuts_local, shard_offset=eff_shard_offset,
                )
                while done_workers < effective_workers:
                    try:
                        msg = result_queue.get(timeout=1.0)
                    except queue_mod.Empty:
                        if not any(p.is_alive() for p in procs):
                            break
                        continue
                    kind = msg[0]
                    if kind == "kept":
                        utt_id, norm_text, raw_text, has_pnc, dur, audio_bytes, dataset_name = msg[1]
                        stats["seen"] += 1
                        if stats["kept_cuts"] > 0 and kept_sec + dur > max_sec:
                            stop_event.set()
                            break
                        if stats["kept_cuts"] == 0 and dur > max_sec:
                            stats["dropped_duration"] += 1
                            continue
                        kept_sec = write_exported_cut(
                            lhotse, writer, utt_id=utt_id, dur=dur, norm_text=norm_text, raw_text=raw_text,
                            dataset_name=dataset_name, has_pnc=has_pnc, audio_bytes=audio_bytes,
                            audio_format=audio_format, stats=stats, kept_sec=kept_sec, log_every=log_every,
                        )
                        pending_ids.append(utt_id)
                        pending_durs.append(dur)
                        tracker.enqueue_closed()
                        if len(tracker.cut_names) > prev_closed_shards:
                            prev_closed_shards = len(tracker.cut_names)
                            flushed_ids, flushed_durs = pending_ids[:-1], pending_durs[:-1]
                            pending_ids, pending_durs = pending_ids[-1:], pending_durs[-1:]
                            _append_kept_ids(kept_ids_path, flushed_ids)
                            closed_kept_cuts += len(flushed_ids)
                            closed_kept_sec += sum(flushed_durs)
                            _save_state(eff_shard_offset + prev_closed_shards, closed_kept_cuts, closed_kept_sec)
                    elif kind == "drops":
                        stats["seen"] += msg[2]
                        for dk, cnt in msg[1].items():
                            stats[dk] += cnt
                    elif kind == "shard_done":
                        completed_shards.add(str(msg[1]))
                    elif kind == "done":
                        done_workers += 1
                    elif kind == "error":
                        stop_event.set()
                        raise RuntimeError(msg[1])

            final_info = tracker.finalize(kept_cuts=stats["kept_cuts"], kept_sec=kept_sec)
            _append_kept_ids(kept_ids_path, pending_ids)
            _save_state(eff_shard_offset + len(tracker.cut_names), stats["kept_cuts"], kept_sec)
        finally:
            shutdown_mp_workers(procs, result_queue, stop_event)

        stats["kept_hours"] = round(kept_sec / 3600.0, 4)
        stats.update(final_info)
        return stats
