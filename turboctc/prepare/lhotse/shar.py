"""WebDataset-to-Shar conversion and re-exports of Lhotse Shar helpers."""

import os
from typing import Any, Dict, Optional

from turboctc.data.lhotse import _require_lhotse
from turboctc.data.streaming import resolve_shard_urls
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.shar_upload import _SharUploadTracker, _maybe_create_uploader
from turboctc.prepare.lhotse.shar_utils import (
    _write_shar_index_file,
    encode_waveform_bytes,
    export_lhotse_shar,
    load_json_state,
    make_supervision,
    save_json_state,
    write_cut_bytes_to_shar,
)
from turboctc.prepare.sources.common import iter_tar_shard_entries
from turboctc.preprocessing.audio import decode_audio_to_float32_mono

__all__ = [
    "_SharUploadTracker",
    "_maybe_create_uploader",
    "_write_shar_index_file",
    "convert_tar_shards_to_lhotse_shar",
    "encode_waveform_bytes",
    "export_lhotse_shar",
    "load_json_state",
    "make_supervision",
    "save_json_state",
    "write_cut_bytes_to_shar",
]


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
        output_dir=output_dir, fields={"recording": audio_format},
        shard_size=shard_size, shard_offset=shard_offset,
    ) as writer:
        tracker = _SharUploadTracker(
            writer=writer, output_dir=output_dir, audio_format=audio_format,
            uploader=uploader, keep_cuts_local=keep_cuts_local, shard_offset=shard_offset,
        )
        for shard_uri in shards:
            if stop_requested:
                break
            for stem, _audio_ext, raw_audio, meta in iter_tar_shard_entries(shard_uri):
                utt_id = str(meta.get("id") or os.path.basename(stem))
                try:
                    rec = lhotse.Recording.from_bytes(raw_audio, recording_id=utt_id)
                except Exception:
                    _, _, dur_dec = decode_audio_to_float32_mono(raw_audio)
                    rec = lhotse.Recording.from_bytes(raw_audio, recording_id=utt_id) if dur_dec > 0 else None
                    if rec is None:
                        continue

                dur = float(meta.get("duration") or rec.duration)
                if kept > 0 and kept_sec + dur > max_sec:
                    stop_requested = True
                    break

                sup = make_supervision(lhotse, utt_id, dur, str(meta.get("text") or "").strip())
                custom: Dict[str, Any] = {"dataset": str(meta.get("dataset") or "gigaspeech2_id")}
                if meta.get("token_ids") is not None:
                    custom["token_ids"] = [int(t) for t in meta["token_ids"]]

                writer.write(
                    lhotse.MonoCut(
                        id=utt_id, start=0.0, duration=dur, channel=0,
                        recording=rec, supervisions=[sup], custom=custom,
                    )
                )
                kept += 1
                kept_sec += dur
                tracker.enqueue_closed()
                if max_samples is not None and kept >= max_samples:
                    stop_requested = True
                    break

    final_info = tracker.finalize(kept_cuts=kept, kept_sec=kept_sec)
    return {"output_dir": output_dir, "kept_cuts": kept, "kept_hours": round(kept_sec / 3600.0, 4), **final_info}
