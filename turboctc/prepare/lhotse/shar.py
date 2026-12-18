"""Lhotse Shar export, cut/state helpers, WebDataset-to-Shar streaming, and HF Shar upload helpers."""

import io
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf

from turboctc.data.lhotse import _HF_SHAR_INDEX_FILENAME, _require_lhotse
from turboctc.data.streaming import open_tar_stream, resolve_shard_urls
from turboctc.prepare.io import HFShardUploader
from turboctc.preprocessing.audio import AUDIO_EXT_SET, array_to_16k_flac, decode_audio_to_float32_mono


def encode_waveform_bytes(wav: np.ndarray, sample_rate: int, audio_format: str) -> bytes:
    """Encode a 1D mono float32 waveform into FLAC or WAV bytes for Lhotse Shar writing."""
    fmt = audio_format.strip().lower()
    if fmt == "flac":
        return array_to_16k_flac(wav, sr=sample_rate, target_sr=sample_rate)
    buf = io.BytesIO()
    sf.write(buf, wav, sample_rate, format="WAV")
    return buf.getvalue()


def load_json_state(state_path: str, log_prefix: str = "[Lhotse]") -> Optional[Dict[str, Any]]:
    """Load a JSON checkpoint state file if it exists, returning `None` on missing/corrupt."""
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as sf_fh:
            return json.load(sf_fh)
    except Exception as exc:
        print(f"{log_prefix} Warning: failed to load {state_path}: {exc}", flush=True)
        return None


def save_json_state(state_path: str, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON checkpoint state file."""
    tmp_path = f"{state_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as sf_fh:
        json.dump(payload, sf_fh)
    os.replace(tmp_path, state_path)


def make_supervision(
    lhotse: Any,
    utt_id: str,
    dur: float,
    text: str,
    language: str = "id",
) -> Any:
    """Construct a standard single-channel Lhotse `SupervisionSegment`."""
    return lhotse.SupervisionSegment(
        id=utt_id,
        recording_id=utt_id,
        start=0.0,
        duration=dur,
        channel=0,
        language=language,
        text=text,
    )


def write_cut_bytes_to_shar(
    lhotse: Any,
    writer: Any,
    *,
    utt_id: str,
    dur: float,
    sup: Optional[Any] = None,
    supervisions: Optional[List[Any]] = None,
    custom: Dict[str, Any],
    audio_bytes: bytes,
    audio_format: str,
    sample_rate: int = 16000,
) -> None:
    """Write pre-encoded audio bytes directly to Shar tar+cuts without decode/re-encode."""
    sups = list(supervisions) if supervisions is not None else ([sup] if sup is not None else [])
    fmt = audio_format.strip().lower()
    if fmt == "flac" and "recording" in getattr(writer, "writers", {}):
        from lhotse.shar.utils import to_shar_placeholder
        from lhotse.utils import fastcopy

        rec_stub = lhotse.Recording(
            id=utt_id,
            sampling_rate=sample_rate,
            num_samples=max(1, int(round(dur * sample_rate))),
            duration=dur,
            sources=[lhotse.AudioSource(type="memory", channels=[0], source=b"")],
        )
        cut = lhotse.MonoCut(
            id=utt_id,
            start=0.0,
            duration=dur,
            channel=0,
            recording=rec_stub,
            supervisions=sups,
            custom=custom,
        )
        shar_rec = to_shar_placeholder(rec_stub, cut)
        cut = fastcopy(cut, start=0, recording=shar_rec)
        rec_meta_bytes = json.dumps(shar_rec.to_dict()).encode("utf-8")
        tar_w = writer.writers["recording"].tar_writer
        tar_w.write(f"{utt_id}.{fmt}", io.BytesIO(audio_bytes))
        tar_w.write(f"{utt_id}.json", io.BytesIO(rec_meta_bytes), count=False)
        writer.writers["cuts"].write(cut)
        return

    rec = lhotse.Recording.from_bytes(audio_bytes, recording_id=utt_id)
    cut = lhotse.MonoCut(
        id=utt_id,
        start=0.0,
        duration=dur,
        channel=0,
        recording=rec,
        supervisions=sups,
        custom=custom,
    )
    writer.write(cut)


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
    batch_commit: bool = False,
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    return HFShardUploader(
        repo_id=hf_repo,
        base_dir=output_dir,
        delete_after_upload=delete_after_upload,
        max_pending=max_pending_uploads,
        path_prefix=hf_path_prefix,
        batch_commit=batch_commit,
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
                        _, _, dur_dec = decode_audio_to_float32_mono(raw_audio)
                        rec = lhotse.Recording.from_bytes(raw_audio, recording_id=utt_id) if dur_dec > 0 else None
                        if rec is None:
                            continue

                    dur = float(meta.get("duration") or rec.duration)
                    if kept > 0 and kept_sec + dur > max_sec:
                        stop_requested = True
                        break

                    sup = make_supervision(
                        lhotse, utt_id, dur, str(meta.get("text") or "").strip()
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
