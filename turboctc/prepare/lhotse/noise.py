"""Offline Lhotse Shar-to-Shar basic speech + MUSAN noise augmentation pipeline."""

import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
import torch

from turboctc.augmentation.waveform import add_background_noise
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
from turboctc.prepare.stage3_dataset import (
    MUSAN_OPENSLR_URL,
    download_and_extract_archive,
    scan_audio_directory,
    scan_musan_directory,
)
from turboctc.preprocessing.audio import (
    load_audio_bank,
    load_audio_mono,
    resample_audio_array_mono,
    resample_waveform,
)
from turboctc.preprocessing.text import normalize_text_for_mode


class _NoiseSampler:
    """Bounded-memory sampler over packed `.pt` noise tensors or `(path, tag)` audio files."""

    def __init__(
        self,
        *,
        tensors: Sequence[torch.Tensor] = (),
        file_items: Sequence[Tuple[str, str]] = (),
        sample_rate: int = 16000,
    ) -> None:
        self.tensors = list(tensors)
        self.file_items = list(file_items)
        self.sample_rate = int(sample_rate)
        if not self.tensors and not self.file_items:
            raise ValueError("Noise sampler requires at least one valid noise/music clip.")

    def _read_random_window(self, path: str, target_sec: float, rng: random.Random) -> Optional[torch.Tensor]:
        win_sec = max(float(target_sec) + 0.5, 4.0)
        try:
            with sf.SoundFile(path) as fh:
                sr = int(fh.samplerate)
                total_frames = int(len(fh))
                if sr <= 0 or total_frames <= 0:
                    return None
                win_frames = min(total_frames, max(1, int(round(win_sec * sr))))
                if total_frames > win_frames:
                    fh.seek(rng.randint(0, total_frames - win_frames))
                arr = fh.read(win_frames, dtype="float32", always_2d=False)
            mono = resample_audio_array_mono(arr, sr, target_sr=self.sample_rate)
            if mono.size == 0:
                return None
            return torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
        except Exception:
            try:
                wav = load_audio_mono(path, target_sr=self.sample_rate)
                return wav if wav.numel() > 0 else None
            except Exception:
                return None

    def sample(self, target_sec: float, rng: random.Random) -> Tuple[torch.Tensor, str]:
        use_tensor = bool(self.tensors) and (not self.file_items or rng.random() < 0.5)
        if use_tensor:
            clip = self.tensors[rng.randrange(len(self.tensors))]
            return clip, "noise_bank"

        attempts = min(len(self.file_items), 8)
        for _ in range(attempts):
            path, tag = self.file_items[rng.randrange(len(self.file_items))]
            clip = self._read_random_window(path, target_sec=target_sec, rng=rng)
            if clip is not None and clip.numel() > 0 and float(clip.pow(2).mean().item()) > 1e-10:
                return clip, tag
        raise RuntimeError("Failed to decode any usable noise clip from the supplied noise source.")


def _load_jsonl_noise_items(jsonl_path: str) -> List[Tuple[str, str]]:
    base_dir = os.path.dirname(os.path.abspath(jsonl_path))
    items: List[Tuple[str, str]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            apath = str(obj.get("audio_path") or "").strip()
            if not apath:
                continue
            if not os.path.isabs(apath) and not os.path.exists(apath):
                cand = os.path.join(base_dir, apath)
                if os.path.exists(cand):
                    apath = cand
            if os.path.exists(apath):
                items.append((apath, str(obj.get("source") or "noise_bank")))
    return items


def _build_noise_sampler(
    *,
    musan_dir: Optional[str],
    musan_subsets: Sequence[str],
    download_musan: bool,
    download_dir: Optional[str],
    noise_bank: Optional[str],
    output_dir: str,
    sample_rate: int,
) -> _NoiseSampler:
    if not musan_dir and not download_musan and not noise_bank:
        raise ValueError("Provide at least one noise source: `musan_dir`, `download_musan=True`, or `noise_bank`.")

    resolved_musan_dir = musan_dir
    if download_musan and not resolved_musan_dir:
        dl_root = download_dir or os.path.join(output_dir, ".musan_download")
        resolved_musan_dir = download_and_extract_archive(
            MUSAN_OPENSLR_URL,
            dl_root,
            archive_name="musan.tar.gz",
            keep_archive=False,
        )

    tensors: List[torch.Tensor] = []
    file_items: List[Tuple[str, str]] = []

    if resolved_musan_dir:
        file_items.extend(scan_musan_directory(resolved_musan_dir, subsets=musan_subsets))

    if noise_bank:
        if not os.path.exists(noise_bank):
            raise FileNotFoundError(f"Noise bank path not found: {noise_bank}")
        lower = noise_bank.lower()
        if os.path.isfile(noise_bank) and lower.endswith((".pt", ".pth")):
            tensors.extend(load_audio_bank(noise_bank, target_sr=sample_rate))
        elif os.path.isfile(noise_bank) and lower.endswith(".jsonl"):
            file_items.extend(_load_jsonl_noise_items(noise_bank))
        elif os.path.isdir(noise_bank):
            file_items.extend(scan_audio_directory(noise_bank, "custom_noise"))
        elif os.path.isfile(noise_bank):
            file_items.append((noise_bank, "custom_noise"))

    return _NoiseSampler(tensors=tensors, file_items=file_items, sample_rate=sample_rate)


def _format_noise_utt_id(id_prefix: str, shard_offset: int, pass_idx: int, kept_cuts: int) -> str:
    if shard_offset > 0:
        return f"{id_prefix}_o{int(shard_offset):04d}_{pass_idx:03d}_{kept_cuts:08d}"
    return f"{id_prefix}_{pass_idx:03d}_{kept_cuts:08d}"


def augment_shar_noise(
    shar_dir: str,
    output_dir: str,
    *,
    musan_dir: Optional[str] = None,
    musan_subsets: Sequence[str] = ("noise", "music"),
    download_musan: bool = False,
    download_dir: Optional[str] = None,
    noise_bank: Optional[str] = None,
    audio_format: str = "flac",
    shard_size: Optional[int] = 1000,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    snr_range: Tuple[float, float] = (0.0, 20.0),
    peak_limit: float = 0.99,
    id_prefix: str = "ns",
    sample_rate: int = 16000,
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
    """Read existing basic Lhotse Shar shards, mix MUSAN noise/music, and write new Shar shards."""
    clean_prefix = str(id_prefix or "").strip()
    if not clean_prefix:
        raise ValueError("`id_prefix` must be a non-empty string.")
    if min_duration_sec < 0.0 or max_duration_sec < min_duration_sec:
        raise ValueError(
            f"Expected 0 <= min_duration_sec <= max_duration_sec, got ({min_duration_sec}, {max_duration_sec})."
        )
    snr_min, snr_max = float(snr_range[0]), float(snr_range[1])
    if snr_min > snr_max:
        raise ValueError(f"Expected snr_range[0] <= snr_range[1], got {snr_range!r}.")
    if not (0.0 < peak_limit <= 1.0):
        raise ValueError(f"peak_limit must be in (0, 1], got {peak_limit}.")
    if max_hours is not None and max_hours <= 0.0:
        raise ValueError(f"max_hours must be > 0 when set, got {max_hours}.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be > 0 when set, got {max_samples}.")

    noise_sampler = _build_noise_sampler(
        musan_dir=musan_dir,
        musan_subsets=musan_subsets,
        download_musan=download_musan,
        download_dir=download_dir,
        noise_bank=noise_bank,
        output_dir=output_dir,
        sample_rate=sample_rate,
    )

    lhotse, _ = _require_lhotse()
    from lhotse.shar import SharWriter

    os.makedirs(output_dir, exist_ok=True)
    eff_repeat = bool(max_hours is not None or max_samples is not None) if repeat_source is None else bool(repeat_source)
    eff_max_passes = max(1, int(max_source_passes)) if eff_repeat else 1
    max_sec = float(max_hours) * 3600.0 if max_hours is not None else float("inf")

    rng = random.Random(int(seed))
    kept_cuts = 0
    kept_sec = 0.0
    source_cuts_seen = 0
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
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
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

                norm_text = normalize_text_for_mode(
                    _extract_cut_text(cut),
                    text_mode=text_mode,
                    numbers_to_words=numbers_to_words,
                )
                if not norm_text:
                    continue

                try:
                    raw_arr = cut.load_audio()
                except Exception:
                    continue
                if raw_arr is None:
                    continue

                cut_sr = int(getattr(cut, "sampling_rate", sample_rate) or sample_rate)
                wav_t = resample_waveform(torch.from_numpy(np.asarray(raw_arr, dtype=np.float32)), cut_sr, sample_rate)
                if wav_t.numel() == 0:
                    continue

                dur = float(wav_t.numel() / float(sample_rate))
                if dur < min_duration_sec or dur > max_duration_sec:
                    continue
                if kept_cuts > 0 and kept_sec + dur > max_sec:
                    stop_requested = True
                    break
                if kept_cuts == 0 and dur > max_sec:
                    continue

                noise_clip, noise_tag = noise_sampler.sample(target_sec=dur, rng=rng)
                snr_db = rng.uniform(snr_min, snr_max)
                mixed_t = add_background_noise(wav_t, noise=noise_clip, snr_range=(snr_db, snr_db))
                peak = float(mixed_t.abs().max().item()) if mixed_t.numel() > 0 else 0.0
                if peak > peak_limit and peak > 0.0:
                    mixed_t = mixed_t * (peak_limit / peak)
                mixed_np = np.ascontiguousarray(mixed_t.detach().cpu().numpy(), dtype=np.float32)

                utt_id = _format_noise_utt_id(clean_prefix, shard_offset, passes_completed, kept_cuts)
                audio_bytes = encode_waveform_bytes(mixed_np, sample_rate=sample_rate, audio_format=audio_format)

                src_custom = getattr(cut, "custom", None) or {}
                src_dataset = str(src_custom.get("dataset") or "basic") if isinstance(src_custom, dict) else "basic"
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
                    "dataset": "musan_augmented",
                    "source_dataset": src_dataset,
                    "source_id": _extract_cut_utt_id(cut),
                    "noise_source": noise_tag,
                    "snr_db": round(snr_db, 2),
                }
                _write_cut_bytes_to_shar(
                    lhotse,
                    writer,
                    utt_id=utt_id,
                    dur=dur,
                    sup=sup,
                    custom=custom,
                    audio_bytes=audio_bytes,
                    audio_format=audio_format,
                    sample_rate=sample_rate,
                )
                kept_cuts += 1
                kept_sec += dur
                tracker.enqueue_closed()
                if log_every > 0 and kept_cuts % log_every == 0:
                    print(
                        f"[Lhotse Noise Augment] kept={kept_cuts:,} ({kept_sec / 3600.0:.2f}h) "
                        f"source_seen={source_cuts_seen:,} pass={passes_completed + 1}",
                        flush=True,
                    )
                if max_samples is not None and kept_cuts >= max_samples:
                    stop_requested = True
                    break

            passes_completed += 1
            if pass_source_seen == 0 or kept_cuts == cuts_before_pass:
                break

    final_info = tracker.finalize(kept_cuts=kept_cuts, kept_sec=kept_sec)
    return {
        "output_dir": output_dir,
        "kept_cuts": kept_cuts,
        "kept_hours": round(kept_sec / 3600.0, 4),
        "source_cuts_seen": source_cuts_seen,
        "passes_completed": passes_completed,
        **final_info,
    }
