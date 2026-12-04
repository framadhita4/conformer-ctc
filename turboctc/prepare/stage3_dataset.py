"""Prepare Stage 3 multi-condition robust fine-tuning datasets & distortion banks."""

import argparse
import json
import os
import random
import tarfile
import urllib.request
import zipfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from turboctc.augmentation.waveform import RobustDistortionPipeline
from turboctc.prepare.io import HFShardUploader, TarAndManifestWriter, prepare_single_sample
from turboctc.prepare.sources import (
    export_interleaved_speech_sources,
    is_stage2_text_clean,
    iter_common_voice_hf,
    iter_common_voice_tsv,
    iter_gigaspeech2_manifest,
    iter_gigaspeech2_shards,
)
from turboctc.preprocessing.audio import (
    AUDIO_EXTENSIONS,
    array_to_16k_flac,
    decode_audio_to_float32_mono,
    load_audio_bank,
    resample_audio_array_mono,
)
from turboctc.preprocessing.text import IndonesianBPETokenizer

MUSAN_OPENSLR_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
SLR28_RIR_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"


def _safe_extract_tar(tar_path: str, dest_dir: str) -> None:
    dest_abs = os.path.abspath(dest_dir)
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            target = os.path.abspath(os.path.join(dest_abs, member.name))
            if os.path.commonpath([dest_abs, target]) != dest_abs:
                raise ValueError(f"Unsafe path in tar archive: {member.name}")
        tf.extractall(dest_abs)


def _safe_extract_zip(zip_path: str, dest_dir: str) -> None:
    dest_abs = os.path.abspath(dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = os.path.abspath(os.path.join(dest_abs, member.filename))
            if os.path.commonpath([dest_abs, target]) != dest_abs:
                raise ValueError(f"Unsafe path in zip archive: {member.filename}")
        zf.extractall(dest_abs)


def download_and_extract_archive(
    url: str,
    dest_dir: str,
    archive_name: Optional[str] = None,
    keep_archive: bool = False,
) -> str:
    """Download a `.tar.gz` or `.zip` dataset archive and safely extract it into `dest_dir`."""
    os.makedirs(dest_dir, exist_ok=True)
    fname = archive_name or os.path.basename(url.split("?", 1)[0])
    archive_path = os.path.join(dest_dir, fname)
    if not os.path.exists(archive_path):
        print(f"[Stage 3 Prep] Downloading {url} -> {archive_path} ...", flush=True)
        urllib.request.urlretrieve(url, archive_path)

    print(f"[Stage 3 Prep] Extracting {archive_path} -> {dest_dir} ...", flush=True)
    lower = archive_path.lower()
    if lower.endswith(".zip"):
        _safe_extract_zip(archive_path, dest_dir)
    elif lower.endswith((".tar.gz", ".tgz", ".tar")):
        _safe_extract_tar(archive_path, dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    if not keep_archive and os.path.exists(archive_path):
        os.remove(archive_path)
    return dest_dir


def scan_audio_directory(directory: str, source_tag: str) -> List[Tuple[str, str]]:
    """Recursively collect sorted `(audio_path, source_tag)` pairs from `directory`."""
    if not os.path.exists(directory):
        raise FileNotFoundError(f"Audio directory not found: {directory}")
    found: List[Tuple[str, str]] = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.lower().endswith(AUDIO_EXTENSIONS):
                found.append((os.path.join(root, fname), source_tag))
    found.sort(key=lambda item: item[0])
    return found


def scan_musan_directory(
    musan_dir: str,
    subsets: Sequence[str] = ("noise",),
) -> List[Tuple[str, str]]:
    """Scan a MUSAN root directory (or subset directory) for noise/music/speech clips."""
    if not os.path.exists(musan_dir):
        raise FileNotFoundError(f"MUSAN directory not found: {musan_dir}")

    candidate_root = musan_dir
    nested = os.path.join(musan_dir, "musan")
    if os.path.isdir(nested) and any(os.path.isdir(os.path.join(nested, s)) for s in subsets):
        candidate_root = nested

    results: List[Tuple[str, str]] = []
    matched_subset = False
    for subset in subsets:
        sub_dir = os.path.join(candidate_root, subset)
        if os.path.isdir(sub_dir):
            matched_subset = True
            results.extend(scan_audio_directory(sub_dir, f"musan_{subset}"))

    if not matched_subset:
        results.extend(scan_audio_directory(candidate_root, "musan"))
    return results


def scan_slr28_directory(
    rir_dir: str,
    include_pointsource_noise: bool = True,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Scan OpenSLR SLR28 (`RIRS_NOISES`) or a generic RIR folder, returning `(rir_items, noise_items)`."""
    if not os.path.exists(rir_dir):
        raise FileNotFoundError(f"RIR directory not found: {rir_dir}")

    candidate_root = rir_dir
    nested = os.path.join(rir_dir, "RIRS_NOISES")
    if os.path.isdir(nested):
        candidate_root = nested

    rir_items: List[Tuple[str, str]] = []
    noise_items: List[Tuple[str, str]] = []

    sim_dir = os.path.join(candidate_root, "simulated_rirs")
    real_dir = os.path.join(candidate_root, "real_rirs_isotropic_noises")
    pts_dir = os.path.join(candidate_root, "pointsource_noises")

    has_slr28_layout = any(os.path.isdir(d) for d in (sim_dir, real_dir, pts_dir))
    if not has_slr28_layout:
        return scan_audio_directory(candidate_root, "custom_rir"), []

    if os.path.isdir(sim_dir):
        rir_items.extend(scan_audio_directory(sim_dir, "slr28_simulated_rir"))

    if os.path.isdir(real_dir):
        for path, _ in scan_audio_directory(real_dir, "slr28_real"):
            stem_lower = os.path.splitext(os.path.basename(path))[0].lower()
            if "noise" in stem_lower and "rir" not in stem_lower:
                if include_pointsource_noise:
                    noise_items.append((path, "slr28_isotropic_noise"))
            else:
                rir_items.append((path, "slr28_real_rir"))

    if include_pointsource_noise and os.path.isdir(pts_dir):
        noise_items.extend(scan_audio_directory(pts_dir, "slr28_pointsource_noise"))

    return rir_items, noise_items


def _pack_int16_clip(arr: np.ndarray) -> torch.Tensor:
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1.0:
        arr = arr / peak
    scaled = np.clip(np.round(arr * 32767.0), -32768.0, 32767.0).astype(np.int16)
    return torch.from_numpy(scaled)


def _trim_rir_tail(arr: np.ndarray, min_samples: int, db_threshold: float = -60.0) -> np.ndarray:
    if arr.size <= min_samples:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak <= 0.0:
        return arr[:min_samples]
    thresh = peak * (10.0 ** (db_threshold / 20.0))
    above = np.flatnonzero(np.abs(arr) >= thresh)
    if above.size == 0:
        return arr[:min_samples]
    end_idx = max(min_samples, int(above[-1]) + 1)
    return arr[:end_idx]


def prepare_noise_and_rir_banks(
    output_dir: str,
    noise_items: Sequence[Tuple[str, str]] = (),
    rir_items: Sequence[Tuple[str, str]] = (),
    sample_rate: int = 16000,
    min_noise_sec: float = 0.5,
    max_noise_clip_sec: float = 30.0,
    max_chunks_per_noise_file: int = 4,
    min_noise_rms: float = 1e-4,
    max_noise_clips: Optional[int] = None,
    max_noise_hours: Optional[float] = None,
    min_rir_sec: float = 0.02,
    max_rir_sec: float = 2.0,
    min_rir_peak: float = 1e-5,
    max_rir_clips: Optional[int] = None,
    write_audio_files: bool = True,
    write_pt_banks: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Normalize, filter, chunk, and export Stage 3 noise & RIR banks."""
    if not noise_items and not rir_items:
        raise ValueError("Provide at least one noise or RIR source.")

    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    noise_list = list(noise_items)
    rir_list = list(rir_items)
    if max_noise_clips is not None or max_noise_hours is not None:
        rng.shuffle(noise_list)
    if max_rir_clips is not None:
        rng.shuffle(rir_list)

    stats: Dict[str, Any] = {
        "sample_rate": sample_rate,
        "noise_files_seen": 0,
        "noise_clips_kept": 0,
        "noise_hours": 0.0,
        "noise_dropped": 0,
        "rir_files_seen": 0,
        "rir_clips_kept": 0,
        "rir_dropped": 0,
    }

    if noise_list:
        noise_dir = os.path.join(output_dir, "noise_clips")
        if write_audio_files:
            os.makedirs(noise_dir, exist_ok=True)
        noise_manifest_path = os.path.join(output_dir, "noise_manifest.jsonl")
        noise_tensors: List[torch.Tensor] = []
        noise_sources: List[str] = []
        noise_total_sec = 0.0
        max_noise_sec_budget = max_noise_hours * 3600.0 if max_noise_hours is not None else float("inf")
        chunk_samples = max(1, int(round(max_noise_clip_sec * sample_rate)))
        min_noise_samples = max(1, int(round(min_noise_sec * sample_rate)))

        with open(noise_manifest_path, "w", encoding="utf-8") as nmf:
            for file_path, src_tag in noise_list:
                if max_noise_clips is not None and stats["noise_clips_kept"] >= max_noise_clips:
                    break
                if noise_total_sec >= max_noise_sec_budget:
                    break

                stats["noise_files_seen"] += 1
                try:
                    arr, sr, _ = decode_audio_to_float32_mono(file_path)
                    mono_16k = resample_audio_array_mono(arr, sr, target_sr=sample_rate)
                except Exception:
                    stats["noise_dropped"] += 1
                    continue

                if mono_16k.size < min_noise_samples:
                    stats["noise_dropped"] += 1
                    continue

                chunks_added_from_file = 0
                for start in range(0, mono_16k.size, chunk_samples):
                    if max_chunks_per_noise_file > 0 and chunks_added_from_file >= max_chunks_per_noise_file:
                        break
                    if max_noise_clips is not None and stats["noise_clips_kept"] >= max_noise_clips:
                        break

                    chunk = mono_16k[start : start + chunk_samples]
                    if chunk.size < min_noise_samples:
                        continue
                    rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
                    if rms < min_noise_rms:
                        continue

                    dur = float(chunk.size / float(sample_rate))
                    if noise_total_sec + dur > max_noise_sec_budget and stats["noise_clips_kept"] > 0:
                        break

                    peak = float(np.max(np.abs(chunk)))
                    if peak > 1.0:
                        chunk = (chunk / peak).astype(np.float32, copy=False)

                    clip_idx = stats["noise_clips_kept"]
                    clip_id = f"noise_{clip_idx:06d}"
                    rel_audio = ""
                    if write_audio_files:
                        flac_bytes = array_to_16k_flac(chunk, sample_rate, target_sr=sample_rate)
                        clip_path = os.path.join(noise_dir, f"{clip_id}.flac")
                        with open(clip_path, "wb") as cf:
                            cf.write(flac_bytes)
                        rel_audio = os.path.join("noise_clips", f"{clip_id}.flac")

                    record = {
                        "id": clip_id,
                        "audio_path": rel_audio or file_path,
                        "source": src_tag,
                        "origin_path": file_path,
                        "duration": round(dur, 4),
                        "rms": round(rms, 6),
                    }
                    nmf.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if write_pt_banks:
                        noise_tensors.append(_pack_int16_clip(chunk))
                        noise_sources.append(src_tag)

                    stats["noise_clips_kept"] += 1
                    noise_total_sec += dur
                    chunks_added_from_file += 1

                if chunks_added_from_file == 0:
                    stats["noise_dropped"] += 1

        stats["noise_hours"] = round(noise_total_sec / 3600.0, 4)
        stats["noise_manifest"] = noise_manifest_path
        if write_pt_banks:
            noise_pt_path = os.path.join(output_dir, "noise_bank.pt")
            torch.save(
                {
                    "clips": noise_tensors,
                    "sample_rate": sample_rate,
                    "sources": noise_sources,
                    "num_clips": len(noise_tensors),
                    "total_hours": stats["noise_hours"],
                },
                noise_pt_path,
            )
            stats["noise_bank_pt"] = noise_pt_path

    if rir_list:
        rir_dir = os.path.join(output_dir, "rir_clips")
        if write_audio_files:
            os.makedirs(rir_dir, exist_ok=True)
        rir_manifest_path = os.path.join(output_dir, "rir_manifest.jsonl")
        rir_tensors: List[torch.Tensor] = []
        rir_sources: List[str] = []
        min_rir_samples = max(1, int(round(min_rir_sec * sample_rate)))
        max_rir_samples = max(min_rir_samples, int(round(max_rir_sec * sample_rate)))

        with open(rir_manifest_path, "w", encoding="utf-8") as rmf:
            for file_path, src_tag in rir_list:
                if max_rir_clips is not None and stats["rir_clips_kept"] >= max_rir_clips:
                    break

                stats["rir_files_seen"] += 1
                try:
                    arr, sr, _ = decode_audio_to_float32_mono(file_path)
                    mono_16k = resample_audio_array_mono(arr, sr, target_sr=sample_rate)
                except Exception:
                    stats["rir_dropped"] += 1
                    continue

                if mono_16k.size < min_rir_samples:
                    stats["rir_dropped"] += 1
                    continue

                mono_16k = mono_16k[:max_rir_samples]
                mono_16k = _trim_rir_tail(mono_16k, min_samples=min_rir_samples)
                peak = float(np.max(np.abs(mono_16k)))
                if peak < min_rir_peak:
                    stats["rir_dropped"] += 1
                    continue

                norm_rir = (mono_16k / peak).astype(np.float32, copy=False)
                dur = float(norm_rir.size / float(sample_rate))
                clip_idx = stats["rir_clips_kept"]
                clip_id = f"rir_{clip_idx:06d}"
                rel_audio = ""
                if write_audio_files:
                    flac_bytes = array_to_16k_flac(norm_rir, sample_rate, target_sr=sample_rate)
                    clip_path = os.path.join(rir_dir, f"{clip_id}.flac")
                    with open(clip_path, "wb") as cf:
                        cf.write(flac_bytes)
                    rel_audio = os.path.join("rir_clips", f"{clip_id}.flac")

                record = {
                    "id": clip_id,
                    "audio_path": rel_audio or file_path,
                    "source": src_tag,
                    "origin_path": file_path,
                    "duration": round(dur, 4),
                }
                rmf.write(json.dumps(record, ensure_ascii=False) + "\n")

                if write_pt_banks:
                    rir_tensors.append(_pack_int16_clip(norm_rir))
                    rir_sources.append(src_tag)

                stats["rir_clips_kept"] += 1

        stats["rir_manifest"] = rir_manifest_path
        if write_pt_banks:
            rir_pt_path = os.path.join(output_dir, "rir_bank.pt")
            torch.save(
                {
                    "clips": rir_tensors,
                    "sample_rate": sample_rate,
                    "sources": rir_sources,
                    "num_clips": len(rir_tensors),
                },
                rir_pt_path,
            )
            stats["rir_bank_pt"] = rir_pt_path

    return stats


def _subsampled_iter(
    samples: Iterable[Dict[str, Any]],
    sample_prob: float,
    rng: random.Random,
) -> Iterable[Dict[str, Any]]:
    if sample_prob >= 1.0:
        yield from samples
        return
    for item in samples:
        if rng.random() < sample_prob:
            yield item


def prepare_stage3_speech_dataset(
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    gs2_samples: Optional[Iterable[Dict[str, Any]]] = None,
    cv_samples: Optional[Iterable[Dict[str, Any]]] = None,
    gs2_max_hours: Optional[float] = None,
    cv_max_hours: Optional[float] = None,
    sample_prob: float = 1.0,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    min_words: int = 1,
    write_tar_shards: bool = True,
    shard_size_mb: int = 512,
    frame_rate_hz: float = 12.5,
    log_every: int = 500,
    seed: int = 42,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Curate a Stage 3 speech training subset from GS2 shards/manifest (+ optional CV)."""
    rng = random.Random(seed)
    sources: List[Tuple[str, Iterable[Dict[str, Any]], Optional[float]]] = []
    if gs2_samples is not None:
        sources.append(("gigaspeech2_id", _subsampled_iter(gs2_samples, sample_prob, rng), gs2_max_hours))
    if cv_samples is not None:
        sources.append(("common_voice_id", _subsampled_iter(cv_samples, sample_prob, rng), cv_max_hours))
    if not sources:
        raise ValueError("Provide at least one speech source (`gs2_samples` or `cv_samples`).")

    text_filter = None
    if min_words > 1:
        text_filter = lambda norm: is_stage2_text_clean(
            norm, min_words=min_words, max_consecutive_repeats=999, max_word_dominance=1.0
        )

    stats = export_interleaved_speech_sources(
        source_specs=sources,
        tokenizer=tokenizer,
        output_dir=output_dir,
        split_name="stage3_train",
        shard_subdir="stage3_shards",
        manifest_name="stage3_train.jsonl",
        text_filter=text_filter,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        frame_rate_hz=frame_rate_hz,
        log_every=log_every,
        on_shard_closed=on_shard_closed,
    )
    stats.pop("dropped_text_filter", None)
    return stats


def prepare_stage3_eval_dataset(
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    dev_samples: Iterable[Dict[str, Any]],
    noise_bank: Optional[List[torch.Tensor]] = None,
    rir_bank: Optional[List[torch.Tensor]] = None,
    noise_prob: float = 0.50,
    noise_snr_range: Tuple[float, float] = (0.0, 15.0),
    reverb_prob: float = 0.50,
    bandwidth_prob: float = 0.30,
    codec_prob: float = 0.20,
    speed_factors: Tuple[float, ...] = (1.0,),
    sample_rate: int = 16000,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    max_hours: Optional[float] = None,
    write_tar_shards: bool = True,
    shard_size_mb: int = 512,
    frame_rate_hz: float = 12.5,
    log_every: int = 200,
    eval_seed: int = 42,
) -> Dict[str, Any]:
    """Generate a deterministic distorted dev set using `RobustDistortionPipeline` + MUSAN/RIR banks."""
    pipeline = RobustDistortionPipeline(
        sample_rate=sample_rate,
        speed_factors=speed_factors,
        noise_prob=noise_prob,
        noise_snr_range=noise_snr_range,
        reverb_prob=reverb_prob,
        bandwidth_prob=bandwidth_prob,
        codec_prob=codec_prob,
        noise_bank=noise_bank,
        rir_bank=rir_bank,
    )

    with TarAndManifestWriter(
        output_dir=output_dir,
        split_name="stage3_dev_distorted",
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        max_hours=max_hours,
        log_every=log_every,
        shard_subdir="stage3_dev_distorted_shards",
        manifest_name="stage3_dev_distorted.jsonl",
    ) as writer:
        for idx, sample in enumerate(dev_samples):
            if "audio_array" in sample:
                mono_16k = resample_audio_array_mono(
                    sample["audio_array"], int(sample["sample_rate"]), target_sr=sample_rate
                )
            elif "audio_bytes" in sample:
                arr, sr, _ = decode_audio_to_float32_mono(sample["audio_bytes"])
                mono_16k = resample_audio_array_mono(arr, sr, target_sr=sample_rate)
            elif sample.get("audio_path"):
                arr, sr, _ = decode_audio_to_float32_mono(sample["audio_path"])
                mono_16k = resample_audio_array_mono(arr, sr, target_sr=sample_rate)
            else:
                writer.add_drop("dropped_duration")
                continue

            cpu_rng_state = torch.get_rng_state()
            torch.manual_seed(eval_seed + idx * 1009)
            try:
                _, distorted = pipeline(torch.from_numpy(mono_16k.copy()))
            finally:
                torch.set_rng_state(cpu_rng_state)

            dist_np = distorted.detach().cpu().numpy().astype(np.float32)
            peak = float(np.max(np.abs(dist_np))) if dist_np.size > 0 else 0.0
            if peak > 1.0:
                dist_np = dist_np / peak
            dist_dur = float(dist_np.size / float(sample_rate))

            sample_id = str(sample.get("id") or f"dev_{idx:06d}")
            distorted_sample: Dict[str, Any] = {
                "id": sample_id,
                "dataset": f"{sample.get('dataset', 'dev')}_distorted",
                "text": str(sample.get("text") or ""),
                "duration": dist_dur,
                "audio_array": dist_np,
                "sample_rate": sample_rate,
            }
            clip_path: Optional[str] = None
            if not write_tar_shards:
                clips_dir = os.path.join(output_dir, "stage3_dev_distorted_clips")
                clip_path = os.path.join(clips_dir, f"{sample_id}.flac")
                distorted_sample["audio_path"] = clip_path

            status, payload = prepare_single_sample(
                sample=distorted_sample,
                tokenizer=tokenizer,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                frame_rate_hz=frame_rate_hz,
                write_tar_shards=write_tar_shards,
                split_name="stage3_dev_distorted",
                fallback_idx=idx,
            )
            if status != "kept" or payload is None:
                writer.add_drop(status)
                continue
            if not writer.try_add_kept(payload):
                break
            if clip_path is not None:
                os.makedirs(os.path.dirname(clip_path), exist_ok=True)
                with open(clip_path, "wb") as cf:
                    cf.write(array_to_16k_flac(dist_np, sample_rate, target_sr=sample_rate))

        writer.maybe_log_progress(force=True)
        return dict(writer.stats)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Stage 3 noise/RIR banks (MUSAN + SLR28) and optional speech/eval datasets."
    )
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--musan_dir", type=str, default=None)
    parser.add_argument(
        "--musan_subsets",
        nargs="+",
        default=["noise"],
        choices=["noise", "music", "speech"],
    )
    parser.add_argument("--download_musan", action="store_true")
    parser.add_argument("--rir_dir", type=str, default=None)
    parser.add_argument("--download_rir", action="store_true")
    parser.add_argument("--no_slr28_pointsource_noise", action="store_true")
    parser.add_argument("--extra_noise_dirs", nargs="*", default=[])
    parser.add_argument("--extra_rir_dirs", nargs="*", default=[])
    parser.add_argument("--download_dir", type=str, default=None)
    parser.add_argument("--keep_archives", action="store_true")

    parser.add_argument("--min_noise_sec", type=float, default=0.5)
    parser.add_argument("--max_noise_clip_sec", type=float, default=30.0)
    parser.add_argument("--max_chunks_per_noise_file", type=int, default=4)
    parser.add_argument("--max_noise_clips", type=int, default=None)
    parser.add_argument("--max_noise_hours", type=float, default=None)
    parser.add_argument("--max_rir_sec", type=float, default=2.0)
    parser.add_argument("--max_rir_clips", type=int, default=5000)
    parser.add_argument("--no_audio_files", action="store_true")
    parser.add_argument("--no_pt_banks", action="store_true")

    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--gs2_shard_urls", type=str, default=None)
    parser.add_argument("--gs2_manifest", type=str, default=None)
    parser.add_argument("--gs2_max_hours", type=float, default=None)
    parser.add_argument("--gs2_max_samples", type=int, default=None)
    parser.add_argument("--sample_prob", type=float, default=1.0)
    parser.add_argument("--cv_source", choices=["none", "hf", "tsv"], default="none")
    parser.add_argument("--cv_dir", type=str, default=None)
    parser.add_argument("--cv_tsv", type=str, default="validated.tsv")
    parser.add_argument("--cv_hf_repo", type=str, default="fsicoli/common_voice_17_0")
    parser.add_argument("--cv_hf_config", type=str, default="id")
    parser.add_argument("--cv_split", type=str, default="validated")
    parser.add_argument("--cv_max_hours", type=float, default=None)
    parser.add_argument("--min_duration", type=float, default=0.5)
    parser.add_argument("--max_duration", type=float, default=25.0)
    parser.add_argument("--min_words", type=int, default=1)

    parser.add_argument("--dev_shard_urls", type=str, default=None)
    parser.add_argument("--dev_manifest", type=str, default=None)
    parser.add_argument("--dev_max_hours", type=float, default=None)
    parser.add_argument("--noise_bank", type=str, default=None)
    parser.add_argument("--rir_bank", type=str, default=None)
    parser.add_argument("--eval_seed", type=int, default=42)

    parser.add_argument("--no_tar_shards", action="store_true")
    parser.add_argument("--shard_size_mb", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf_repo", type=str, default=None)
    parser.add_argument("--no_delete_after_upload", action="store_true")
    parser.add_argument("--max_pending_uploads", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    dl_dir = args.download_dir or os.path.join(args.output_dir, "raw_downloads")

    noise_items: List[Tuple[str, str]] = []
    rir_items: List[Tuple[str, str]] = []

    musan_dir = args.musan_dir
    if args.download_musan and not musan_dir:
        musan_dir = download_and_extract_archive(
            MUSAN_OPENSLR_URL, dl_dir, archive_name="musan.tar.gz", keep_archive=args.keep_archives
        )
    if musan_dir:
        noise_items.extend(scan_musan_directory(musan_dir, subsets=args.musan_subsets))

    rir_dir = args.rir_dir
    if args.download_rir and not rir_dir:
        rir_dir = download_and_extract_archive(
            SLR28_RIR_URL, dl_dir, archive_name="rirs_noises.zip", keep_archive=args.keep_archives
        )
    if rir_dir:
        slr_rirs, slr_noises = scan_slr28_directory(
            rir_dir, include_pointsource_noise=not args.no_slr28_pointsource_noise
        )
        rir_items.extend(slr_rirs)
        noise_items.extend(slr_noises)

    for extra_n in args.extra_noise_dirs:
        noise_items.extend(scan_audio_directory(extra_n, "custom_noise"))
    for extra_r in args.extra_rir_dirs:
        rir_items.extend(scan_audio_directory(extra_r, "custom_rir"))

    summary: Dict[str, Any] = {}
    if noise_items or rir_items:
        max_rir = None if args.max_rir_clips == 0 else args.max_rir_clips
        bank_stats = prepare_noise_and_rir_banks(
            output_dir=args.output_dir,
            noise_items=noise_items,
            rir_items=rir_items,
            min_noise_sec=args.min_noise_sec,
            max_noise_clip_sec=args.max_noise_clip_sec,
            max_chunks_per_noise_file=args.max_chunks_per_noise_file,
            max_noise_clips=args.max_noise_clips,
            max_noise_hours=args.max_noise_hours,
            max_rir_sec=args.max_rir_sec,
            max_rir_clips=max_rir,
            write_audio_files=not args.no_audio_files,
            write_pt_banks=not args.no_pt_banks,
            seed=args.seed,
        )
        summary["banks"] = bank_stats

    has_speech_prep = bool(args.gs2_shard_urls or args.gs2_manifest or args.cv_source != "none")
    has_dev_prep = bool(args.dev_shard_urls or args.dev_manifest)
    if (has_speech_prep or has_dev_prep) and not args.tokenizer:
        raise ValueError("--tokenizer is required when preparing Stage 3 speech or eval datasets.")

    tokenizer = IndonesianBPETokenizer(args.tokenizer) if args.tokenizer else None
    write_tar = not args.no_tar_shards

    uploader: Optional[HFShardUploader] = None
    if args.hf_repo:
        uploader = HFShardUploader(
            repo_id=args.hf_repo,
            base_dir=args.output_dir,
            delete_after_upload=not args.no_delete_after_upload,
            max_pending=args.max_pending_uploads,
        )

    try:
        if has_speech_prep:
            assert tokenizer is not None
            gs2_iter = None
            if args.gs2_shard_urls:
                gs2_iter = iter_gigaspeech2_shards(args.gs2_shard_urls, max_samples=args.gs2_max_samples)
            elif args.gs2_manifest:
                gs2_iter = iter_gigaspeech2_manifest(args.gs2_manifest, max_samples=args.gs2_max_samples)

            cv_iter = None
            if args.cv_source == "tsv":
                if not args.cv_dir:
                    raise ValueError("--cv_dir is required when --cv_source tsv")
                cv_iter = iter_common_voice_tsv(args.cv_dir, tsv_name=args.cv_tsv)
            elif args.cv_source == "hf":
                cv_iter = iter_common_voice_hf(
                    repo_id=args.cv_hf_repo, config_name=args.cv_hf_config, split=args.cv_split
                )

            summary["speech"] = prepare_stage3_speech_dataset(
                tokenizer=tokenizer,
                output_dir=args.output_dir,
                gs2_samples=gs2_iter,
                cv_samples=cv_iter,
                gs2_max_hours=args.gs2_max_hours,
                cv_max_hours=args.cv_max_hours,
                sample_prob=args.sample_prob,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                min_words=args.min_words,
                write_tar_shards=write_tar,
                shard_size_mb=args.shard_size_mb,
                log_every=args.log_every,
                seed=args.seed,
                on_shard_closed=(uploader.enqueue if uploader is not None else None),
            )

        if has_dev_prep:
            assert tokenizer is not None
            dev_iter = (
                iter_gigaspeech2_shards(args.dev_shard_urls)
                if args.dev_shard_urls
                else iter_gigaspeech2_manifest(args.dev_manifest)
            )
            noise_src = (
                args.noise_bank
                or summary.get("banks", {}).get("noise_bank_pt")
                or summary.get("banks", {}).get("noise_manifest")
            )
            rir_src = (
                args.rir_bank
                or summary.get("banks", {}).get("rir_bank_pt")
                or summary.get("banks", {}).get("rir_manifest")
            )
            noise_bank = load_audio_bank(noise_src) if noise_src else None
            rir_bank = load_audio_bank(rir_src) if rir_src else None
            summary["eval_distorted"] = prepare_stage3_eval_dataset(
                tokenizer=tokenizer,
                output_dir=args.output_dir,
                dev_samples=dev_iter,
                noise_bank=noise_bank,
                rir_bank=rir_bank,
                min_duration_sec=args.min_duration,
                max_duration_sec=args.max_duration,
                max_hours=args.dev_max_hours,
                write_tar_shards=write_tar,
                shard_size_mb=args.shard_size_mb,
                log_every=args.log_every,
                eval_seed=args.eval_seed,
            )

        if uploader is not None:
            extra_files = []
            for key in ("noise_bank_pt", "rir_bank_pt", "noise_manifest", "rir_manifest"):
                p = summary.get("banks", {}).get(key)
                if p:
                    extra_files.append(p)
            for fname in ("stage3_train.jsonl", "stage3_dev_distorted.jsonl"):
                cand = os.path.join(args.output_dir, fname)
                if os.path.exists(cand):
                    extra_files.append(cand)
            if args.tokenizer:
                extra_files.append(args.tokenizer)
            uploader.close(extra_files=extra_files)
            uploader = None
    finally:
        if uploader is not None:
            uploader.close()

    print(f"[Stage 3 Dataset] Finished: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
