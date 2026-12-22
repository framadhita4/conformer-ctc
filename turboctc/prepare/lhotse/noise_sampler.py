"""Bounded-memory MUSAN / audio-bank noise sampler for offline noise augmentation."""

import json
import os
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from turboctc.prepare.audio_banks import (
    MUSAN_OPENSLR_URL,
    download_and_extract_archive,
    scan_audio_directory,
    scan_musan_directory,
)
from turboctc.preprocessing.audio import load_audio_bank, load_audio_mono, resample_audio_array_mono


class NoiseSampler:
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
                sr, total_frames = int(fh.samplerate), int(len(fh))
                if sr <= 0 or total_frames <= 0:
                    return None
                win_frames = min(total_frames, max(1, int(round(win_sec * sr))))
                if total_frames > win_frames:
                    fh.seek(rng.randint(0, total_frames - win_frames))
                arr = fh.read(win_frames, dtype="float32", always_2d=False)
            mono = resample_audio_array_mono(arr, sr, target_sr=self.sample_rate)
            return torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32)) if mono.size > 0 else None
        except Exception:
            try:
                wav = load_audio_mono(path, target_sr=self.sample_rate)
                return wav if wav.numel() > 0 else None
            except Exception:
                return None

    def sample(self, target_sec: float, rng: random.Random) -> Tuple[torch.Tensor, str]:
        if self.tensors and (not self.file_items or rng.random() < 0.5):
            return self.tensors[rng.randrange(len(self.tensors))], "noise_bank"
        for _ in range(min(len(self.file_items), 8)):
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


def build_noise_sampler(
    *,
    musan_dir: Optional[str],
    musan_subsets: Sequence[str],
    download_musan: bool,
    download_dir: Optional[str],
    noise_bank: Optional[str],
    output_dir: str,
    sample_rate: int,
) -> NoiseSampler:
    if not musan_dir and not download_musan and not noise_bank:
        raise ValueError("Provide at least one noise source: `musan_dir`, `download_musan=True`, or `noise_bank`.")

    resolved_musan_dir = musan_dir
    if download_musan and not resolved_musan_dir:
        dl_root = download_dir or os.path.join(output_dir, ".musan_download")
        resolved_musan_dir = download_and_extract_archive(
            MUSAN_OPENSLR_URL, dl_root, archive_name="musan.tar.gz", keep_archive=False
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

    return NoiseSampler(tensors=tensors, file_items=file_items, sample_rate=sample_rate)


def format_noise_utt_id(id_prefix: str, shard_offset: int, pass_idx: int, kept_cuts: int) -> str:
    if shard_offset > 0:
        return f"{id_prefix}_o{int(shard_offset):04d}_{pass_idx:03d}_{kept_cuts:08d}"
    return f"{id_prefix}_{pass_idx:03d}_{kept_cuts:08d}"
