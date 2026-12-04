"""Map-style ASR datasets (JSONL manifest and synthetic smoke test)."""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from turboctc.augmentation.waveform import RobustDistortionPipeline, add_background_noise
from turboctc.data.records import UtteranceRecord
from turboctc.data.teacher_store import TeacherTopKStore
from turboctc.preprocessing.audio import load_audio_mono
from turboctc.preprocessing.text import is_ctc_length_valid, normalize_text_for_mode


class ManifestDataset(Dataset):
    """JSONL manifest dataset supporting Stage 1, Stage 2 (distillation), and Stage 3 (robust)."""

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 16000,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        noise_bank: Optional[List[torch.Tensor]] = None,
        robust_pipeline: Optional[RobustDistortionPipeline] = None,
        min_duration_sec: float = 0.0,
        max_duration_sec: float = float("inf"),
        filter_ctc_invalid: bool = False,
        frame_rate_hz: float = 12.5,
        max_ctc_length_ratio: float = 0.75,
        tokenizer: Optional[Any] = None,
        teacher_store: Optional[TeacherTopKStore] = None,
        require_teacher: bool = False,
        text_mode: str = "lowercase",
        numbers_to_words: Optional[bool] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.noise_bank = noise_bank or []
        self.robust_pipeline = robust_pipeline
        self.teacher_store = teacher_store

        self.records: List[UtteranceRecord] = []
        self.raw_entries: List[dict] = []
        self.skipped_count = 0

        existing_teacher_ids = (
            teacher_store.existing_ids() if (teacher_store is not None and require_teacher) else None
        )

        with open(manifest_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                dur = float(obj["duration"])
                if dur < min_duration_sec or dur > max_duration_sec:
                    self.skipped_count += 1
                    continue

                text = obj.get("text")
                if "token_ids" in obj and obj["token_ids"] is not None:
                    token_ids = [int(t) for t in obj["token_ids"]]
                elif tokenizer is not None and text is not None:
                    norm = normalize_text_for_mode(
                        str(text), text_mode=text_mode, numbers_to_words=numbers_to_words
                    )
                    token_ids = tokenizer.encode(norm)
                    text = norm
                else:
                    self.skipped_count += 1
                    continue

                if filter_ctc_invalid and not is_ctc_length_valid(
                    dur,
                    token_ids,
                    frame_rate_hz=frame_rate_hz,
                    max_length_ratio=max_ctc_length_ratio,
                ):
                    self.skipped_count += 1
                    continue

                audio_path = obj.get("audio_path") or ""
                utt_id = str(
                    obj.get("id")
                    or (os.path.splitext(os.path.basename(audio_path))[0] if audio_path else f"row_{line_idx}")
                )

                if require_teacher:
                    has_store = existing_teacher_ids is not None and utt_id in existing_teacher_ids
                    has_inline = (
                        obj.get("teacher_token_ids") is not None
                        and obj.get("teacher_topk_pt")
                        and os.path.exists(obj["teacher_topk_pt"])
                    )
                    if not (has_store or has_inline):
                        self.skipped_count += 1
                        continue

                self.raw_entries.append(obj)
                self.records.append(
                    UtteranceRecord(
                        audio_path=audio_path,
                        duration_sec=dur,
                        dataset_name=obj.get("dataset", "default"),
                        token_ids=token_ids,
                        text=text,
                        utt_id=utt_id,
                        teacher_token_ids=obj.get("teacher_token_ids"),
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        raw = self.raw_entries[idx]
        wav = load_audio_mono(rec.audio_path, target_sr=self.sample_rate)

        if self.robust_pipeline is not None:
            clean_wav, distorted_wav = self.robust_pipeline(wav)
            return {
                "clean_waveform": clean_wav,
                "distorted_waveform": distorted_wav,
                "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
            }

        if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
            noise = (
                self.noise_bank[int(torch.randint(len(self.noise_bank), (1,)).item())]
                if self.noise_bank
                else None
            )
            wav = add_background_noise(wav, noise=noise, snr_range=self.noise_snr_range)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
        }
        if rec.text is not None:
            item["text"] = rec.text

        if self.teacher_store is not None and rec.utt_id is not None:
            t_data = self.teacher_store.get(rec.utt_id)
            if t_data is not None:
                item.update(t_data)
                return item

        if rec.teacher_token_ids is not None:
            item["teacher_tokens"] = torch.tensor(rec.teacher_token_ids, dtype=torch.long)
        if "teacher_topk_pt" in raw and raw["teacher_topk_pt"] and os.path.exists(raw["teacher_topk_pt"]):
            topk_data = torch.load(raw["teacher_topk_pt"], map_location="cpu", weights_only=True)
            item["teacher_topk_ids"] = topk_data["ids"]
            item["teacher_topk_probs"] = topk_data["probs"]

        return item


class SyntheticSmokeDataset(Dataset):
    """In-memory synthetic ASR dataset for verifying and testing all 3 training stages."""

    def __init__(
        self,
        num_samples: int = 32,
        sample_rate: int = 16000,
        min_dur_sec: float = 1.5,
        max_dur_sec: float = 4.0,
        ctc_vocab_size: int = 16384,
        teacher_vocab_size: int = 100_000,
        teacher_top_k: int = 10,
        include_distill: bool = False,
        robust_pipeline: Optional[RobustDistortionPipeline] = None,
        noise_prob: float = 0.25,
    ) -> None:
        self.sample_rate = sample_rate
        self.include_distill = include_distill
        self.robust_pipeline = robust_pipeline
        self.noise_prob = noise_prob
        self.ctc_vocab_size = ctc_vocab_size
        self.teacher_vocab_size = teacher_vocab_size
        self.teacher_top_k = teacher_top_k

        datasets = ["MLS", "YODAS", "Librispeech", "AMI"]
        g = torch.Generator().manual_seed(42)
        self.records: List[UtteranceRecord] = []
        for i in range(num_samples):
            dur = float(torch.empty(1).uniform_(min_dur_sec, max_dur_sec, generator=g).item())
            num_toks = max(3, int(dur * 3))
            toks = torch.randint(1, ctc_vocab_size, (num_toks,), generator=g).tolist()
            t_toks = (
                torch.randint(1, teacher_vocab_size, (num_toks,), generator=g).tolist()
                if include_distill
                else None
            )
            self.records.append(
                UtteranceRecord(
                    audio_path=None,
                    duration_sec=dur,
                    dataset_name=datasets[i % len(datasets)],
                    token_ids=toks,
                    text=f"sampel uji {i}",
                    teacher_token_ids=t_toks,
                )
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        num_samples = int(rec.duration_sec * self.sample_rate)
        t = torch.linspace(0.0, rec.duration_sec, num_samples)
        wav = 0.2 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.05 * torch.randn(num_samples)

        if self.robust_pipeline is not None:
            clean_wav, distorted_wav = self.robust_pipeline(wav)
            return {
                "clean_waveform": clean_wav,
                "distorted_waveform": distorted_wav,
                "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
            }

        if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
            wav = add_background_noise(wav)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
        }
        if rec.text is not None:
            item["text"] = rec.text

        if self.include_distill and rec.teacher_token_ids is not None:
            seq_len = len(rec.teacher_token_ids)
            item["teacher_tokens"] = torch.tensor(rec.teacher_token_ids, dtype=torch.long)
            topk_ids = torch.randint(0, self.teacher_vocab_size, (seq_len, self.teacher_top_k))
            raw_logits = torch.randn(seq_len, self.teacher_top_k)
            topk_probs = torch.softmax(raw_logits, dim=-1)
            item["teacher_topk_ids"] = topk_ids
            item["teacher_topk_probs"] = topk_probs

        return item
