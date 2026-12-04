"""Data record dataclasses for training utterances."""

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class UtteranceRecord:
    """Metadata entry for a single training utterance."""

    audio_path: Optional[str]
    duration_sec: float
    dataset_name: str
    token_ids: List[int]
    text: Optional[str] = None
    utt_id: Optional[str] = None
    teacher_token_ids: Optional[List[int]] = None
    teacher_topk_ids: Optional[torch.Tensor] = None
    teacher_topk_probs: Optional[torch.Tensor] = None
