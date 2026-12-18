"""Waveform, multi-turn, and spectrogram augmentation utilities for Granite 5.0 TurboCTC."""

from turboctc.augmentation.multi_turn import (
    MultiTurnMixResult,
    MultiTurnSegmentInfo,
    MultiTurnTurn,
    compose_multi_turn_speech,
)
from turboctc.augmentation.spec_augment import SpecAugment
from turboctc.augmentation.waveform import add_background_noise

__all__ = [
    "MultiTurnMixResult",
    "MultiTurnSegmentInfo",
    "MultiTurnTurn",
    "SpecAugment",
    "add_background_noise",
    "compose_multi_turn_speech",
]
