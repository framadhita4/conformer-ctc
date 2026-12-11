"""Waveform and spectrogram augmentation utilities for Granite 5.0 TurboCTC."""

from turboctc.augmentation.multi_turn import (
    MultiTurnMixResult,
    MultiTurnSegmentInfo,
    MultiTurnTurn,
    compose_multi_turn_speech,
)
from turboctc.augmentation.spec_augment import SpecAugment
from turboctc.augmentation.waveform import (
    RobustDistortionPipeline,
    add_background_noise,
    apply_bandwidth_perturbation,
    apply_codec_and_quantization,
    apply_reverberation,
    apply_speed_perturbation,
)

__all__ = [
    "MultiTurnMixResult",
    "MultiTurnSegmentInfo",
    "MultiTurnTurn",
    "RobustDistortionPipeline",
    "SpecAugment",
    "add_background_noise",
    "apply_bandwidth_perturbation",
    "apply_codec_and_quantization",
    "apply_reverberation",
    "apply_speed_perturbation",
    "compose_multi_turn_speech",
]
