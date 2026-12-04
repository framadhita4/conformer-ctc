"""Waveform and spectrogram augmentation utilities for Granite 5.0 TurboCTC."""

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
    "RobustDistortionPipeline",
    "SpecAugment",
    "add_background_noise",
    "apply_bandwidth_perturbation",
    "apply_codec_and_quantization",
    "apply_reverberation",
    "apply_speed_perturbation",
]
