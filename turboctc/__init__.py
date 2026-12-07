"""PyTorch implementation of IBM Granite 5.0 TurboCTC ASR model and 3-stage training."""

import importlib

from turboctc.augmentation import RobustDistortionPipeline, SpecAugment
from turboctc.config import (
    BaseTrainConfig,
    DistillTrainConfig,
    RobustTrainConfig,
    TurboCTCConfig,
)
from turboctc.models import GraniteTurboCTC
from turboctc.preprocessing import AcousticFrontend, IndonesianBPETokenizer

_LAZY_EXPORTS = {
    "AuxiliaryAEDDecoder": ("turboctc.distillation.aed_decoder", "AuxiliaryAEDDecoder"),
    "GraniteDistillationWrapper": ("turboctc.distillation.wrapper", "GraniteDistillationWrapper"),
    "LhotsePrepConfig": ("turboctc.hydra_config", "LhotsePrepConfig"),
    "MuonP": ("turboctc.training.optim", "MuonP"),
    "build_optimizer": ("turboctc.training.optim", "build_optimizer"),
    "build_optimizer_and_scheduler": ("turboctc.training.optim", "build_optimizer_and_scheduler"),
    "compose_hydra_config": ("turboctc.hydra_config", "compose_hydra_config"),
    "compute_topk_distillation_loss": ("turboctc.distillation.losses", "compute_topk_distillation_loss"),
    "interpolate_state_dicts": ("turboctc.finetuning.interpolation", "interpolate_state_dicts"),
    "partition_parameters_for_adamw": ("turboctc.training.optim", "partition_parameters_for_adamw"),
    "partition_parameters_for_muonp": ("turboctc.training.optim", "partition_parameters_for_muonp"),
    "polar_express": ("turboctc.training.optim", "polar_express"),
    "register_hydra_configs": ("turboctc.hydra_config", "register_hydra_configs"),
    "train_stage1": ("turboctc.training.stage1_base", "train_stage1"),
    "train_stage2": ("turboctc.distillation.stage2_distill", "train_stage2"),
    "train_stage3": ("turboctc.finetuning.stage3_robust", "train_stage3"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_path, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_path), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AcousticFrontend",
    "AuxiliaryAEDDecoder",
    "BaseTrainConfig",
    "DistillTrainConfig",
    "GraniteDistillationWrapper",
    "GraniteTurboCTC",
    "IndonesianBPETokenizer",
    "LhotsePrepConfig",
    "MuonP",
    "RobustDistortionPipeline",
    "RobustTrainConfig",
    "SpecAugment",
    "TurboCTCConfig",
    "build_optimizer",
    "build_optimizer_and_scheduler",
    "compose_hydra_config",
    "compute_topk_distillation_loss",
    "interpolate_state_dicts",
    "partition_parameters_for_adamw",
    "partition_parameters_for_muonp",
    "polar_express",
    "register_hydra_configs",
    "train_stage1",
    "train_stage2",
    "train_stage3",
]
