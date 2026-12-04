"""Stage 2 offline LLM knowledge distillation components and trainer."""

import importlib

from turboctc.distillation.aed_decoder import AuxiliaryAEDDecoder
from turboctc.distillation.losses import compute_topk_distillation_loss
from turboctc.distillation.wrapper import GraniteDistillationWrapper


def __getattr__(name: str):
    if name == "stage2_distill":
        return importlib.import_module("turboctc.distillation.stage2_distill")
    if name == "train_stage2":
        return importlib.import_module("turboctc.distillation.stage2_distill").train_stage2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AuxiliaryAEDDecoder",
    "GraniteDistillationWrapper",
    "compute_topk_distillation_loss",
    "stage2_distill",
    "train_stage2",
]
