"""Stage 3 multi-condition robust fine-tuning and weight interpolation."""

import importlib

from turboctc.finetuning.interpolation import interpolate_state_dicts


def __getattr__(name: str):
    if name == "stage3_robust":
        return importlib.import_module("turboctc.finetuning.stage3_robust")
    if name == "train_stage3":
        return importlib.import_module("turboctc.finetuning.stage3_robust").train_stage3
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "interpolate_state_dicts",
    "stage3_robust",
    "train_stage3",
]
