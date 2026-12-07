"""Shared training infrastructure and Stage 1 base Conformer-CTC trainer."""

import importlib

from turboctc.training.checkpoint import (
    atomic_torch_save,
    extract_sampler_state_dict,
    load_checkpoint,
    save_checkpoint,
)
from turboctc.training.evaluation import (
    build_val_batches,
    decode_ids,
    evaluate_validation,
    extract_texts_from_batch,
)
from turboctc.training.logging import init_loggers, log_metrics
from turboctc.training.metrics import compute_blank_ratio, compute_cer_wer_breakdown, ctc_greedy_collapse
from turboctc.training.optim import (
    MuonP,
    build_muonp_or_adamw_param_groups,
    build_optimizer,
    build_optimizer_and_scheduler,
    build_plateau_linear_scheduler,
    partition_parameters_for_adamw,
    partition_parameters_for_muonp,
    polar_express,
)
from turboctc.training.runtime import (
    build_frontend,
    create_fabric,
    enable_line_buffering,
    format_duration,
    launch_fabric,
    log,
    resolve_fabric_precision,
    resolve_resume_path,
    unwrap_module,
)


def __getattr__(name: str):
    if name == "stage1_base":
        return importlib.import_module("turboctc.training.stage1_base")
    if name == "train_stage1":
        return importlib.import_module("turboctc.training.stage1_base").train_stage1
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MuonP",
    "atomic_torch_save",
    "build_frontend",
    "build_muonp_or_adamw_param_groups",
    "build_optimizer",
    "build_optimizer_and_scheduler",
    "build_plateau_linear_scheduler",
    "build_val_batches",
    "compute_blank_ratio",
    "compute_cer_wer_breakdown",
    "create_fabric",
    "ctc_greedy_collapse",
    "decode_ids",
    "enable_line_buffering",
    "evaluate_validation",
    "extract_sampler_state_dict",
    "extract_texts_from_batch",
    "format_duration",
    "init_loggers",
    "launch_fabric",
    "load_checkpoint",
    "log",
    "log_metrics",
    "partition_parameters_for_adamw",
    "partition_parameters_for_muonp",
    "polar_express",
    "resolve_fabric_precision",
    "resolve_resume_path",
    "save_checkpoint",
    "stage1_base",
    "train_stage1",
    "unwrap_module",
]
