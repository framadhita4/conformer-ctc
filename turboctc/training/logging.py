"""Experiment tracking loggers (JSONL, TensorBoard, Comet ML)."""

import json
import os
from typing import Any, Dict, Optional

from turboctc.training.runtime import log


def init_loggers(train_cfg: Any, model_cfg: Any, is_main: bool, stage_tag: str = "Stage 1"):
    """Initialize TensorBoard and Comet ML loggers on the main rank."""
    tb_writer = None
    comet_exp = None
    if not is_main:
        return tb_writer, comet_exp

    if getattr(train_cfg, "use_tensorboard", False):
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=os.path.join(train_cfg.output_dir, "tb"))
        except ImportError:
            log(f"[{stage_tag}] TensorBoard not installed; skipping TensorBoard logging.")

    if getattr(train_cfg, "use_comet", False):
        try:
            import comet_ml

            exp_kwargs: Dict[str, Any] = {
                "project_name": train_cfg.comet_project,
                "auto_metric_logging": False,
            }
            if train_cfg.comet_workspace:
                exp_kwargs["workspace"] = train_cfg.comet_workspace

            if train_cfg.comet_experiment_key:
                comet_exp = comet_ml.ExistingExperiment(
                    previous_experiment=train_cfg.comet_experiment_key,
                    **exp_kwargs,
                )
            else:
                comet_exp = comet_ml.Experiment(**exp_kwargs)
                if hasattr(comet_exp, "get_key"):
                    train_cfg.comet_experiment_key = comet_exp.get_key()

            params = {
                **{f"model/{k}": v for k, v in vars(model_cfg).items()},
                **{f"train/{k}": v for k, v in vars(train_cfg).items()},
            }
            comet_exp.log_parameters(params)
        except ImportError:
            log(f"[{stage_tag}] comet_ml not installed; skipping Comet ML logging.")
        except Exception as exc:
            log(f"[{stage_tag}] Failed to initialize Comet ML ({exc}); skipping Comet ML logging.")

    return tb_writer, comet_exp


def log_metrics(
    metrics_dict: Dict[str, float],
    step: int,
    jsonl_path: str,
    tb_writer: Optional[Any],
    comet_exp: Optional[Any],
) -> None:
    """Append metrics to JSONL and forward scalars to TensorBoard / Comet ML."""
    record = {"step": step, **metrics_dict}
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    if tb_writer is not None:
        for k, v in metrics_dict.items():
            tb_writer.add_scalar(k, v, step)
    if comet_exp is not None:
        comet_exp.log_metrics(metrics_dict, step=step)
