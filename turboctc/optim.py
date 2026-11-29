"""AdamW optimizer partitioning and OneCycleLR / linear-warmup annealing schedulers."""

import math
from typing import Dict, List, Tuple, Union

import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR


def partition_parameters_for_adamw(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Split trainable parameters into AdamW weight-decay and no-decay groups.

    - decay (weight_decay > 0): 2D+ weight tensors (linear layers, conv weights, embeddings).
    - no_decay (weight_decay = 0.0): all biases, 1D parameters, and LayerNorm / BatchNorm / GroupNorm parameters.
    """
    norm_param_ids = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
            for p in module.parameters(recurse=False):
                norm_param_ids.add(id(p))

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []

    seen_ids = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        is_bias = name.endswith(".bias") or param.ndim < 2
        is_norm = id(param) in norm_param_ids

        if is_bias or is_norm:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return {
        "decay": decay_params,
        "no_decay": no_decay_params,
    }


def build_optimizer_and_scheduler(
    model: nn.Module,
    initial_lr: float = 5e-5,
    max_lr: float = 5e-4,
    final_lr: float = 1.5e-7,
    warmup_steps: int = 177_000,
    anneal_steps: int = 1_710_000,
    weight_decay: float = 0.01,
    adamw_betas: Tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
    anneal_strategy: str = "linear",
    warmup_strategy: str = "onecycle",
) -> Tuple[AdamW, Union[OneCycleLR, LambdaLR]]:
    """Create an AdamW optimizer and Stage 1 LR scheduler.

    - `warmup_strategy="linear"`: fixed-step linear warmup (`initial_lr -> max_lr`) followed by
      cosine or linear decay (`max_lr -> final_lr`). Avoids slow cosine warmup on long schedules.
    - `warmup_strategy="onecycle"`: PyTorch `OneCycleLR` with momentum cycling.
    """
    groups = partition_parameters_for_adamw(model)

    adamw_groups = []
    if groups["decay"]:
        adamw_groups.append({"params": groups["decay"], "weight_decay": weight_decay})
    if groups["no_decay"]:
        adamw_groups.append({"params": groups["no_decay"], "weight_decay": 0.0})

    optimizer = AdamW(adamw_groups, lr=max_lr, betas=adamw_betas, eps=adamw_eps)

    if warmup_strategy == "linear":
        warmup_n = max(1, int(warmup_steps))
        anneal_n = max(1, int(anneal_steps))
        peak = max(max_lr, 1e-12)
        init_ratio = min(1.0, max(0.0, initial_lr) / peak)
        final_ratio = min(1.0, max(0.0, final_lr) / peak)

        def _lr_lambda(step: int) -> float:
            if step < warmup_n:
                progress = step / warmup_n
                return init_ratio + progress * (1.0 - init_ratio)
            progress = min(1.0, (step - warmup_n) / anneal_n)
            if anneal_strategy == "cos":
                return final_ratio + 0.5 * (1.0 - final_ratio) * (1.0 + math.cos(math.pi * progress))
            return 1.0 - progress * (1.0 - final_ratio)

        return optimizer, LambdaLR(optimizer, lr_lambda=_lr_lambda)

    if warmup_strategy != "onecycle":
        raise ValueError(f"Unsupported warmup_strategy={warmup_strategy!r}; expected 'linear' or 'onecycle'.")

    total_steps = max(3, warmup_steps + anneal_steps)
    pct_start = warmup_steps / total_steps
    # PyTorch OneCycleLR requires pct_start * total_steps > 1.0 to avoid ZeroDivisionError
    min_pct = min(0.5, 1.5 / total_steps)
    pct_start = min(max(pct_start, min_pct), 0.95)
    div_factor = max_lr / initial_lr
    final_div_factor = initial_lr / final_lr

    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy=anneal_strategy,
        cycle_momentum=True,
        base_momentum=0.85,
        max_momentum=adamw_betas[0],
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )

    return optimizer, scheduler


def build_plateau_linear_scheduler(
    optimizer: Optimizer,
    initial_lr: float,
    final_lr: float,
    total_steps: int,
    plateau_fraction: float = 0.0,
) -> LambdaLR:
    """Linear annealing schedule with optional initial plateau (used in Stages 2 and 3)."""
    total_steps = max(1, total_steps)
    plateau_steps = int(round(total_steps * plateau_fraction))
    decay_steps = max(1, total_steps - plateau_steps)
    min_ratio = final_lr / max(initial_lr, 1e-12)

    def _lr_lambda(step: int) -> float:
        if step < plateau_steps:
            return 1.0
        progress = min(1.0, (step - plateau_steps) / decay_steps)
        return 1.0 - progress * (1.0 - min_ratio)

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)
