"""Weight-space parameter interpolation utilities for robust fine-tuning."""

from typing import Dict

import torch


def interpolate_state_dicts(
    theta_0: Dict[str, torch.Tensor],
    theta_r: Dict[str, torch.Tensor],
    gamma: float = 0.4,
) -> Dict[str, torch.Tensor]:
    """Compute theta_interp = (1 - gamma) * theta_0 + gamma * theta_r (Eq. 2)."""
    interp: Dict[str, torch.Tensor] = {}
    for key, val_0 in theta_0.items():
        val_r = theta_r[key]
        if torch.is_floating_point(val_0):
            interp[key] = ((1.0 - gamma) * val_0.float() + gamma * val_r.float()).to(val_0.dtype)
        else:
            interp[key] = val_r.clone()
    return interp
