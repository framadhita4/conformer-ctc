"""Tiny shared progress-bar helper for dataset preparation scripts."""

import sys
from typing import Optional


def make_progress_bar(
    desc: str,
    total: Optional[float] = None,
    unit: str = "it",
    unit_scale: bool = False,
):
    """Create a `tqdm` progress bar when available on an interactive TTY stream, else `None`."""
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    if not sys.stderr.isatty():
        return None
    return tqdm(
        total=total,
        desc=desc,
        unit=unit,
        unit_scale=unit_scale,
        dynamic_ncols=True,
        mininterval=0.25,
        leave=True,
    )
