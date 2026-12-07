"""Data management: records, datasets, samplers, streaming shards, collation, and teacher storage."""

import importlib

from turboctc.data.collate import collate_ctc_batch, collate_robust_pair_batch
from turboctc.data.datasets import ManifestDataset, SyntheticSmokeDataset
from turboctc.data.records import UtteranceRecord
from turboctc.data.samplers import BalancedDurationBatchSampler, BucketedDurationBatchSampler
from turboctc.data.streaming import WebDatasetTarStreamDataset, open_tar_stream, resolve_shard_urls
from turboctc.data.teacher_store import TeacherTopKStore

# Lazy-load `lhotse` so `python -m turboctc.data.lhotse` (used by HF Shar pipe:// streams)
# does not pre-populate `sys.modules["turboctc.data.lhotse"]` and emit a runpy RuntimeWarning.
_LAZY_LHOTSE_ATTRS = {
    "lhotse": None,
    "LhotseCTCDataset": "LhotseCTCDataset",
    "build_lhotse_dataloader": "build_lhotse_dataloader",
    "build_lhotse_dynamic_sampler": "build_lhotse_dynamic_sampler",
    "filter_cuts_for_ctc": "filter_cuts_for_ctc",
    "has_lhotse_source": "has_lhotse_source",
    "is_lhotse_available": "is_lhotse_available",
    "load_lhotse_cuts": "load_lhotse_cuts",
}


def __getattr__(name: str):
    if name in _LAZY_LHOTSE_ATTRS:
        mod = importlib.import_module("turboctc.data.lhotse")
        attr = _LAZY_LHOTSE_ATTRS[name]
        return mod if attr is None else getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BalancedDurationBatchSampler",
    "BucketedDurationBatchSampler",
    "LhotseCTCDataset",
    "ManifestDataset",
    "SyntheticSmokeDataset",
    "TeacherTopKStore",
    "UtteranceRecord",
    "WebDatasetTarStreamDataset",
    "build_lhotse_dataloader",
    "build_lhotse_dynamic_sampler",
    "collate_ctc_batch",
    "collate_robust_pair_batch",
    "filter_cuts_for_ctc",
    "has_lhotse_source",
    "is_lhotse_available",
    "load_lhotse_cuts",
    "open_tar_stream",
    "resolve_shard_urls",
]
