"""Data management: records, datasets, samplers, streaming shards, collation, and teacher storage."""

from turboctc.data.collate import collate_ctc_batch, collate_robust_pair_batch
from turboctc.data.datasets import ManifestDataset, SyntheticSmokeDataset
from turboctc.data.lhotse import (
    LhotseCTCDataset,
    build_lhotse_dataloader,
    build_lhotse_dynamic_sampler,
    filter_cuts_for_ctc,
    has_lhotse_source,
    is_lhotse_available,
    load_lhotse_cuts,
)
from turboctc.data.records import UtteranceRecord
from turboctc.data.samplers import BalancedDurationBatchSampler, BucketedDurationBatchSampler
from turboctc.data.streaming import WebDatasetTarStreamDataset, open_tar_stream, resolve_shard_urls
from turboctc.data.teacher_store import TeacherTopKStore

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
