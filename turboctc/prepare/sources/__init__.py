"""Shared speech corpus iterators (GigaSpeech 2, Common Voice, YODAS OWSM v4, LEMAS, generic HF)."""

from turboctc.prepare.sources.common import sanitize_dataset_tag as _sanitize_dataset_tag
from turboctc.prepare.sources.hf_asr import iter_hf_asr_dataset
from turboctc.prepare.sources.lemas import _match_lemas_shard_pairs, iter_lemas_hf
from turboctc.prepare.sources.local import (
    iter_common_voice_hf,
    iter_common_voice_tsv,
    iter_gigaspeech2_manifest,
    iter_gigaspeech2_shards,
)
from turboctc.prepare.sources.yodas import iter_yodas_hf
from turboctc.prepare.sources.yodas_ark import is_yodas_text_clean

__all__ = [
    "_match_lemas_shard_pairs",
    "_sanitize_dataset_tag",
    "is_yodas_text_clean",
    "iter_common_voice_hf",
    "iter_common_voice_tsv",
    "iter_gigaspeech2_manifest",
    "iter_gigaspeech2_shards",
    "iter_hf_asr_dataset",
    "iter_lemas_hf",
    "iter_yodas_hf",
]
