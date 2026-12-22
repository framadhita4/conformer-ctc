"""Dataset preparation scripts and utilities for Stage 1 CTC training."""

import importlib

from turboctc.prepare.audio_banks import (
    MUSAN_OPENSLR_URL,
    download_and_extract_archive,
    scan_audio_directory,
    scan_musan_directory,
)
from turboctc.prepare.io import (
    HFShardUploader,
    TarAndManifestWriter,
    TsvLookup,
    build_sqlite_tsv_index,
    encode_sample_audio_to_bytes,
    prepare_single_sample,
)
from turboctc.prepare.pnc import (
    DEFAULT_PNC_MODEL,
    BatchedPunctuationTruecaser,
    PncCacheStore,
    adjust_trailing_period_bias,
    has_pnc_formatting,
)
from turboctc.prepare.sources import (
    is_yodas_text_clean,
    iter_common_voice_hf,
    iter_common_voice_tsv,
    iter_gigaspeech2_manifest,
    iter_gigaspeech2_shards,
    iter_hf_asr_dataset,
    iter_yodas_hf,
)

_LAZY_SUBMODULE_ATTRS = {
    "gigaspeech2": ("turboctc.prepare.gigaspeech2", None),
    "lhotse": ("turboctc.prepare.lhotse", None),
    "pnc": ("turboctc.prepare.pnc", None),
    "convert_manifest_to_lhotse_cuts": ("turboctc.prepare.lhotse", "convert_manifest_to_lhotse_cuts"),
    "convert_tar_shards_to_lhotse_shar": ("turboctc.prepare.lhotse", "convert_tar_shards_to_lhotse_shar"),
    "create_lhotse_proxy_subset": ("turboctc.prepare.lhotse", "create_lhotse_proxy_subset"),
    "export_lhotse_shar": ("turboctc.prepare.lhotse", "export_lhotse_shar"),
    "export_lhotse_text_corpus": ("turboctc.prepare.lhotse", "export_lhotse_text_corpus"),
    "export_samples_to_lhotse_shar": ("turboctc.prepare.lhotse", "export_samples_to_lhotse_shar"),
    "iter_lhotse_texts": ("turboctc.prepare.lhotse", "iter_lhotse_texts"),
    "prepare_gigaspeech2_lhotse": ("turboctc.prepare.lhotse", "prepare_gigaspeech2_lhotse"),
    "adjust_pnc_for_lhotse_cuts": ("turboctc.prepare.lhotse", "adjust_pnc_for_lhotse_cuts"),
    "restore_pnc_for_lhotse_cuts": ("turboctc.prepare.lhotse", "restore_pnc_for_lhotse_cuts"),
    "train_tokenizer_from_lhotse": ("turboctc.prepare.lhotse", "train_tokenizer_from_lhotse"),
    "filter_and_prepare_records": ("turboctc.prepare.gigaspeech2", "filter_and_prepare_records"),
    "parse_hf_slice": ("turboctc.prepare.gigaspeech2", "parse_hf_slice"),
    "train_tokenizer_from_texts": ("turboctc.prepare.gigaspeech2", "train_tokenizer_from_texts"),
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULE_ATTRS:
        mod_path, attr = _LAZY_SUBMODULE_ATTRS[name]
        mod = importlib.import_module(mod_path)
        return mod if attr is None else getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BatchedPunctuationTruecaser",
    "DEFAULT_PNC_MODEL",
    "HFShardUploader",
    "MUSAN_OPENSLR_URL",
    "PncCacheStore",
    "TarAndManifestWriter",
    "TsvLookup",
    "adjust_pnc_for_lhotse_cuts",
    "adjust_trailing_period_bias",
    "build_sqlite_tsv_index",
    "convert_manifest_to_lhotse_cuts",
    "convert_tar_shards_to_lhotse_shar",
    "create_lhotse_proxy_subset",
    "download_and_extract_archive",
    "encode_sample_audio_to_bytes",
    "export_lhotse_shar",
    "export_lhotse_text_corpus",
    "export_samples_to_lhotse_shar",
    "filter_and_prepare_records",
    "gigaspeech2",
    "has_pnc_formatting",
    "is_yodas_text_clean",
    "iter_common_voice_hf",
    "iter_common_voice_tsv",
    "iter_gigaspeech2_manifest",
    "iter_gigaspeech2_shards",
    "iter_hf_asr_dataset",
    "iter_lhotse_texts",
    "iter_yodas_hf",
    "lhotse",
    "parse_hf_slice",
    "pnc",
    "prepare_gigaspeech2_lhotse",
    "prepare_single_sample",
    "restore_pnc_for_lhotse_cuts",
    "scan_audio_directory",
    "scan_musan_directory",
    "train_tokenizer_from_lhotse",
    "train_tokenizer_from_texts",
]
