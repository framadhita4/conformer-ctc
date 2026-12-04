"""Dataset preparation scripts and utilities for Stages 1, 2, and 3."""

import importlib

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
    has_pnc_formatting,
)
from turboctc.prepare.sources import (
    export_interleaved_speech_sources,
    is_stage2_text_clean,
    is_yodas_text_clean,
    iter_common_voice_hf,
    iter_common_voice_tsv,
    iter_gigaspeech2_manifest,
    iter_gigaspeech2_shards,
    iter_yodas_hf,
)

_LAZY_SUBMODULE_ATTRS = {
    "distill_teacher": ("turboctc.prepare.distill_teacher", None),
    "gigaspeech2": ("turboctc.prepare.gigaspeech2", None),
    "lhotse": ("turboctc.prepare.lhotse", None),
    "pnc": ("turboctc.prepare.pnc", None),
    "stage2_dataset": ("turboctc.prepare.stage2_dataset", None),
    "stage3_dataset": ("turboctc.prepare.stage3_dataset", None),
    "convert_manifest_to_lhotse_cuts": ("turboctc.prepare.lhotse", "convert_manifest_to_lhotse_cuts"),
    "convert_tar_shards_to_lhotse_shar": ("turboctc.prepare.lhotse", "convert_tar_shards_to_lhotse_shar"),
    "create_lhotse_proxy_subset": ("turboctc.prepare.lhotse", "create_lhotse_proxy_subset"),
    "export_lhotse_shar": ("turboctc.prepare.lhotse", "export_lhotse_shar"),
    "export_lhotse_text_corpus": ("turboctc.prepare.lhotse", "export_lhotse_text_corpus"),
    "export_samples_to_lhotse_shar": ("turboctc.prepare.lhotse", "export_samples_to_lhotse_shar"),
    "iter_lhotse_texts": ("turboctc.prepare.lhotse", "iter_lhotse_texts"),
    "prepare_gigaspeech2_lhotse": ("turboctc.prepare.lhotse", "prepare_gigaspeech2_lhotse"),
    "restore_pnc_for_lhotse_cuts": ("turboctc.prepare.lhotse", "restore_pnc_for_lhotse_cuts"),
    "train_tokenizer_from_lhotse": ("turboctc.prepare.lhotse", "train_tokenizer_from_lhotse"),
    "extract_topk_from_causal_lm": ("turboctc.prepare.distill_teacher", "extract_topk_from_causal_lm"),
    "iter_utterance_texts_from_lhotse": ("turboctc.prepare.distill_teacher", "iter_utterance_texts_from_lhotse"),
    "iter_utterance_texts_from_manifest": ("turboctc.prepare.distill_teacher", "iter_utterance_texts_from_manifest"),
    "iter_utterance_texts_from_shards": ("turboctc.prepare.distill_teacher", "iter_utterance_texts_from_shards"),
    "load_teacher_model_and_tokenizer": ("turboctc.prepare.distill_teacher", "load_teacher_model_and_tokenizer"),
    "save_teacher_head": ("turboctc.prepare.distill_teacher", "save_teacher_head"),
    "filter_and_prepare_records": ("turboctc.prepare.gigaspeech2", "filter_and_prepare_records"),
    "parse_hf_slice": ("turboctc.prepare.gigaspeech2", "parse_hf_slice"),
    "train_tokenizer_from_texts": ("turboctc.prepare.gigaspeech2", "train_tokenizer_from_texts"),
    "prepare_stage2_mixed_dataset": ("turboctc.prepare.stage2_dataset", "prepare_stage2_mixed_dataset"),
    "download_and_extract_archive": ("turboctc.prepare.stage3_dataset", "download_and_extract_archive"),
    "prepare_noise_and_rir_banks": ("turboctc.prepare.stage3_dataset", "prepare_noise_and_rir_banks"),
    "prepare_stage3_eval_dataset": ("turboctc.prepare.stage3_dataset", "prepare_stage3_eval_dataset"),
    "prepare_stage3_speech_dataset": ("turboctc.prepare.stage3_dataset", "prepare_stage3_speech_dataset"),
    "scan_audio_directory": ("turboctc.prepare.stage3_dataset", "scan_audio_directory"),
    "scan_musan_directory": ("turboctc.prepare.stage3_dataset", "scan_musan_directory"),
    "scan_slr28_directory": ("turboctc.prepare.stage3_dataset", "scan_slr28_directory"),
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
    "PncCacheStore",
    "TarAndManifestWriter",
    "TsvLookup",
    "build_sqlite_tsv_index",
    "convert_manifest_to_lhotse_cuts",
    "convert_tar_shards_to_lhotse_shar",
    "create_lhotse_proxy_subset",
    "distill_teacher",
    "download_and_extract_archive",
    "encode_sample_audio_to_bytes",
    "export_interleaved_speech_sources",
    "export_lhotse_shar",
    "export_lhotse_text_corpus",
    "export_samples_to_lhotse_shar",
    "extract_topk_from_causal_lm",
    "filter_and_prepare_records",
    "gigaspeech2",
    "has_pnc_formatting",
    "is_stage2_text_clean",
    "is_yodas_text_clean",
    "iter_common_voice_hf",
    "iter_common_voice_tsv",
    "iter_gigaspeech2_manifest",
    "iter_gigaspeech2_shards",
    "iter_lhotse_texts",
    "iter_utterance_texts_from_lhotse",
    "iter_utterance_texts_from_manifest",
    "iter_utterance_texts_from_shards",
    "iter_yodas_hf",
    "lhotse",
    "load_teacher_model_and_tokenizer",
    "parse_hf_slice",
    "pnc",
    "prepare_gigaspeech2_lhotse",
    "prepare_noise_and_rir_banks",
    "prepare_single_sample",
    "prepare_stage2_mixed_dataset",
    "prepare_stage3_eval_dataset",
    "prepare_stage3_speech_dataset",
    "restore_pnc_for_lhotse_cuts",
    "save_teacher_head",
    "scan_audio_directory",
    "scan_musan_directory",
    "scan_slr28_directory",
    "stage2_dataset",
    "stage3_dataset",
    "train_tokenizer_from_lhotse",
    "train_tokenizer_from_texts",
]
