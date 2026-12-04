import json
import sys
from typing import Any, Dict

from turboctc.data.lhotse import load_lhotse_cuts
from turboctc.hydra_config import (
    DEFAULT_CONFIG_DIR,
    LhotsePrepConfig,
    is_hydra_argv,
    register_hydra_configs,
    to_dataclass,
)
from turboctc.prepare.lhotse_export_hf import (
    _build_hf_sample_iterator,
    _parallel_export_worker_main,
    _process_one_shar_batch,
    _run_parallel_export_hf_shar,
    _write_sample_batch_to_shar,
    export_samples_to_lhotse_shar,
)
from turboctc.prepare.lhotse_pnc import (
    _apply_pnc_to_texts,
    _build_restore_uploader,
    _build_restorer_and_cache,
    restore_pnc_for_lhotse_cuts,
)
from turboctc.prepare.lhotse_shar import (
    _SharUploadTracker,
    _maybe_create_uploader,
    _write_shar_index_file,
    convert_tar_shards_to_lhotse_shar,
    export_lhotse_shar,
)
from turboctc.prepare.lhotse_subset import (
    convert_manifest_to_lhotse_cuts,
    create_lhotse_proxy_subset,
    prepare_gigaspeech2_lhotse,
)
from turboctc.prepare.lhotse_tokenizer import (
    _iter_shar_cut_entries,
    _round_robin_iters,
    export_lhotse_text_corpus,
    iter_lhotse_texts,
    train_tokenizer_from_lhotse,
)
from turboctc.prepare.pnc import DEFAULT_PNC_MODEL
from turboctc.preprocessing.text import IndonesianBPETokenizer

__all__ = [
    "prepare_gigaspeech2_lhotse",
    "create_lhotse_proxy_subset",
    "convert_manifest_to_lhotse_cuts",
    "export_lhotse_shar",
    "convert_tar_shards_to_lhotse_shar",
    "iter_lhotse_texts",
    "export_lhotse_text_corpus",
    "train_tokenizer_from_lhotse",
    "export_samples_to_lhotse_shar",
    "restore_pnc_for_lhotse_cuts",
    "run_lhotse_prep_from_config",
    "main",
]

