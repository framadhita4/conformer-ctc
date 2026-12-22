"""Lhotse data preparation CLI & Hydra dispatcher (unified via `LhotsePrepConfig`)."""

import json
import sys

from turboctc.hydra_config import (
    DEFAULT_CONFIG_DIR,
    LhotsePrepConfig,
    is_hydra_argv,
    register_hydra_configs,
    to_dataclass,
)
from turboctc.prepare.lhotse.cli_actions import run_lhotse_prep_from_config
from turboctc.prepare.lhotse.cli_config import namespace_to_config
from turboctc.prepare.lhotse.cli_parser import parse_args
from turboctc.prepare.lhotse.export_hf import export_samples_to_lhotse_shar
from turboctc.prepare.lhotse.multi_turn import augment_shar_multi_turn
from turboctc.prepare.lhotse.noise import augment_shar_noise
from turboctc.prepare.lhotse.pnc import adjust_pnc_for_lhotse_cuts, restore_pnc_for_lhotse_cuts
from turboctc.prepare.lhotse.shar import convert_tar_shards_to_lhotse_shar, export_lhotse_shar
from turboctc.prepare.lhotse.subset import (
    convert_manifest_to_lhotse_cuts,
    create_lhotse_proxy_subset,
    prepare_gigaspeech2_lhotse,
)
from turboctc.prepare.lhotse.tokenizer import (
    export_lhotse_text_corpus,
    iter_lhotse_texts,
    train_tokenizer_from_lhotse,
)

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
    "augment_shar_multi_turn",
    "augment_shar_noise",
    "adjust_pnc_for_lhotse_cuts",
    "restore_pnc_for_lhotse_cuts",
    "run_lhotse_prep_from_config",
    "main",
]


def _hydra_main() -> None:
    import hydra

    register_hydra_configs()

    @hydra.main(version_base=None, config_path=DEFAULT_CONFIG_DIR, config_name="lhotse_prep")
    def _run(cfg) -> None:
        print(json.dumps(run_lhotse_prep_from_config(to_dataclass(cfg.lhotse, LhotsePrepConfig)), indent=2), flush=True)

    _run()


def main() -> None:
    if is_hydra_argv(sys.argv[1:]):
        _hydra_main()
        return
    print(json.dumps(run_lhotse_prep_from_config(namespace_to_config(parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
