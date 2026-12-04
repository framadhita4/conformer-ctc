"""Unified Hydra entrypoint for Stage 1, Stage 2, Stage 3, and Lhotse data preparation."""

import hydra
from omegaconf import DictConfig

from turboctc.config import (
    BaseTrainConfig,
    DistillTrainConfig,
    RobustTrainConfig,
    TurboCTCConfig,
)
from turboctc.distillation.stage2_distill import train_stage2
from turboctc.finetuning.stage3_robust import train_stage3
from turboctc.hydra_config import (
    DEFAULT_CONFIG_DIR,
    LhotsePrepConfig,
    register_hydra_configs,
    to_dataclass,
)
from turboctc.prepare.lhotse import run_lhotse_prep_from_config
from turboctc.training.stage1_base import train_stage1

register_hydra_configs()


def run_from_hydra_config(cfg: DictConfig) -> str:
    """Dispatch execution based on `cfg.stage` (`stage1`, `stage2`, `stage3`, `lhotse_prep`)."""
    stage = str(cfg.get("stage", "stage1"))

    if stage == "stage1":
        model_cfg = to_dataclass(cfg.model, TurboCTCConfig)
        train_cfg = to_dataclass(cfg.train, BaseTrainConfig)
        return train_stage1(model_cfg=model_cfg, train_cfg=train_cfg)

    if stage == "stage2":
        model_cfg = to_dataclass(cfg.model, TurboCTCConfig)
        distill_cfg = to_dataclass(cfg.distill, DistillTrainConfig)
        base_cfg = to_dataclass(cfg.base, BaseTrainConfig)
        return train_stage2(model_cfg=model_cfg, distill_cfg=distill_cfg, base_cfg=base_cfg)

    if stage == "stage3":
        model_cfg = to_dataclass(cfg.model, TurboCTCConfig)
        robust_cfg = to_dataclass(cfg.robust, RobustTrainConfig)
        base_cfg = to_dataclass(cfg.base, BaseTrainConfig)
        return train_stage3(model_cfg=model_cfg, robust_cfg=robust_cfg, base_cfg=base_cfg)

    if stage == "lhotse_prep":
        prep_cfg = to_dataclass(cfg.lhotse, LhotsePrepConfig)
        return str(run_lhotse_prep_from_config(prep_cfg))

    raise ValueError(
        f"Unknown Hydra config stage {stage!r}; expected one of 'stage1', 'stage2', 'stage3', 'lhotse_prep'."
    )


@hydra.main(version_base=None, config_path=DEFAULT_CONFIG_DIR, config_name="stage1")
def main(cfg: DictConfig) -> None:
    run_from_hydra_config(cfg)


if __name__ == "__main__":
    main()
