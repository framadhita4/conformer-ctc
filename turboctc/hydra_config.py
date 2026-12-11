"""Hydra structured configs, ConfigStore registration, and OmegaConf conversion helpers."""

from dataclasses import dataclass, field, fields
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, TypeVar, get_args, get_origin

from turboctc.config import (
    BaseTrainConfig,
    DistillTrainConfig,
    RobustTrainConfig,
    TurboCTCConfig,
)

T = TypeVar("T")

DEFAULT_CONFIG_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs")
)


@dataclass
class LhotsePrepConfig:
    """Hydra structured config for Lhotse preparation, proxy subsetting, Shar export, and BPE training."""

    action: str = "subset"  # "prepare-gs2", "subset", "to-shar", "train-tokenizer"
    corpus_dir: Optional[str] = None
    output_dir: str = "data/lhotse_gs2"
    languages: Tuple[str, ...] = ("id",)
    num_jobs: int = 1
    write_cuts: bool = True

    cuts_path: Optional[str] = None
    recordings_path: Optional[str] = None
    supervisions_path: Optional[str] = None
    shar_dir: Optional[str] = None
    shard_urls: Optional[str] = None

    output_manifest: str = "data/lhotse_gs2/proxy_150h_cuts.jsonl.gz"
    min_duration_sec: float = 2.0
    max_duration_sec: float = 15.0
    max_hours: Optional[float] = 150.0
    max_cuts: Optional[int] = None
    shuffle: bool = True
    seed: int = 42
    tokenizer_path: Optional[str] = None
    filter_ctc_invalid: bool = False

    audio_format: str = "flac"
    shard_size: int = 1000

    tokenizer_output_prefix: str = "data/lhotse_gs2/spm_id"
    vocab_sizes: Tuple[int, ...] = (2560,)
    max_lines: int = 2_000_000
    num_threads: Optional[int] = None

    # Text normalization, HF Shar export (gs2 / cv / yodas), & Horizon-Labs P&C restoration
    text_mode: str = "lowercase"  # "lowercase" or "pnc"
    numbers_to_words: bool = True
    source: str = "gs2"  # "gs2", "cv", "yodas"
    split: Optional[str] = None
    hf_slice: Optional[str] = None
    max_samples: Optional[int] = None
    yodas_config: str = "id000"
    yodas_require_pnc: bool = False
    cv_source: str = "hf"
    cv_dir: Optional[str] = None
    cv_tsv: str = "validated.tsv"
    cv_hf_repo: str = "fsicoli/common_voice_17_0"
    cv_hf_config: str = "id"
    cv_min_up_votes: int = 1
    cv_max_down_votes: int = 0
    pnc_model: str = "Horizon-Labs/multilingual-punctuation-truecase-small"
    pnc_mode: str = "none"  # "none", "always", or "if_missing"
    pnc_cache_db: Optional[str] = None
    pnc_batch_size: int = 128
    pnc_device: Optional[str] = None
    pnc_dtype: str = "auto"

    # Streaming upload to Hugging Face Dataset Hub (bounded local disk)
    hf_repo: Optional[str] = None
    hf_path_prefix: Optional[str] = None
    delete_after_upload: bool = True
    keep_cuts_local: bool = False
    max_pending_uploads: int = 2
    shard_offset: int = 0
    resume: bool = False

    # Multi-turn speech Shar augmentation (`action="augment-multi-turn"`)
    min_turns: int = 2
    max_turns: int = 4
    min_turn_duration_sec: float = 0.5
    max_turn_duration_sec: float = 10.0
    gap_min_sec: float = 0.15
    gap_max_sec: float = 0.8
    fade_sec: float = 0.005
    normalize_rms: bool = True
    target_rms: float = 0.08
    max_gain_db: float = 18.0
    pool_size: int = 256
    repeat_source: Optional[bool] = None
    max_source_passes: int = 100
    shuffle_shards: bool = True
    balance_alpha: Optional[float] = 0.8
    corpus_weights: Optional[str] = None

    # Basic speech + MUSAN noise Shar augmentation (`action="augment-noise"`)
    musan_dir: Optional[str] = None
    musan_subsets: Tuple[str, ...] = ("noise", "music")
    download_musan: bool = False
    download_dir: Optional[str] = None
    noise_bank: Optional[str] = None
    snr_min_db: float = 0.0
    snr_max_db: float = 20.0
    peak_limit: float = 0.99
    id_prefix: str = "ns"


@dataclass
class Stage1HydraConfig:
    """Root Hydra schema for Stage 1 base CTC training."""

    stage: str = "stage1"
    model: TurboCTCConfig = field(default_factory=TurboCTCConfig)
    train: BaseTrainConfig = field(default_factory=BaseTrainConfig)


@dataclass
class Stage2HydraConfig:
    """Root Hydra schema for Stage 2 LLM knowledge distillation."""

    stage: str = "stage2"
    model: TurboCTCConfig = field(default_factory=TurboCTCConfig)
    distill: DistillTrainConfig = field(default_factory=DistillTrainConfig)
    base: BaseTrainConfig = field(default_factory=BaseTrainConfig)


@dataclass
class Stage3HydraConfig:
    """Root Hydra schema for Stage 3 multi-condition robust fine-tuning."""

    stage: str = "stage3"
    model: TurboCTCConfig = field(default_factory=TurboCTCConfig)
    robust: RobustTrainConfig = field(default_factory=RobustTrainConfig)
    base: BaseTrainConfig = field(default_factory=BaseTrainConfig)


@dataclass
class LhotseHydraConfig:
    """Root Hydra schema for Lhotse data preparation & SentencePiece BPE training."""

    stage: str = "lhotse_prep"
    lhotse: LhotsePrepConfig = field(default_factory=LhotsePrepConfig)


_CONFIGS_REGISTERED = False


def _expects_tuple(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is tuple:
        return True
    if origin is not None:
        return any(_expects_tuple(arg) for arg in get_args(annotation))
    return False


def to_dataclass(cfg_node: Any, cls: Type[T]) -> T:
    """Convert an OmegaConf `DictConfig` (or dataclass) into a clean Python dataclass `cls`."""
    if isinstance(cfg_node, cls):
        return cfg_node

    from omegaconf import OmegaConf

    raw: Dict[str, Any] = (
        OmegaConf.to_container(cfg_node, resolve=True)
        if OmegaConf.is_config(cfg_node)
        else dict(cfg_node)
    )
    kwargs: Dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        val = raw[f.name]
        if isinstance(val, list) and _expects_tuple(f.type):
            val = tuple(val)
        kwargs[f.name] = val
    return cls(**kwargs)


def register_hydra_configs(force: bool = False) -> None:
    """Register TurboCTC structured configs and presets into Hydra's `ConfigStore`."""
    global _CONFIGS_REGISTERED
    if _CONFIGS_REGISTERED and not force:
        return

    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()

    # Root schemas
    cs.store(name="stage1_schema", node=Stage1HydraConfig)
    cs.store(name="stage2_schema", node=Stage2HydraConfig)
    cs.store(name="stage3_schema", node=Stage3HydraConfig)
    cs.store(name="lhotse_prep_schema", node=LhotseHydraConfig)

    # Model group presets
    cs.store(group="model", name="default_schema", node=TurboCTCConfig())
    cs.store(group="model", name="indonesian_41m_schema", node=TurboCTCConfig.indonesian_41m())
    cs.store(group="model", name="indonesian_100m_schema", node=TurboCTCConfig.indonesian_100m())
    cs.store(
        group="model",
        name="indonesian_bpe512_schema",
        node=TurboCTCConfig.indonesian_41m(vocab_size=512),
    )
    cs.store(
        group="model",
        name="indonesian_bpe1024_schema",
        node=TurboCTCConfig.indonesian_41m(vocab_size=1024),
    )
    cs.store(
        group="model",
        name="indonesian_bpe2048_schema",
        node=TurboCTCConfig.indonesian_41m(vocab_size=2048),
    )
    cs.store(
        group="model",
        name="indonesian_bpe2560_schema",
        node=TurboCTCConfig.indonesian_41m(vocab_size=2560),
    )

    # Train (Stage 1) group presets
    cs.store(group="train", name="default_schema", node=BaseTrainConfig())
    cs.store(group="train", name="indonesian_overfit_schema", node=BaseTrainConfig.indonesian_overfit())
    cs.store(group="train", name="indonesian_mini_schema", node=BaseTrainConfig.indonesian_mini_50h())
    cs.store(group="train", name="indonesian_full_schema", node=BaseTrainConfig.indonesian_full())
    cs.store(group="train", name="indonesian_cooldown_schema", node=BaseTrainConfig.indonesian_cooldown())

    # Distill (Stage 2) group presets
    cs.store(group="distill", name="default_schema", node=DistillTrainConfig())
    cs.store(
        group="distill",
        name="indonesian_colab_t4_schema",
        node=DistillTrainConfig.indonesian_colab_t4(),
    )

    # Robust (Stage 3) & base group presets
    cs.store(group="robust", name="default_schema", node=RobustTrainConfig())
    cs.store(group="base", name="default_schema", node=BaseTrainConfig())
    cs.store(group="base", name="indonesian_mini_schema", node=BaseTrainConfig.indonesian_mini_50h())

    # Lhotse prep group
    cs.store(group="lhotse", name="default_schema", node=LhotsePrepConfig())

    _CONFIGS_REGISTERED = True


def compose_hydra_config(
    config_name: str = "stage1",
    overrides: Optional[Sequence[str]] = None,
    config_dir: Optional[str] = None,
):
    """Compose a Hydra `DictConfig` programmatically from `configs/` + CLI-style overrides."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    register_hydra_configs()
    resolved_dir = os.path.abspath(config_dir or DEFAULT_CONFIG_DIR)
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base=None, config_dir=resolved_dir):
        return compose(config_name=config_name, overrides=list(overrides or []))


def is_hydra_argv(argv: Sequence[str]) -> bool:
    """Return True if CLI args use Hydra syntax (`key=val`, `--config-name`, `--multirun`, etc.)."""
    hydra_flags = (
        "--config-name",
        "--config-path",
        "--config-dir",
        "--multirun",
        "-m",
        "--cfg",
        "--info",
        "--resolve",
    )
    for arg in argv:
        if any(arg == flag or arg.startswith(f"{flag}=") for flag in hydra_flags):
            return True
        if not arg.startswith("-") and "=" in arg:
            return True
    return False
