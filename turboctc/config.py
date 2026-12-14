"""Configuration dataclasses matching Table 1 and Section 3 of the Granite 5.0 TurboCTC paper."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class TurboCTCConfig:
    """Architecture configuration for Granite 5.0 TurboCTC (~470M parameters)."""

    # Acoustic front-end (Section 2 & Table 1 / GraniteSpeech5FeatureExtractor)
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 512
    win_length: int = 400  # 25 ms at 16 kHz
    hop_length: int = 160  # 10 ms -> 100 Hz
    delta_win_length: int = 3
    logmel_floor_db: Optional[float] = 8.0
    frame_stack: int = 2   # 100 Hz -> 50 Hz; (80 logmels + 80 deltas) * 2 = 320
    input_dim: int = 320

    # Conformer backbone (Table 1)
    num_layers: int = 16
    hidden_dim: int = 1024
    num_heads: int = 8
    head_dim: int = 128
    ff_mult: int = 4
    conv_kernel_size: int = 7
    conv_expansion_factor: int = 2
    attention_block_size: int = 128
    max_position_embeddings: int = 512
    subsampling_layers: Tuple[int, ...] = (0, 1)  # First two Conformer blocks (stride=2 -> 12.5 Hz)

    # Chunk-wise hybrid causal streaming (causal depthwise conv + chunk-wise causal attention)
    causal: bool = False
    causal_chunk_size: int = 8  # Post-subsampling chunk size in frames (8 @ 12.5 Hz = 640 ms)
    causal_left_context_chunks: Optional[int] = 15  # (1 + 15) * 8 = 128 frames = 10.24 s; None = unlimited
    causal_max_rel_pos: Optional[int] = 512

    # Self-conditioning & CTC head (Section 2)
    intermediate_layer_idx: int = 7  # 0-indexed 8th layer (middle layer)
    vocab_size: int = 16384          # 16K BPE subword units (ID 0 reserved for CTC blank)
    blank_id: int = 0
    intermediate_ctc_weight: float = 0.2
    final_ctc_weight: float = 0.8

    # Dropout rates (Section 3.1)
    block_dropout: float = 0.1
    ffn_hidden_dropout: float = 0.1
    output_dropout: float = 0.25

    def __post_init__(self) -> None:
        if self.n_fft < self.win_length:
            raise ValueError(f"n_fft ({self.n_fft}) must be >= win_length ({self.win_length})")
        if self.delta_win_length < 3 or self.delta_win_length % 2 == 0:
            raise ValueError(
                f"delta_win_length must be an odd integer >= 3, got {self.delta_win_length}"
            )
        if self.max_position_embeddings < 1:
            raise ValueError(
                f"max_position_embeddings must be >= 1, got {self.max_position_embeddings}"
            )
        if self.causal_chunk_size < 1:
            raise ValueError(f"causal_chunk_size must be >= 1, got {self.causal_chunk_size}")
        if self.causal_left_context_chunks is not None and self.causal_left_context_chunks < 0:
            raise ValueError(
                f"causal_left_context_chunks must be >= 0 or None, got {self.causal_left_context_chunks}"
            )

    @property
    def subsampling_factor(self) -> int:
        return 2 ** len(self.subsampling_layers)

    @property
    def causal_input_chunk_size(self) -> int:
        return self.causal_chunk_size * self.subsampling_factor

    @classmethod
    def _indonesian_preset(
        cls,
        *,
        num_layers: int,
        ff_mult: int,
        intermediate_layer_idx: int,
        vocab_size: int = 2560,
        dropout: float = 0.1,
        causal: bool = False,
        causal_chunk_size: int = 8,
        causal_left_context_chunks: Optional[int] = 15,
        causal_max_rel_pos: Optional[int] = 512,
    ) -> "TurboCTCConfig":
        """Shared builder for CPU-friendly Indonesian Conformer-CTC presets (D=512, 8x64)."""
        return cls(
            num_layers=num_layers,
            hidden_dim=512,
            num_heads=8,
            head_dim=64,
            ff_mult=ff_mult,
            conv_kernel_size=7,
            conv_expansion_factor=2,
            attention_block_size=128,
            max_position_embeddings=512,
            subsampling_layers=(0, 1),
            causal=causal,
            causal_chunk_size=causal_chunk_size,
            causal_left_context_chunks=causal_left_context_chunks,
            causal_max_rel_pos=causal_max_rel_pos,
            intermediate_layer_idx=intermediate_layer_idx,
            vocab_size=vocab_size,
            blank_id=0,
            intermediate_ctc_weight=0.2,
            final_ctc_weight=0.8,
            block_dropout=dropout,
            ffn_hidden_dropout=dropout,
            output_dropout=dropout,
        )

    @classmethod
    def indonesian_41m(
        cls,
        vocab_size: int = 2560,
        dropout: float = 0.1,
        causal: bool = False,
        causal_chunk_size: int = 8,
        causal_left_context_chunks: Optional[int] = 15,
        causal_max_rel_pos: Optional[int] = 512,
    ) -> "TurboCTCConfig":
        """Small Indonesian Conformer-CTC config (10L, D=512, 8x64, ff_mult=2; ~50M with 2x conv)."""
        return cls._indonesian_preset(
            num_layers=10,
            ff_mult=2,
            intermediate_layer_idx=4,
            vocab_size=vocab_size,
            dropout=dropout,
            causal=causal,
            causal_chunk_size=causal_chunk_size,
            causal_left_context_chunks=causal_left_context_chunks,
            causal_max_rel_pos=causal_max_rel_pos,
        )

    @classmethod
    def indonesian_100m(
        cls,
        vocab_size: int = 2560,
        dropout: float = 0.1,
        causal: bool = False,
        causal_chunk_size: int = 8,
        causal_left_context_chunks: Optional[int] = 15,
        causal_max_rel_pos: Optional[int] = 512,
    ) -> "TurboCTCConfig":
        """Base Indonesian Conformer-CTC config (16L, D=512, 8x64, ff_mult=4; ~112M with 2x conv)."""
        return cls._indonesian_preset(
            num_layers=16,
            ff_mult=4,
            intermediate_layer_idx=7,
            vocab_size=vocab_size,
            dropout=dropout,
            causal=causal,
            causal_chunk_size=causal_chunk_size,
            causal_left_context_chunks=causal_left_context_chunks,
            causal_max_rel_pos=causal_max_rel_pos,
        )


@dataclass
class BaseTrainConfig:
    """Stage 1: Base model CTC training configuration (Section 3.1)."""

    # Paths & execution
    manifest_path: Optional[str] = None
    val_manifest_path: Optional[str] = None
    shard_urls: Optional[str] = None
    val_shard_urls: Optional[str] = None
    lhotse_cuts_path: Optional[str] = None
    lhotse_recordings_path: Optional[str] = None
    lhotse_supervisions_path: Optional[str] = None
    lhotse_shar_dir: Optional[str] = None
    val_lhotse_cuts_path: Optional[str] = None
    val_lhotse_shar_dir: Optional[str] = None
    tokenizer_path: Optional[str] = None
    output_dir: str = "checkpoints/stage1"
    total_steps: Optional[int] = None
    use_amp: bool = True
    amp_dtype: str = "fp16"  # "fp16" ("16-mixed"), "bf16" ("bf16-mixed"), "fp32" ("32-true"), or "auto"
    device: Optional[str] = None
    strategy: str = "auto"  # Lightning Fabric strategy ("auto", "ddp", etc.)
    smoke_test: bool = False
    mode: str = "full"  # "overfit", "mini", "full", "cooldown"
    resume_from: Optional[str] = None  # None, "auto" (output_dir/last.pt), or explicit checkpoint path

    # Data & batching
    max_batch_duration_sec: float = 448.0
    grad_accum_steps: int = 1
    balance_alpha: float = 0.8
    min_duration_sec: float = 0.5
    max_duration_sec: float = 25.0
    filter_ctc_invalid: bool = True
    ctc_max_length_ratio: float = 0.75
    use_bucketed_sampler: bool = True
    num_workers: int = 0
    pin_memory: bool = True
    shuffle_buffer_size: int = 1000
    bucket_pool_size: int = 512
    lhotse_num_buckets: int = 10
    lhotse_buffer_size: int = 20000
    lhotse_shuffle_shards: bool = True
    lhotse_corpus_weights: Optional[str] = None
    text_mode: str = "lowercase"  # "lowercase" or "pnc" (preserve punctuation & capitalization)
    numbers_to_words: Optional[bool] = None  # None -> True for "pnc", False for "lowercase"

    # Gate 2: Single-batch overfit settings
    overfit_steps: int = 300
    overfit_batch_size: int = 16

    # Optimizer & LR schedule (MuonP with PolarExpress + hybrid AdamW)
    optimizer: str = "muonp"  # "muonp" or "adamw"
    initial_lr: float = 5e-5
    max_lr: float = 5e-4
    final_lr: float = 1.5e-7
    warmup_steps: int = 177_000
    anneal_steps: int = 1_710_000
    warmup_strategy: str = "onecycle"  # "linear" (linear warmup + decay) or "onecycle"
    anneal_strategy: str = "linear"  # "linear" or "cos"
    weight_decay: float = 0.01
    grad_clip_norm: float = 10.0
    adamw_betas: Tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    muon_lr: Optional[float] = None
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_polar_express_steps: int = 5
    muon_adjust_lr: str = "match_rms_adamw"
    muon_weight_decay: Optional[float] = None

    # Monitoring, evaluation, & checkpointing
    log_every_steps: int = 50
    eval_every_steps: int = 250
    save_every_steps: int = 500
    num_fixed_dev_samples: int = 3
    use_tensorboard: bool = False
    use_comet: bool = False
    comet_project: str = "turboctc-id"
    comet_workspace: Optional[str] = None
    comet_experiment_key: Optional[str] = None

    # SpecAugment (Section 3.1)
    spec_augment_enabled: bool = True
    spec_augment_warmup_steps: int = 0
    freq_mask_max: int = 15
    freq_mask_num_choices: Tuple[int, ...] = (1, 2)
    freq_mask_skip_prob: float = 0.10
    time_mask_max: int = 24
    time_mask_max_ratio: float = 0.03125
    time_mask_width_ratio: Optional[float] = None
    time_mask_num_range: Optional[Tuple[int, int]] = None

    # Waveform noise augmentation (Section 3.1)
    noise_prob: float = 0.25
    noise_snr_range: Tuple[float, float] = (-5.0, 20.0)

    # Monitoring, evaluation, & Kaggle checkpoint survival
    log_every_steps: int = 50
    eval_every_steps: int = 500
    save_every_steps: int = 1000
    num_fixed_dev_samples: int = 3
    use_tensorboard: bool = False
    use_comet: bool = False
    comet_project: str = "turboctc-id"
    comet_workspace: Optional[str] = None
    comet_experiment_key: Optional[str] = None
    early_stop_patience: Optional[int] = None
    abort_on_blank_collapse_step: Optional[int] = None
    blank_collapse_threshold: float = 0.99
    blank_collapse_window: int = 50

    @classmethod
    def indonesian_overfit(cls, **overrides) -> "BaseTrainConfig":
        """Gate 2: Single-batch overfit test (dropout=0, SpecAugment off, 500 steps)."""
        cfg = cls(
            mode="overfit",
            total_steps=500,
            overfit_steps=500,
            overfit_batch_size=16,
            max_batch_duration_sec=160.0,
            grad_accum_steps=1,
            initial_lr=5e-5,
            max_lr=5e-4,
            final_lr=1e-6,
            warmup_steps=50,
            anneal_steps=450,
            anneal_strategy="cos",
            grad_clip_norm=5.0,
            spec_augment_enabled=False,
            noise_prob=0.0,
            num_workers=2,
            log_every_steps=25,
            eval_every_steps=100,
            save_every_steps=500,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def indonesian_mini_50h(cls, **overrides) -> "BaseTrainConfig":
        """Gate 3: 50-hour validation mini-run on Kaggle T4 (moderate SpecAugment, linear warmup + cosine decay)."""
        cfg = cls(
            mode="mini",
            max_batch_duration_sec=150.0,
            grad_accum_steps=3,
            initial_lr=2e-5,
            max_lr=2e-4,
            final_lr=1e-6,
            warmup_steps=1500,
            anneal_steps=8_500,
            warmup_strategy="linear",
            anneal_strategy="cos",
            grad_clip_norm=2.0,
            ctc_max_length_ratio=0.75,
            spec_augment_enabled=True,
            spec_augment_warmup_steps=500,
            freq_mask_max=20,
            freq_mask_num_choices=(1, 2),
            freq_mask_skip_prob=0.10,
            time_mask_max=60,
            time_mask_width_ratio=0.04,
            time_mask_num_range=(1, 3),
            noise_prob=0.10,
            num_workers=2,
            log_every_steps=100,
            eval_every_steps=250,
            save_every_steps=500,
            abort_on_blank_collapse_step=2000,
            blank_collapse_threshold=0.99,
            blank_collapse_window=50,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def indonesian_full(cls, **overrides) -> "BaseTrainConfig":
        """Gate 4: Full GigaSpeech2 Indonesian run with shard streaming & auto-checkpointing."""
        cfg = cls(
            mode="full",
            max_batch_duration_sec=150.0,
            grad_accum_steps=6,
            initial_lr=3e-5,
            max_lr=2.5e-4,
            final_lr=1e-6,
            warmup_steps=3_000,
            anneal_steps=97_000,
            warmup_strategy="linear",
            anneal_strategy="cos",
            grad_clip_norm=1.5,
            ctc_max_length_ratio=0.75,
            spec_augment_enabled=True,
            spec_augment_warmup_steps=2500,
            freq_mask_max=20,
            freq_mask_num_choices=(1, 2),
            freq_mask_skip_prob=0.10,
            time_mask_max=80,
            time_mask_width_ratio=0.04,
            time_mask_num_range=(1, 4),
            noise_prob=0.15,
            num_workers=2,
            log_every_steps=100,
            eval_every_steps=500,
            save_every_steps=1000,
            resume_from="auto",
            abort_on_blank_collapse_step=2000,
            blank_collapse_threshold=0.99,
            blank_collapse_window=50,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def indonesian_cooldown(cls, **overrides) -> "BaseTrainConfig":
        """Optional Gate 4 final polish: cooldown on refined split with low LR & light SpecAugment."""
        cfg = cls(
            mode="cooldown",
            max_batch_duration_sec=150.0,
            grad_accum_steps=3,
            initial_lr=1e-5,
            max_lr=1e-5,
            final_lr=1e-7,
            warmup_steps=400,
            anneal_steps=9_600,
            anneal_strategy="linear",
            grad_clip_norm=5.0,
            spec_augment_enabled=True,
            freq_mask_max=15,
            freq_mask_num_choices=(1,),
            freq_mask_skip_prob=0.25,
            time_mask_max=40,
            time_mask_width_ratio=0.025,
            time_mask_num_range=(1, 2),
            noise_prob=0.0,
            num_workers=2,
            log_every_steps=100,
            eval_every_steps=500,
            save_every_steps=1000,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class DistillTrainConfig:
    """Stage 2: LLM knowledge distillation configuration (Section 3.2)."""

    # Paths & execution
    stage1_ckpt: Optional[str] = None
    manifest_path: Optional[str] = None
    val_manifest_path: Optional[str] = None
    shard_urls: Optional[str] = None
    val_shard_urls: Optional[str] = None
    lhotse_cuts_path: Optional[str] = None
    lhotse_recordings_path: Optional[str] = None
    lhotse_supervisions_path: Optional[str] = None
    lhotse_shar_dir: Optional[str] = None
    val_lhotse_cuts_path: Optional[str] = None
    val_lhotse_shar_dir: Optional[str] = None
    tokenizer_path: Optional[str] = None
    teacher_topk_path: Optional[str] = None
    teacher_head_path: Optional[str] = None
    teacher_model_name: str = "Qwen/Qwen3-1.7B"
    output_dir: str = "checkpoints/stage2"
    steps_per_epoch: Optional[int] = None
    use_amp: bool = True
    amp_dtype: str = "fp16"  # "fp16" ("16-mixed"), "bf16" ("bf16-mixed"), "fp32" ("32-true"), or "auto"
    device: Optional[str] = None
    strategy: str = "auto"  # Lightning Fabric strategy ("auto", "ddp", etc.)
    smoke_test: bool = False
    resume_from: Optional[str] = None  # None, "auto" (output_dir/last.pt), or explicit checkpoint path

    # Data & batching
    max_batch_duration_sec: float = 448.0
    grad_accum_steps: int = 1
    balance_alpha: float = 0.8
    min_duration_sec: float = 0.5
    max_duration_sec: float = 25.0
    filter_ctc_invalid: bool = True
    ctc_max_length_ratio: float = 0.75
    use_bucketed_sampler: bool = True
    num_workers: int = 0
    pin_memory: bool = True
    shuffle_buffer_size: int = 1000
    bucket_pool_size: int = 512
    lhotse_num_buckets: int = 10
    lhotse_buffer_size: int = 20000
    lhotse_shuffle_shards: bool = True
    lhotse_corpus_weights: Optional[str] = None
    text_mode: str = "auto"  # "auto" (inherit from stage1_ckpt, else "lowercase"), "lowercase", or "pnc"
    numbers_to_words: Optional[bool] = None

    # Auxiliary AED Transformer decoder & teacher dimensions
    decoder_layers: int = 4
    decoder_dim: int = 1024
    decoder_heads: int = 8
    decoder_ff_mult: int = 4
    decoder_dropout: float = 0.1
    encoder_dim: Optional[int] = None
    teacher_vocab_size: int = 151_936  # Qwen3 vocab size
    teacher_hidden_size: Optional[int] = None  # e.g. 2048 for Qwen3-1.7B, 3072 for Granite 3B
    top_k_tokens: int = 10

    # Optimization (MuonP + hybrid AdamW)
    optimizer: str = "muonp"  # "muonp" or "adamw"
    epochs: int = 5
    encoder_max_lr: float = 1e-6
    decoder_max_lr: float = 1e-3
    min_lr: float = 1e-8
    ctc_loss_weight: float = 0.3
    distill_loss_weight: float = 0.7
    weight_decay: float = 0.01
    grad_clip_norm: float = 10.0
    adamw_betas: Tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    muon_lr: Optional[float] = None
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_polar_express_steps: int = 5
    muon_adjust_lr: str = "match_rms_adamw"
    muon_weight_decay: Optional[float] = None

    # Monitoring, evaluation, & checkpointing
    log_every_steps: int = 50
    eval_every_steps: int = 250
    save_every_steps: int = 500
    num_fixed_dev_samples: int = 3
    use_tensorboard: bool = False
    use_comet: bool = False
    comet_project: str = "turboctc-id"
    comet_workspace: Optional[str] = None
    comet_experiment_key: Optional[str] = None

    # Monitoring, evaluation, & checkpointing
    log_every_steps: int = 50
    eval_every_steps: int = 250
    save_every_steps: int = 500
    num_fixed_dev_samples: int = 3
    use_tensorboard: bool = False
    use_comet: bool = False
    comet_project: str = "turboctc-id"
    comet_workspace: Optional[str] = None
    comet_experiment_key: Optional[str] = None

    @classmethod
    def indonesian_colab_t4(cls, **overrides) -> "DistillTrainConfig":
        """Stage 2 preset tuned for Indonesian Conformer-CTC + Qwen3-1.7B teacher on Colab/Kaggle T4."""
        cfg = cls(
            teacher_model_name="Qwen/Qwen3-1.7B",
            decoder_layers=4,
            decoder_dim=512,
            decoder_heads=8,
            decoder_ff_mult=4,
            decoder_dropout=0.1,
            encoder_dim=512,
            teacher_vocab_size=151_936,
            teacher_hidden_size=2048,
            max_batch_duration_sec=240.0,
            grad_accum_steps=2,
            amp_dtype="fp16",
            resume_from="auto",
            num_workers=2,
            epochs=3,
            encoder_max_lr=1e-5,
            decoder_max_lr=1e-3,
            grad_clip_norm=5.0,
            log_every_steps=50,
            eval_every_steps=250,
            save_every_steps=250,
            text_mode="pnc",
            numbers_to_words=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class RobustTrainConfig:
    """Stage 3: Multi-condition robust fine-tuning & interpolation (Section 3.3)."""

    # Paths & execution
    stage2_ckpt: Optional[str] = None
    manifest_path: Optional[str] = None
    val_manifest_path: Optional[str] = None
    val_shard_urls: Optional[str] = None
    lhotse_cuts_path: Optional[str] = None
    lhotse_recordings_path: Optional[str] = None
    lhotse_supervisions_path: Optional[str] = None
    lhotse_shar_dir: Optional[str] = None
    val_lhotse_cuts_path: Optional[str] = None
    val_lhotse_shar_dir: Optional[str] = None
    tokenizer_path: Optional[str] = None
    noise_bank_path: Optional[str] = None
    rir_bank_path: Optional[str] = None
    output_dir: str = "checkpoints/stage3"
    total_steps: Optional[int] = None
    use_amp: bool = True
    amp_dtype: str = "auto"  # "fp16" ("16-mixed"), "bf16" ("bf16-mixed"), "fp32" ("32-true"), or "auto"
    device: Optional[str] = None
    strategy: str = "auto"  # Lightning Fabric strategy ("auto", "ddp", etc.)
    smoke_test: bool = False
    resume_from: Optional[str] = None  # None, "auto" (output_dir/last.pt), or explicit checkpoint path

    epochs: int = 1
    initial_lr: float = 1e-5
    final_lr: float = 1e-7
    plateau_fraction: float = 0.1  # "after a short initial plateau"
    balance_alpha: float = 0.9
    max_batch_duration_sec: float = 448.0
    min_duration_sec: float = 0.5
    max_duration_sec: float = 25.0
    filter_ctc_invalid: bool = True
    ctc_max_length_ratio: float = 0.75
    num_workers: int = 0
    pin_memory: bool = True
    lhotse_num_buckets: int = 10
    lhotse_buffer_size: int = 20000
    lhotse_shuffle_shards: bool = True
    lhotse_corpus_weights: Optional[str] = None
    text_mode: str = "auto"  # "auto" (inherit from stage2_ckpt, else "lowercase"), "lowercase", or "pnc"
    numbers_to_words: Optional[bool] = None

    # Paired clean/distorted loss weight & parameter interpolation
    distorted_loss_weight: float = 0.5  # w = 0.5
    interpolation_gamma: float = 0.4    # theta_interp = (1 - gamma) * theta_0 + gamma * theta_r

    # Perturbation probabilities & ranges
    speed_factors: Tuple[float, ...] = field(default=(0.8, 0.9, 1.0, 1.1, 1.2))
    noise_prob: float = 0.25
    noise_snr_range: Tuple[float, float] = (-5.0, 20.0)
    reverb_prob: float = 0.50
    bandwidth_prob: float = 0.30
    codec_prob: float = 0.15

    # Retained optimizer settings from base training (MuonP + hybrid AdamW)
    optimizer: str = "muonp"  # "muonp" or "adamw"
    weight_decay: float = 0.01
    grad_clip_norm: float = 10.0
    adamw_betas: Tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    muon_lr: Optional[float] = None
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_polar_express_steps: int = 5
    muon_adjust_lr: str = "match_rms_adamw"
    muon_weight_decay: Optional[float] = None

    # Monitoring, evaluation, & checkpointing
    log_every_steps: int = 50
    eval_every_steps: int = 250
    save_every_steps: int = 500
    num_fixed_dev_samples: int = 3
    use_tensorboard: bool = False
    use_comet: bool = False
    comet_project: str = "turboctc-id"
    comet_workspace: Optional[str] = None
    comet_experiment_key: Optional[str] = None
