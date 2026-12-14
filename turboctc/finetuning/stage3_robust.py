"""Stage 3: Multi-Condition Robust Fine-Tuning & Parameter Interpolation (Section 3.3)."""

import copy
import os
from typing import Optional

import lightning.fabric as lf
import torch
from torch.utils.data import DataLoader

from turboctc.augmentation.waveform import RobustDistortionPipeline
from turboctc.config import BaseTrainConfig, RobustTrainConfig, TurboCTCConfig
from turboctc.hydra_config import DEFAULT_CONFIG_DIR, register_hydra_configs, to_dataclass
from turboctc.data import (
    BalancedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    build_lhotse_dataloader,
    collate_robust_pair_batch,
    has_lhotse_source,
)
from turboctc.finetuning.interpolation import interpolate_state_dicts
from turboctc.models import GraniteTurboCTC
from turboctc.preprocessing.audio import load_audio_bank
from turboctc.preprocessing.text import IndonesianBPETokenizer
from turboctc.training.checkpoint import load_checkpoint
from turboctc.training.optim import (
    build_optimizer,
    build_plateau_linear_scheduler,
)
from turboctc.training.runtime import (
    build_frontend,
    create_fabric,
    enable_line_buffering,
    launch_fabric,
    log,
    resolve_text_mode_from_checkpoint,
    unwrap_module,
)


def train_stage3(
    model_cfg: Optional[TurboCTCConfig] = None,
    robust_cfg: Optional[RobustTrainConfig] = None,
    base_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    """Run Stage 3 paired clean/distorted robust fine-tuning + parameter interpolation via Lightning Fabric."""
    enable_line_buffering()
    model_cfg = copy.deepcopy(model_cfg or TurboCTCConfig())
    robust_cfg = copy.deepcopy(robust_cfg or RobustTrainConfig())
    base_cfg = copy.deepcopy(base_cfg or BaseTrainConfig())

    fabric = create_fabric(
        device_arg=robust_cfg.device,
        use_amp=robust_cfg.use_amp,
        amp_dtype=robust_cfg.amp_dtype,
        strategy=robust_cfg.strategy,
    )

    def _run_stage3(fabric: lf.Fabric) -> str:
        nonlocal model_cfg
        is_main = fabric.is_global_zero
        rank = fabric.global_rank
        world_size = fabric.world_size
        device = fabric.device

        if is_main:
            os.makedirs(robust_cfg.output_dir, exist_ok=True)
        fabric.barrier()

        stage2_payload = None
        if robust_cfg.stage2_ckpt is not None and os.path.exists(robust_cfg.stage2_ckpt):
            stage2_payload = load_checkpoint(fabric, robust_cfg.stage2_ckpt)
            model_cfg = copy.deepcopy(stage2_payload.get("model_config", model_cfg))
            raw_model = GraniteTurboCTC(model_cfg)
            raw_model.load_state_dict(stage2_payload["model_state_dict"])
        else:
            raw_model = GraniteTurboCTC(model_cfg)

        resolve_text_mode_from_checkpoint(
            robust_cfg,
            stage2_payload,
            stage_label="Stage 3",
            is_main=is_main,
        )

        theta_0 = copy.deepcopy(raw_model.state_dict())

        frontend, _ = build_frontend(model_cfg, base_cfg, device, include_spec_augment=True)
        frontend = fabric.to_device(frontend)

        noise_bank = (
            load_audio_bank(robust_cfg.noise_bank_path, target_sr=model_cfg.sample_rate)
            if robust_cfg.noise_bank_path
            else None
        )
        rir_bank = (
            load_audio_bank(robust_cfg.rir_bank_path, target_sr=model_cfg.sample_rate)
            if robust_cfg.rir_bank_path
            else None
        )

        distortion_pipeline = RobustDistortionPipeline(
            sample_rate=model_cfg.sample_rate,
            speed_factors=robust_cfg.speed_factors,
            noise_prob=robust_cfg.noise_prob,
            noise_snr_range=robust_cfg.noise_snr_range,
            reverb_prob=robust_cfg.reverb_prob,
            bandwidth_prob=robust_cfg.bandwidth_prob,
            codec_prob=robust_cfg.codec_prob,
            noise_bank=noise_bank,
            rir_bank=rir_bank,
        )

        configured_steps = robust_cfg.total_steps or (4 if robust_cfg.smoke_test else None)
        tokenizer = (
            IndonesianBPETokenizer(robust_cfg.tokenizer_path, blank_id=model_cfg.blank_id)
            if robust_cfg.tokenizer_path
            else None
        )

        if not robust_cfg.smoke_test and has_lhotse_source(robust_cfg, val=False):
            loader, sampler = build_lhotse_dataloader(
                cuts_path=robust_cfg.lhotse_cuts_path,
                recordings_path=robust_cfg.lhotse_recordings_path,
                supervisions_path=robust_cfg.lhotse_supervisions_path,
                shar_dir=robust_cfg.lhotse_shar_dir,
                sample_rate=model_cfg.sample_rate,
                max_duration=robust_cfg.max_batch_duration_sec,
                min_duration_sec=robust_cfg.min_duration_sec,
                max_duration_sec=robust_cfg.max_duration_sec,
                filter_ctc_invalid=robust_cfg.filter_ctc_invalid,
                max_ctc_length_ratio=robust_cfg.ctc_max_length_ratio,
                tokenizer=tokenizer,
                robust_pipeline=distortion_pipeline,
                num_buckets=robust_cfg.lhotse_num_buckets,
                buffer_size=robust_cfg.lhotse_buffer_size,
                shuffle=True,
                shuffle_shards=robust_cfg.lhotse_shuffle_shards,
                num_workers=robust_cfg.num_workers,
                pin_memory=(device.type == "cuda"),
                rank=rank,
                world_size=world_size,
                text_mode=robust_cfg.text_mode,
                numbers_to_words=robust_cfg.numbers_to_words,
                balance_alpha=robust_cfg.balance_alpha,
                corpus_weights=robust_cfg.lhotse_corpus_weights,
            )
            batches_per_epoch = configured_steps or max(1, sum(1 for _ in sampler))
            steps_target = robust_cfg.epochs * batches_per_epoch
        else:
            if robust_cfg.smoke_test or robust_cfg.manifest_path is None:
                dataset = SyntheticSmokeDataset(
                    num_samples=16,
                    sample_rate=model_cfg.sample_rate,
                    ctc_vocab_size=model_cfg.vocab_size,
                    robust_pipeline=distortion_pipeline,
                )
                max_dur = 10.0
            else:
                dataset = ManifestDataset(
                    manifest_path=robust_cfg.manifest_path,
                    sample_rate=model_cfg.sample_rate,
                    robust_pipeline=distortion_pipeline,
                    tokenizer=tokenizer,
                    text_mode=robust_cfg.text_mode,
                    numbers_to_words=robust_cfg.numbers_to_words,
                )
                max_dur = robust_cfg.max_batch_duration_sec

            sampler = BalancedDurationBatchSampler(
                records=dataset.records,
                max_batch_duration_sec=max_dur,
                alpha=robust_cfg.balance_alpha,
                num_batches=configured_steps,
                rank=rank,
                world_size=world_size,
            )
            loader = DataLoader(
                dataset, batch_sampler=sampler, collate_fn=collate_robust_pair_batch, num_workers=0
            )
            steps_target = robust_cfg.epochs * len(sampler)

        optimizer = build_optimizer(
            raw_model,
            optimizer_type=robust_cfg.optimizer,
            lr=robust_cfg.initial_lr,
            weight_decay=robust_cfg.weight_decay,
            adamw_betas=robust_cfg.adamw_betas,
            adamw_eps=robust_cfg.adamw_eps,
            muon_lr=robust_cfg.muon_lr,
            muon_momentum=robust_cfg.muon_momentum,
            muon_nesterov=robust_cfg.muon_nesterov,
            muon_polar_express_steps=robust_cfg.muon_polar_express_steps,
            muon_adjust_lr=robust_cfg.muon_adjust_lr,
            muon_weight_decay=robust_cfg.muon_weight_decay,
        )

        scheduler = build_plateau_linear_scheduler(
            optimizer,
            initial_lr=robust_cfg.initial_lr,
            final_lr=robust_cfg.final_lr,
            total_steps=steps_target,
            plateau_fraction=robust_cfg.plateau_fraction,
        )

        model, optimizer = fabric.setup(raw_model, optimizer)
        loader = fabric.setup_dataloaders(loader, use_distributed_sampler=False)
        unwrapped_model = unwrap_module(model)

        model.train()
        frontend.train()
        w = robust_cfg.distorted_loss_weight
        step = 0

        for epoch in range(robust_cfg.epochs):
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            for batch in loader:
                if step >= steps_target:
                    break
                step += 1
                clean_wavs = batch["clean_waveforms"]
                clean_lens = batch["clean_lengths"]
                dist_wavs = batch["distorted_waveforms"]
                dist_lens = batch["distorted_lengths"]
                targets = batch["targets"]
                target_lens = batch["target_lengths"]

                optimizer.zero_grad(set_to_none=True)

                with fabric.autocast():
                    clean_feats, clean_feat_lens = frontend(clean_wavs, clean_lens)
                    dist_feats, dist_feat_lens = frontend(dist_wavs, dist_lens)

                    out_clean = model(clean_feats, feature_lengths=clean_feat_lens)
                    out_dist = model(dist_feats, feature_lengths=dist_feat_lens)

                    loss_clean, _ = unwrapped_model.compute_ctc_loss(out_clean, targets, target_lens)
                    loss_dist, _ = unwrapped_model.compute_ctc_loss(out_dist, targets, target_lens)
                    loss = (1.0 - w) * loss_clean + w * loss_dist

                fabric.backward(loss)
                fabric.clip_gradients(
                    model,
                    optimizer,
                    max_norm=robust_cfg.grad_clip_norm,
                    error_if_nonfinite=False,
                )
                optimizer.step()
                scheduler.step()

                if is_main and (step == 1 or step % 50 == 0 or step == steps_target):
                    log(
                        f"[Stage 3] step={step}/{steps_target} lr={optimizer.param_groups[0]['lr']:.2e} "
                        f"robust_loss={loss.item():.4f} (clean={loss_clean.item():.4f}, "
                        f"dist={loss_dist.item():.4f})"
                    )

        theta_r = {k: v.detach().cpu() for k, v in unwrapped_model.state_dict().items()}
        theta_interp = interpolate_state_dicts(theta_0, theta_r, gamma=robust_cfg.interpolation_gamma)
        unwrapped_model.load_state_dict(theta_interp)

        ckpt_path = os.path.join(robust_cfg.output_dir, "stage3_robust_interp.pt")
        fabric.save(
            ckpt_path,
            {
                "model_state_dict": unwrapped_model,
                "model_config": model_cfg,
                "robust_config": robust_cfg,
            },
        )
        if is_main:
            log(f"[Stage 3] Saved interpolated checkpoint (gamma={robust_cfg.interpolation_gamma}) to {ckpt_path}")
        return ckpt_path

    return launch_fabric(fabric, _run_stage3)


def main() -> None:
    import hydra

    register_hydra_configs()

    @hydra.main(version_base=None, config_path=DEFAULT_CONFIG_DIR, config_name="stage3")
    def _run(cfg) -> None:
        train_stage3(
            model_cfg=to_dataclass(cfg.model, TurboCTCConfig),
            robust_cfg=to_dataclass(cfg.robust, RobustTrainConfig),
            base_cfg=to_dataclass(cfg.base, BaseTrainConfig),
        )

    _run()


if __name__ == "__main__":
    main()
