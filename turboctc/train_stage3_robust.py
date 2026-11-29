"""Stage 3: Multi-Condition Robust Fine-Tuning & Parameter Interpolation (Section 3.3).

Trains on paired clean (x_c) and distorted (x_d) views with weighted CTC loss:
  L_robust(theta; x, y) = (1 - w) * L_CTC(theta; x_c, y) + w * L_CTC(theta; x_d, y), w = 0.5
over 1 epoch with balanced sampling (alpha = 0.9), initial LR 1e-5 -> 1e-7 after plateau,
followed by parameter interpolation:
  theta_interp = (1 - gamma) * theta_0 + gamma * theta_r, gamma = 0.4
"""

import copy
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from turboctc.augment import RobustDistortionPipeline
from turboctc.config import BaseTrainConfig, RobustTrainConfig, TurboCTCConfig
from turboctc.data import (
    BalancedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    collate_robust_pair_batch,
)
from turboctc.features import AcousticFrontend, SpecAugment
from turboctc.model import GraniteTurboCTC
from turboctc.optim import (
    build_plateau_linear_scheduler,
    partition_parameters_for_adamw,
)


def interpolate_state_dicts(
    theta_0: Dict[str, torch.Tensor],
    theta_r: Dict[str, torch.Tensor],
    gamma: float = 0.4,
) -> Dict[str, torch.Tensor]:
    """Compute theta_interp = (1 - gamma) * theta_0 + gamma * theta_r (Eq. 2)."""
    interp: Dict[str, torch.Tensor] = {}
    for key, val_0 in theta_0.items():
        val_r = theta_r[key]
        if torch.is_floating_point(val_0):
            interp[key] = ((1.0 - gamma) * val_0.float() + gamma * val_r.float()).to(val_0.dtype)
        else:
            # Non-floating buffers (e.g., BatchNorm num_batches_tracked)
            interp[key] = val_r.clone()
    return interp


def train_stage3(
    model_cfg: Optional[TurboCTCConfig] = None,
    robust_cfg: Optional[RobustTrainConfig] = None,
    base_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    model_cfg = model_cfg or TurboCTCConfig()
    robust_cfg = robust_cfg or RobustTrainConfig()
    base_cfg = base_cfg or BaseTrainConfig()

    os.makedirs(robust_cfg.output_dir, exist_ok=True)
    device = torch.device(robust_cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = robust_cfg.use_amp and device.type == "cuda"

    if robust_cfg.stage2_ckpt is not None and os.path.exists(robust_cfg.stage2_ckpt):
        ckpt = torch.load(robust_cfg.stage2_ckpt, map_location="cpu", weights_only=False)
        model_cfg = ckpt.get("model_config", model_cfg)
        model = GraniteTurboCTC(model_cfg)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = GraniteTurboCTC(model_cfg)

    # Save pre-adaptation weights theta_0 on CPU for final interpolation
    theta_0 = copy.deepcopy(model.state_dict())
    model = model.to(device)

    spec_aug = SpecAugment(
        freq_mask_max=base_cfg.freq_mask_max,
        freq_mask_num_choices=base_cfg.freq_mask_num_choices,
        freq_mask_skip_prob=base_cfg.freq_mask_skip_prob,
        time_mask_max=base_cfg.time_mask_max,
        time_mask_max_ratio=base_cfg.time_mask_max_ratio,
    )
    frontend = AcousticFrontend(
        sample_rate=model_cfg.sample_rate,
        n_mels=model_cfg.n_mels,
        n_fft=model_cfg.n_fft,
        win_length=model_cfg.win_length,
        hop_length=model_cfg.hop_length,
        frame_stack=model_cfg.frame_stack,
        spec_augment=spec_aug,
        causal=model_cfg.causal,
    ).to(device)

    distortion_pipeline = RobustDistortionPipeline(
        sample_rate=model_cfg.sample_rate,
        speed_factors=robust_cfg.speed_factors,
        noise_prob=robust_cfg.noise_prob,
        noise_snr_range=robust_cfg.noise_snr_range,
        reverb_prob=robust_cfg.reverb_prob,
        bandwidth_prob=robust_cfg.bandwidth_prob,
        codec_prob=robust_cfg.codec_prob,
    )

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
        )
        max_dur = robust_cfg.max_batch_duration_sec

    configured_steps = robust_cfg.total_steps or (4 if robust_cfg.smoke_test else None)
    sampler = BalancedDurationBatchSampler(
        records=dataset.records,
        max_batch_duration_sec=max_dur,
        alpha=robust_cfg.balance_alpha,
        num_batches=configured_steps,
    )
    loader = DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collate_robust_pair_batch, num_workers=0
    )
    steps_target = robust_cfg.epochs * len(sampler)

    groups = partition_parameters_for_adamw(model)
    adamw_groups = []
    if groups["decay"]:
        adamw_groups.append({"params": groups["decay"], "weight_decay": robust_cfg.weight_decay})
    if groups["no_decay"]:
        adamw_groups.append({"params": groups["no_decay"], "weight_decay": 0.0})
    optimizer = AdamW(
        adamw_groups,
        lr=robust_cfg.initial_lr,
        betas=robust_cfg.adamw_betas,
        eps=robust_cfg.adamw_eps,
    )

    scheduler = build_plateau_linear_scheduler(
        optimizer,
        initial_lr=robust_cfg.initial_lr,
        final_lr=robust_cfg.final_lr,
        total_steps=steps_target,
        plateau_fraction=robust_cfg.plateau_fraction,
    )

    model.train()
    frontend.train()
    w = robust_cfg.distorted_loss_weight
    step = 0

    for epoch in range(robust_cfg.epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            step += 1
            clean_wavs = batch["clean_waveforms"].to(device)
            clean_lens = batch["clean_lengths"].to(device)
            dist_wavs = batch["distorted_waveforms"].to(device)
            dist_lens = batch["distorted_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lengths"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                clean_feats, clean_feat_lens = frontend(clean_wavs, clean_lens)
                dist_feats, dist_feat_lens = frontend(dist_wavs, dist_lens)

                out_clean = model(clean_feats, feature_lengths=clean_feat_lens)
                out_dist = model(dist_feats, feature_lengths=dist_feat_lens)

                loss_clean, _ = model.compute_ctc_loss(out_clean, targets, target_lens)
                loss_dist, _ = model.compute_ctc_loss(out_dist, targets, target_lens)
                loss = (1.0 - w) * loss_clean + w * loss_dist

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=robust_cfg.grad_clip_norm)

            optimizer.step()
            scheduler.step()

            if step == 1 or step % 50 == 0 or step == steps_target:
                print(
                    f"[Stage 3] step={step}/{steps_target} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"robust_loss={loss.item():.4f} (clean={loss_clean.item():.4f}, "
                    f"dist={loss_dist.item():.4f})",
                    flush=True,
                )

    # Parameter interpolation: theta_interp = (1 - gamma) * theta_0 + gamma * theta_r
    theta_r = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    theta_interp = interpolate_state_dicts(theta_0, theta_r, gamma=robust_cfg.interpolation_gamma)
    model.load_state_dict(theta_interp)

    ckpt_path = os.path.join(robust_cfg.output_dir, "stage3_robust_interp.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg,
            "robust_config": robust_cfg,
        },
        ckpt_path,
    )
    print(
        f"[Stage 3] Saved interpolated checkpoint (gamma={robust_cfg.interpolation_gamma}) to {ckpt_path}",
        flush=True,
    )
    return ckpt_path


def main() -> None:
    train_stage3(
        model_cfg=TurboCTCConfig(),
        robust_cfg=RobustTrainConfig(),
        base_cfg=BaseTrainConfig(),
    )


if __name__ == "__main__":
    main()
