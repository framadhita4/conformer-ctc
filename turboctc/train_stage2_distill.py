"""Stage 2: LLM Knowledge Distillation from Granite-4.1-8B-Base (Section 3.2).

Trains the pre-trained Conformer-CTC encoder jointly with an auxiliary 4-layer, 1024-hidden
AED Transformer decoder (~75M params) sharing the frozen 100K LLM output projection:
  - Combined loss: 0.3 * L_CTC + 0.7 * L_distill (top-10 KL divergence).
  - AdamW over 5 epochs with linear annealing and separate max LRs:
      encoder max LR = 1e-6, AED decoder max LR = 1e-3.
  - Discards the AED decoder at the end and saves only the improved CTC encoder checkpoint.
"""

import os
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from turboctc.config import BaseTrainConfig, DistillTrainConfig, TurboCTCConfig
from turboctc.data import (
    BalancedDurationBatchSampler,
    ManifestDataset,
    SyntheticSmokeDataset,
    collate_ctc_batch,
)
from turboctc.distill import AuxiliaryAEDDecoder, GraniteDistillationWrapper
from turboctc.features import AcousticFrontend, SpecAugment
from turboctc.model import GraniteTurboCTC
from turboctc.optim import (
    build_plateau_linear_scheduler,
    partition_parameters_for_adamw,
)


def train_stage2(
    model_cfg: Optional[TurboCTCConfig] = None,
    distill_cfg: Optional[DistillTrainConfig] = None,
    base_cfg: Optional[BaseTrainConfig] = None,
) -> str:
    model_cfg = model_cfg or TurboCTCConfig()
    distill_cfg = distill_cfg or DistillTrainConfig()
    base_cfg = base_cfg or BaseTrainConfig()

    os.makedirs(distill_cfg.output_dir, exist_ok=True)
    device = torch.device(distill_cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = distill_cfg.use_amp and device.type == "cuda"

    if distill_cfg.stage1_ckpt is not None and os.path.exists(distill_cfg.stage1_ckpt):
        ckpt = torch.load(distill_cfg.stage1_ckpt, map_location="cpu", weights_only=False)
        model_cfg = ckpt.get("model_config", model_cfg)
        encoder = GraniteTurboCTC(model_cfg)
        encoder.load_state_dict(ckpt["model_state_dict"])
    else:
        encoder = GraniteTurboCTC(model_cfg)

    aed_decoder = AuxiliaryAEDDecoder(distill_cfg)
    wrapper = GraniteDistillationWrapper(encoder, aed_decoder, distill_cfg).to(device)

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

    if distill_cfg.smoke_test or distill_cfg.manifest_path is None:
        dataset = SyntheticSmokeDataset(
            num_samples=16,
            sample_rate=model_cfg.sample_rate,
            ctc_vocab_size=model_cfg.vocab_size,
            teacher_vocab_size=distill_cfg.teacher_vocab_size,
            teacher_top_k=distill_cfg.top_k_tokens,
            include_distill=True,
            noise_prob=base_cfg.noise_prob,
        )
        max_dur = 10.0
    else:
        dataset = ManifestDataset(
            manifest_path=distill_cfg.manifest_path,
            sample_rate=model_cfg.sample_rate,
            noise_prob=base_cfg.noise_prob,
            noise_snr_range=base_cfg.noise_snr_range,
        )
        max_dur = base_cfg.max_batch_duration_sec

    steps_per_epoch = distill_cfg.steps_per_epoch or (2 if distill_cfg.smoke_test else None)
    sampler = BalancedDurationBatchSampler(
        records=dataset.records,
        max_batch_duration_sec=max_dur,
        alpha=base_cfg.balance_alpha,
        num_batches=steps_per_epoch,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_ctc_batch, num_workers=0)
    total_steps = distill_cfg.epochs * len(sampler)

    # Separate parameter groups for Encoder (max_lr=1e-6) and AED Decoder (max_lr=1e-3)
    enc_groups = partition_parameters_for_adamw(wrapper.encoder)
    dec_groups = partition_parameters_for_adamw(wrapper.aed_decoder)

    adamw_param_groups = []
    for key, wd in [("decay", distill_cfg.weight_decay), ("no_decay", 0.0)]:
        if enc_groups[key]:
            adamw_param_groups.append(
                {"params": enc_groups[key], "lr": distill_cfg.encoder_max_lr, "weight_decay": wd}
            )
        if dec_groups[key]:
            adamw_param_groups.append(
                {"params": dec_groups[key], "lr": distill_cfg.decoder_max_lr, "weight_decay": wd}
            )

    optimizer = AdamW(
        adamw_param_groups,
        lr=distill_cfg.decoder_max_lr,
        betas=distill_cfg.adamw_betas,
        eps=distill_cfg.adamw_eps,
    )
    scheduler = build_plateau_linear_scheduler(
        optimizer,
        initial_lr=1.0,
        final_lr=0.0,
        total_steps=total_steps,
        plateau_fraction=0.0,
    )

    wrapper.train()
    frontend.train()
    global_step = 0

    for epoch in range(distill_cfg.epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            global_step += 1
            wavs = batch["waveforms"].to(device)
            wav_lens = batch["waveform_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lengths"].to(device)
            teacher_tokens = batch["teacher_tokens"].to(device)
            teacher_lens = batch["teacher_lengths"].to(device)
            teacher_topk_ids = batch["teacher_topk_ids"].to(device)
            teacher_topk_probs = batch["teacher_topk_probs"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                feats, feat_lens = frontend(wavs, wav_lens)
                loss, metrics = wrapper.forward_and_loss(
                    features=feats,
                    feature_lengths=feat_lens,
                    ctc_targets=targets,
                    ctc_target_lengths=target_lens,
                    teacher_tokens=teacher_tokens,
                    teacher_lengths=teacher_lens,
                    teacher_topk_ids=teacher_topk_ids,
                    teacher_topk_probs=teacher_topk_probs,
                )

            loss.backward()
            nn.utils.clip_grad_norm_(wrapper.parameters(), max_norm=distill_cfg.grad_clip_norm)

            optimizer.step()
            scheduler.step()

            if global_step == 1 or global_step % 50 == 0 or global_step == total_steps:
                print(
                    f"[Stage 2] epoch={epoch+1}/{distill_cfg.epochs} step={global_step}/{total_steps} "
                    f"total={metrics['total_loss']:.4f} ctc={metrics['ctc_total']:.4f} "
                    f"distill_kl={metrics['distill_kl']:.4f}",
                    flush=True,
                )

    # Discard AED decoder and export only the CTC encoder weights
    ckpt_path = os.path.join(distill_cfg.output_dir, "stage2_distilled.pt")
    torch.save(
        {
            "model_state_dict": wrapper.encoder.state_dict(),
            "model_config": model_cfg,
            "distill_config": distill_cfg,
        },
        ckpt_path,
    )
    print(f"[Stage 2] Saved distilled CTC checkpoint (AED discarded) to {ckpt_path}", flush=True)
    return ckpt_path


def main() -> None:
    train_stage2(
        model_cfg=TurboCTCConfig(),
        distill_cfg=DistillTrainConfig(),
        base_cfg=BaseTrainConfig(),
    )


if __name__ == "__main__":
    main()
