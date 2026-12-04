"""Joint encoder + auxiliary AED decoder wrapper for Stage 2 distillation."""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from turboctc.config import DistillTrainConfig
from turboctc.distillation.aed_decoder import AuxiliaryAEDDecoder
from turboctc.distillation.losses import compute_topk_distillation_loss
from turboctc.models.ctc import GraniteTurboCTC
from turboctc.training.metrics import compute_blank_ratio


class GraniteDistillationWrapper(nn.Module):
    """Wraps `GraniteTurboCTC` encoder + `AuxiliaryAEDDecoder` for Stage 2 joint training."""

    def __init__(
        self,
        encoder: GraniteTurboCTC,
        aed_decoder: AuxiliaryAEDDecoder,
        distill_cfg: DistillTrainConfig,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.aed_decoder = aed_decoder
        self.distill_cfg = distill_cfg

    def forward_and_loss(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_target_lengths: torch.Tensor,
        teacher_tokens: torch.Tensor,
        teacher_lengths: torch.Tensor,
        teacher_topk_ids: torch.Tensor,
        teacher_topk_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        enc_out = self.encoder(features, feature_lengths=feature_lengths)
        ctc_loss, ctc_metrics = self.encoder.compute_ctc_loss(
            enc_out, ctc_targets, ctc_target_lengths
        )

        student_logits = self.aed_decoder(
            encoder_out=enc_out["encoder_out"],
            encoder_lengths=enc_out["output_lengths"],
            teacher_tokens=teacher_tokens,
            teacher_lengths=teacher_lengths,
        )
        distill_loss = compute_topk_distillation_loss(
            student_logits=student_logits,
            teacher_topk_ids=teacher_topk_ids,
            teacher_topk_probs=teacher_topk_probs,
            teacher_lengths=teacher_lengths,
        )

        total_loss = (
            self.distill_cfg.ctc_loss_weight * ctc_loss
            + self.distill_cfg.distill_loss_weight * distill_loss
        )
        with torch.no_grad():
            blank_ratio = compute_blank_ratio(
                enc_out["logits"], enc_out["output_lengths"], self.encoder.cfg.blank_id
            )
        metrics = {
            **ctc_metrics,
            "distill_kl": float(distill_loss.detach().item()),
            "total_loss": float(total_loss.detach().item()),
            "blank_ratio": blank_ratio,
        }
        if not torch.isfinite(total_loss):
            with torch.no_grad():
                metrics["enc_out_finite"] = float(torch.isfinite(enc_out["encoder_out"]).all().item())
                metrics["enc_logits_finite"] = float(torch.isfinite(enc_out["logits"]).all().item())
                metrics["student_logits_finite"] = float(torch.isfinite(student_logits).all().item())
                metrics["teacher_probs_finite"] = float(torch.isfinite(teacher_topk_probs).all().item())
        return total_loss, metrics

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_target_lengths: torch.Tensor,
        teacher_tokens: torch.Tensor,
        teacher_lengths: torch.Tensor,
        teacher_topk_ids: torch.Tensor,
        teacher_topk_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Delegate `forward` to `forward_and_loss` for Fabric/DDP compatibility."""
        return self.forward_and_loss(
            features=features,
            feature_lengths=feature_lengths,
            ctc_targets=ctc_targets,
            ctc_target_lengths=ctc_target_lengths,
            teacher_tokens=teacher_tokens,
            teacher_lengths=teacher_lengths,
            teacher_topk_ids=teacher_topk_ids,
            teacher_topk_probs=teacher_topk_probs,
        )
