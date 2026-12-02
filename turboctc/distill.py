"""Stage 2: Auxiliary AED Transformer Decoder & Top-10 LLM Knowledge Distillation (Section 3.2)."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from turboctc.config import DistillTrainConfig, TurboCTCConfig
from turboctc.model import GraniteTurboCTC


class AuxiliaryAEDDecoder(nn.Module):
    """4-layer Transformer decoder with cross-attention to encoder out.

    Shares the frozen teacher LLM output layer (e.g. Granite 3B/8B 100K BPE lm_head)
    during Stage 2 training and is discarded completely at inference.
    """

    def __init__(
        self,
        cfg: DistillTrainConfig,
        frozen_output_weight: Optional[torch.Tensor] = None,
        frozen_output_bias: Optional[torch.Tensor] = None,
        bos_token_id: int = 1,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = bos_token_id
        self.pad_token_id = pad_token_id

        enc_dim = cfg.encoder_dim or cfg.decoder_dim
        self.enc_proj: nn.Module = (
            nn.Linear(enc_dim, cfg.decoder_dim)
            if enc_dim != cfg.decoder_dim
            else nn.Identity()
        )

        # Token embedding
        self.token_emb = nn.Embedding(cfg.teacher_vocab_size, cfg.decoder_dim, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(4096, cfg.decoder_dim)
        self.emb_drop = nn.Dropout(cfg.decoder_dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=cfg.decoder_dim,
            nhead=cfg.decoder_heads,
            dim_feedforward=cfg.decoder_dim * cfg.decoder_ff_mult,
            dropout=cfg.decoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=cfg.decoder_layers)
        self.final_norm = nn.LayerNorm(cfg.decoder_dim)

        head_in_dim = cfg.teacher_hidden_size or cfg.decoder_dim
        self.lm_proj: nn.Module = (
            nn.Linear(cfg.decoder_dim, head_in_dim)
            if head_in_dim != cfg.decoder_dim
            else nn.Identity()
        )

        # Frozen LLM output head (e.g. granite-4.1-3b-base / granite-4.2-3b lm_head)
        self.lm_head = nn.Linear(
            head_in_dim,
            cfg.teacher_vocab_size,
            bias=(frozen_output_bias is not None),
        )
        if frozen_output_weight is not None:
            assert frozen_output_weight.shape == (cfg.teacher_vocab_size, head_in_dim), (
                f"Expected frozen_output_weight shape {(cfg.teacher_vocab_size, head_in_dim)}, "
                f"got {tuple(frozen_output_weight.shape)}"
            )
            with torch.no_grad():
                self.lm_head.weight.copy_(frozen_output_weight)
        if frozen_output_bias is not None:
            with torch.no_grad():
                self.lm_head.bias.copy_(frozen_output_bias)
        for p in self.lm_head.parameters():
            p.requires_grad = False

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoder_lengths: torch.Tensor,
        teacher_tokens: torch.Tensor,
        teacher_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning logits over the teacher vocabulary.

        Args:
            encoder_out: (B, T_enc, D_enc)
            encoder_lengths: (B,)
            teacher_tokens: (B, S) target token IDs in the teacher LLM vocabulary
            teacher_lengths: (B,)
        Returns:
            student_logits: (B, S, V_teacher)
        """
        batch_size, seq_len = teacher_tokens.shape
        device = teacher_tokens.device

        memory = self.enc_proj(encoder_out)

        # Shift right with BOS token for teacher forcing
        bos_col = torch.full((batch_size, 1), self.bos_token_id, device=device, dtype=torch.long)
        decoder_input_ids = torch.cat([bos_col, teacher_tokens[:, :-1]], dim=1)

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        tgt = self.emb_drop(self.token_emb(decoder_input_ids) + self.pos_emb(positions))

        # Causal mask for self-attention
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1
        )
        tgt_key_padding_mask = (
            torch.arange(seq_len, device=device).unsqueeze(0) >= teacher_lengths.unsqueeze(1)
        )
        mem_key_padding_mask = (
            torch.arange(memory.shape[1], device=device).unsqueeze(0)
            >= encoder_lengths.unsqueeze(1)
        )

        hidden = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=mem_key_padding_mask,
        )
        hidden = self.final_norm(hidden)
        # Project to the 100K teacher vocabulary in fp32 to avoid fp16 logit overflow (> 65504)
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            h_fp32 = hidden.float()
            if isinstance(self.lm_proj, nn.Linear):
                h_fp32 = F.linear(
                    h_fp32,
                    self.lm_proj.weight.float(),
                    self.lm_proj.bias.float() if self.lm_proj.bias is not None else None,
                )
            else:
                h_fp32 = self.lm_proj(h_fp32)
            return F.linear(
                h_fp32,
                self.lm_head.weight.float(),
                self.lm_head.bias.float() if self.lm_head.bias is not None else None,
            )


def compute_topk_distillation_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
    teacher_lengths: torch.Tensor,
) -> torch.Tensor:
    """KL divergence between teacher top-K softmax distribution and student distribution (Section 3.2).

    Evaluates log p_S(j) = z_j - logsumexp(z) at `teacher_topk_ids` to avoid materializing a full
    float32 (B, S, V_teacher) log_softmax tensor in memory, while remaining mathematically identical.
    """
    logits_f32 = student_logits.float()
    log_norm = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
    student_topk_logits = torch.gather(logits_f32, dim=-1, index=teacher_topk_ids)
    student_topk_log_probs = student_topk_logits - log_norm

    # Ensure teacher top-K distribution is normalized over the K truncated tokens
    teacher_probs = teacher_topk_probs.float().clamp(min=1e-12)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)
    teacher_log_probs = torch.log(teacher_probs)

    per_token_kl = (teacher_probs * (teacher_log_probs - student_topk_log_probs)).sum(dim=-1)  # (B, S)

    seq_len = student_logits.shape[1]
    valid_mask = (
        torch.arange(seq_len, device=student_logits.device).unsqueeze(0)
        < teacher_lengths.unsqueeze(1)
    )
    masked_kl = torch.where(valid_mask, per_token_kl, torch.zeros_like(per_token_kl))
    return masked_kl.sum() / valid_mask.float().sum().clamp(min=1.0)


class GraniteDistillationWrapper(nn.Module):
    """Wraps GraniteTurboCTC encoder + AuxiliaryAEDDecoder for Stage 2 joint training."""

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
            preds = enc_out["logits"].argmax(dim=-1)
            out_lens = enc_out["output_lengths"]
            valid_mask = (
                torch.arange(preds.shape[1], device=preds.device).unsqueeze(0)
                < out_lens.unsqueeze(1)
            )
            total_frames = int(valid_mask.sum().item())
            if total_frames == 0:
                blank_ratio = 1.0
            else:
                blank_frames = int(((preds == self.encoder.cfg.blank_id) & valid_mask).sum().item())
                blank_ratio = blank_frames / float(total_frames)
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
