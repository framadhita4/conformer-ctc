"""Auxiliary AED Transformer decoder sharing a frozen LLM teacher output head."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from turboctc.config import DistillTrainConfig


class AuxiliaryAEDDecoder(nn.Module):
    """4-layer Transformer decoder with cross-attention to encoder output.

    Shares the frozen teacher LLM output layer during Stage 2 training and is
    discarded completely when exporting the distilled CTC encoder.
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
        """Teacher-forced forward pass returning logits over the teacher vocabulary."""
        batch_size, seq_len = teacher_tokens.shape
        device = teacher_tokens.device

        memory = self.enc_proj(encoder_out)

        bos_col = torch.full((batch_size, 1), self.bos_token_id, device=device, dtype=torch.long)
        decoder_input_ids = torch.cat([bos_col, teacher_tokens[:, :-1]], dim=1)

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        tgt = self.emb_drop(self.token_emb(decoder_input_ids) + self.pos_emb(positions))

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
