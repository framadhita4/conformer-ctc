"""Conformer blocks and encoder backbone for Granite 5.0 TurboCTC."""

from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from turboctc.config import TurboCTCConfig
from turboctc.models.attention import ChunkedBlockSelfAttention


class Swish(nn.Module):
    """SiLU / Swish activation wrapper."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)


class ConformerFeedForward(nn.Module):
    """Macaron-style Conformer feedforward module (pre-LayerNorm lives on the parent block)."""

    def __init__(
        self,
        hidden_dim: int,
        ff_mult: int = 4,
        hidden_dropout: float = 0.1,
        output_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        inner_dim = hidden_dim * ff_mult
        self.linear1 = nn.Linear(hidden_dim, inner_dim)
        self.act = Swish()
        self.drop1 = nn.Dropout(hidden_dropout)
        self.linear2 = nn.Linear(inner_dim, hidden_dim)
        self.drop2 = nn.Dropout(output_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.linear2(x)
        return self.drop2(x)


class ConformerConvModule(nn.Module):
    """Conformer convolution module using Linear layers instead of 1x1 Conv1d (Section 4 speedup).

    When `stride == 2`, performs 2x temporal downsampling inside the depthwise Conv1d.
    """

    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int = 7,
        expansion_factor: int = 2,
        stride: int = 1,
        dropout: float = 0.1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        inner_dim = hidden_dim * expansion_factor
        self.kernel_size = kernel_size
        self.stride = stride
        self.causal = causal
        self.left_padding = (kernel_size - 1) if causal else (kernel_size - 1) // 2
        conv_padding = 0 if causal else (kernel_size - 1) // 2

        self.pointwise_lin1 = nn.Linear(hidden_dim, inner_dim * 2)
        self.glu = nn.GLU(dim=-1)
        self.depthwise_conv = nn.Conv1d(
            in_channels=inner_dim,
            out_channels=inner_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=conv_padding,
            groups=inner_dim,
        )
        self.norm = nn.BatchNorm1d(inner_dim)
        self.act = Swish()
        self.pointwise_lin2 = nn.Linear(inner_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def init_cache(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create an empty causal convolution cache of shape (B, D, kernel_size - 1)."""
        pad_len = self.kernel_size - 1 if self.causal else 0
        return torch.zeros(
            (batch_size, self.depthwise_conv.in_channels, pad_len),
            device=device,
            dtype=dtype,
        )

    def _compute_new_lengths(
        self,
        lengths: Optional[torch.Tensor],
        max_out_len: int,
    ) -> Optional[torch.Tensor]:
        if lengths is None:
            return None
        if self.stride <= 1:
            return lengths.clamp(max=max_out_len)
        new_lengths = torch.div(lengths + 1, self.stride, rounding_mode="floor").clamp(min=1)
        new_lengths = torch.where(lengths > 0, new_lengths, torch.zeros_like(lengths))
        return new_lengths.clamp(max=max_out_len)

    def forward_chunk(
        self,
        x: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Apply strictly causal depthwise convolution over one chunk using a rolling cache."""
        if not self.causal:
            raise RuntimeError("forward_chunk requires ConformerConvModule(causal=True)")

        batch_size, chunk_len, _ = x.shape
        x = self.pointwise_lin1(x)
        x = self.glu(x)

        if lengths is not None:
            valid = (
                torch.arange(chunk_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid.to(x.dtype)

        x_t = x.transpose(1, 2)
        if cache is None:
            cache = self.init_cache(batch_size, device=x_t.device, dtype=x_t.dtype)

        buf = torch.cat([cache, x_t], dim=2) if self.left_padding > 0 else x_t
        if buf.shape[2] < self.kernel_size:
            out = torch.zeros(
                (batch_size, 0, self.pointwise_lin2.out_features),
                device=x.device,
                dtype=x.dtype,
            )
            new_lengths = torch.zeros_like(lengths) if lengths is not None else None
            return out, new_lengths, buf

        conv_out = self.depthwise_conv(buf)
        consumed = conv_out.shape[2] * self.stride
        new_cache = buf[:, :, consumed:]

        conv_out = self.act(self.norm(conv_out)).transpose(1, 2)
        conv_out = self.dropout(self.pointwise_lin2(conv_out))
        new_lengths = self._compute_new_lengths(lengths, max_out_len=conv_out.shape[1])
        return conv_out, new_lengths, new_cache

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.pointwise_lin1(x)
        x = self.glu(x)

        if lengths is not None:
            valid = (
                torch.arange(x.shape[1], device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid.to(x.dtype)

        x_t = x.transpose(1, 2)
        if self.causal and self.left_padding > 0:
            x_t = F.pad(x_t, (self.left_padding, 0))
        x = self.depthwise_conv(x_t)
        x = self.act(self.norm(x)).transpose(1, 2)
        x = self.dropout(self.pointwise_lin2(x))

        new_lengths = lengths
        if lengths is not None and self.stride > 1:
            new_lengths = torch.div(lengths + 1, self.stride, rounding_mode="floor").clamp(min=1)

        return x, new_lengths


class ConformerBlock(nn.Module):
    """Standard or Subsampling Conformer block matching Figure 2."""

    def __init__(
        self,
        cfg: TurboCTCConfig,
        subsample: bool = False,
        attn_block_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.subsample = subsample
        self.causal = cfg.causal
        stride = 2 if subsample else 1
        if attn_block_size is not None:
            block_size = attn_block_size
        elif cfg.causal:
            block_size = cfg.causal_chunk_size * stride
        else:
            block_size = cfg.attention_block_size

        if cfg.causal:
            max_pos_emb = (
                cfg.causal_max_rel_pos
                if cfg.causal_max_rel_pos is not None
                else cfg.max_position_embeddings
            )
        else:
            max_pos_emb = cfg.max_position_embeddings

        self.norm_feed_forward1 = nn.LayerNorm(cfg.hidden_dim)
        self.feed_forward1 = ConformerFeedForward(
            cfg.hidden_dim,
            ff_mult=cfg.ff_mult,
            hidden_dropout=cfg.ffn_hidden_dropout,
            output_dropout=cfg.block_dropout,
        )
        self.norm_self_att = nn.LayerNorm(cfg.hidden_dim)
        self.self_attn = ChunkedBlockSelfAttention(
            cfg.hidden_dim,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            block_size=block_size,
            dropout=cfg.block_dropout,
            causal=cfg.causal,
            left_context_chunks=cfg.causal_left_context_chunks if cfg.causal else None,
            max_pos_emb=max_pos_emb,
        )
        self.norm_conv = nn.LayerNorm(cfg.hidden_dim)
        self.conv = ConformerConvModule(
            cfg.hidden_dim,
            kernel_size=cfg.conv_kernel_size,
            expansion_factor=cfg.conv_expansion_factor,
            stride=stride,
            dropout=cfg.block_dropout,
            causal=cfg.causal,
        )
        self.norm_feed_forward2 = nn.LayerNorm(cfg.hidden_dim)
        self.feed_forward2 = ConformerFeedForward(
            cfg.hidden_dim,
            ff_mult=cfg.ff_mult,
            hidden_dropout=cfg.ffn_hidden_dropout,
            output_dropout=cfg.block_dropout,
        )
        self.norm_out = nn.LayerNorm(cfg.hidden_dim)

    def _pool_residual(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Average pool every 2 consecutive residual attention frames to match stride-2 conv output."""
        if x.shape[1] % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1))
        pooled = F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
        if pooled.shape[1] > target_len:
            pooled = pooled[:, :target_len, :]
        elif pooled.shape[1] < target_len:
            pooled = F.pad(pooled, (0, 0, 0, target_len - pooled.shape[1]))
        return pooled

    def forward_chunk(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[Any, Optional[torch.Tensor]]] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[Any, torch.Tensor]]:
        """Process one causal chunk using cached attention KV and convolution states."""
        if not self.causal:
            raise RuntimeError("forward_chunk requires ConformerBlock with cfg.causal=True")

        kv_cache, conv_cache = state if state is not None else (None, None)
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))

        attn_out, new_kv_cache = self.self_attn.forward_chunk(
            self.norm_self_att(x), kv_cache=kv_cache, lengths=lengths
        )
        x = x + attn_out

        conv_out, new_lengths, new_conv_cache = self.conv.forward_chunk(
            self.norm_conv(x), cache=conv_cache, lengths=lengths
        )
        if self.subsample:
            res_in = x
            if lengths is not None:
                valid = (
                    torch.arange(res_in.shape[1], device=res_in.device).unsqueeze(0)
                    < lengths.unsqueeze(1)
                ).unsqueeze(-1)
                res_in = res_in * valid.to(res_in.dtype)
            x = self._pool_residual(res_in, target_len=conv_out.shape[1]) + conv_out
        else:
            x = x + conv_out

        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        x = self.norm_out(x)
        return x, new_lengths, (new_kv_cache, new_conv_cache)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), lengths=lengths)

        conv_out, new_lengths = self.conv(self.norm_conv(x), lengths=lengths)
        if self.subsample:
            res_in = x
            if lengths is not None:
                valid = (
                    torch.arange(res_in.shape[1], device=res_in.device).unsqueeze(0)
                    < lengths.unsqueeze(1)
                ).unsqueeze(-1)
                res_in = res_in * valid.to(res_in.dtype)
            x = self._pool_residual(res_in, target_len=conv_out.shape[1]) + conv_out
        else:
            x = x + conv_out

        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        x = self.norm_out(x)
        return x, new_lengths


def _layer_attention_block_size(cfg: TurboCTCConfig, layer_idx: int) -> int:
    """Compute layer attention block size, scaling pre-subsampling layers in causal chunk mode."""
    if not cfg.causal:
        return cfg.attention_block_size
    remaining_subsampling = sum(1 for s in cfg.subsampling_layers if s >= layer_idx)
    return cfg.causal_chunk_size * (2 ** remaining_subsampling)


class GraniteConformerEncoder(nn.Module):
    """Conformer encoder backbone and CTC heads (`encoder.input_linear`, `encoder.layers`, `encoder.out`, `encoder.out_mid`)."""

    def __init__(self, cfg: TurboCTCConfig) -> None:
        super().__init__()
        self.input_linear = nn.Linear(cfg.input_dim, cfg.hidden_dim)
        self.layers = nn.ModuleList(
            [
                ConformerBlock(
                    cfg,
                    subsample=(idx in cfg.subsampling_layers),
                    attn_block_size=_layer_attention_block_size(cfg, idx),
                )
                for idx in range(cfg.num_layers)
            ]
        )
        self.dropout = nn.Dropout(cfg.output_dropout)
        self.out = nn.Linear(cfg.hidden_dim, cfg.vocab_size)
        self.out_mid = nn.Linear(cfg.vocab_size, cfg.hidden_dim)
