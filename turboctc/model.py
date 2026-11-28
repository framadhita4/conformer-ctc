"""Granite 5.0 TurboCTC Conformer-CTC model implementation in pure PyTorch.

Implements all architectural and speedup choices from:
"Design of the IBM Granite 5.0 TurboCTC ASR Model" (arXiv:2609.20104):
  - 16 Conformer blocks, hidden_dim=1024, 8 heads x 128, conv kernel=7, vocab=16384.
  - Pyramidal temporal subsampling in the first 2 Conformer blocks via stride-2 depthwise conv
    and average pooling of every 2 consecutive residual attention frames (50Hz -> 25Hz -> 12.5Hz).
  - Chunked (block-diagonal) self-attention with block_size=128, Rotary Position Embeddings
    (RoPE), unpadded per-block execution, and FlashAttention (`flash_attn` / `SDPBackend.FLASH_ATTENTION`).
  - Linear pointwise layers replacing 1x1 Conv1d inside the Conformer depthwise conv block.
  - Intermediate self-conditioning from layer 8 (tied output layer, softmax -> linear residual)
    with weighted CTC loss (0.2 * inter_ctc + 0.8 * final_ctc).
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from turboctc.config import TurboCTCConfig

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except ImportError:
    _flash_attn_varlen_func = None


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _flash_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run scaled dot-product attention using optimal backend for the current GPU.

    Uses `SDPBackend.FLASH_ATTENTION` on SM80+ CUDA in float16/bfloat16,
    `SDPBackend.EFFICIENT_ATTENTION` (with `MATH` fallback) on SM < 8.0 CUDA (e.g. Kaggle T4/P100),
    and `MATH` on CPU.
    """
    if q.is_cuda:
        if q.dtype in (torch.float16, torch.bfloat16) and torch.cuda.get_device_capability(q.device)[0] >= 8:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)


class ConformerFeedForward(nn.Module):
    """Macaron-style Conformer feedforward module with pre-LayerNorm."""

    def __init__(
        self,
        hidden_dim: int,
        ff_mult: int = 4,
        hidden_dropout: float = 0.1,
        output_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        inner_dim = hidden_dim * ff_mult
        self.norm = nn.LayerNorm(hidden_dim)
        self.w1 = nn.Linear(hidden_dim, inner_dim)
        self.act = Swish()
        self.drop1 = nn.Dropout(hidden_dropout)
        self.w2 = nn.Linear(inner_dim, hidden_dim)
        self.drop2 = nn.Dropout(output_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.w1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.w2(x)
        return self.drop2(x)


class ChunkedBlockSelfAttention(nn.Module):
    """Block-diagonal (chunkwise) multi-head self-attention with RoPE and FlashAttention.

    Uses Rotary Position Embeddings (RoPE) and unpadded per-block execution with `attn_mask=None`
    so FlashAttention (`flash_attn_varlen_func` or PyTorch `SDPBackend.FLASH_ATTENTION`) is dispatched
    without additive bias masks.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        head_dim: int = 128,
        block_size: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert hidden_dim == num_heads * head_dim
        assert head_dim % 2 == 0, f"RoPE requires even head_dim, got {head_dim}"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size

        self.norm = nn.LayerNorm(hidden_dim)
        self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_drop = nn.Dropout(dropout)

        # Precompute RoPE cos/sin tables for intra-block positions [0, block_size)
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(block_size, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("rope_cos", emb.cos().view(1, 1, block_size, head_dim), persistent=False)
        self.register_buffer("rope_sin", emb.sin().view(1, 1, block_size, head_dim), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
            lengths: (B,) valid frame lengths
        Returns:
            (B, T, D)
        """
        batch_size, seq_len, dim = x.shape
        block_size = self.block_size
        device = x.device

        x_norm = self.norm(x)

        if lengths is None:
            valid_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
        else:
            valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        # Pad sequence to multiple of block_size
        rem = seq_len % block_size
        pad_len = (block_size - rem) if rem != 0 else 0
        if pad_len > 0:
            x_norm = F.pad(x_norm, (0, 0, 0, pad_len))
            valid_mask = F.pad(valid_mask, (0, pad_len), value=False)

        padded_len = seq_len + pad_len
        num_blocks = padded_len // block_size
        num_chunks = batch_size * num_blocks

        # Reshape into non-overlapping blocks: (B_c, L, D)
        x_blocks = x_norm.reshape(num_chunks, block_size, dim)
        mask_blocks = valid_mask.reshape(num_chunks, block_size)
        block_lens = mask_blocks.sum(dim=-1)

        qkv = self.qkv_proj(x_blocks)
        q, k, v = qkv.chunk(3, dim=-1)

        # (B_c, H, L, d_h)
        q = q.view(num_chunks, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(num_chunks, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(num_chunks, block_size, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE per intra-block position
        q, k = _apply_rotary_pos_emb(q, k, self.rope_cos, self.rope_sin)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        if (
            _flash_attn_varlen_func is not None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            non_empty = block_lens > 0
            if not non_empty.any():
                attn_out = torch.zeros((num_chunks, block_size, dim), device=device, dtype=q.dtype)
            else:
                flat_mask = mask_blocks.reshape(-1)
                q_packed = q.transpose(1, 2).reshape(-1, self.num_heads, self.head_dim)[flat_mask].contiguous()
                k_packed = k.transpose(1, 2).reshape(-1, self.num_heads, self.head_dim)[flat_mask].contiguous()
                v_packed = v.transpose(1, 2).reshape(-1, self.num_heads, self.head_dim)[flat_mask].contiguous()
                valid_lens = block_lens[non_empty].to(torch.int32)
                cu_seqlens = F.pad(valid_lens.cumsum(0, dtype=torch.int32), (1, 0))
                out_packed = _flash_attn_varlen_func(
                    q_packed,
                    k_packed,
                    v_packed,
                    cu_seqlens,
                    cu_seqlens,
                    block_size,
                    block_size,
                    dropout_p=0.0,
                    causal=False,
                )
                out_flat = torch.zeros(
                    (num_chunks * block_size, self.num_heads, self.head_dim),
                    device=device,
                    dtype=out_packed.dtype,
                )
                out_flat[flat_mask] = out_packed
                attn_out = out_flat.view(num_chunks, block_size, dim)
        else:
            if (block_lens == block_size).all():
                attn_heads = _flash_sdpa(q, k, v)
            else:
                attn_heads = torch.zeros_like(q)
                full_idx = (block_lens == block_size).nonzero(as_tuple=True)[0]
                if full_idx.numel() > 0:
                    attn_heads[full_idx] = _flash_sdpa(
                        q[full_idx], k[full_idx], v[full_idx]
                    )
                partial_mask = (block_lens > 0) & (block_lens < block_size)
                if partial_mask.any():
                    for vlen in block_lens[partial_mask].unique().tolist():
                        vlen_i = int(vlen)
                        p_idx = (block_lens == vlen_i).nonzero(as_tuple=True)[0]
                        attn_heads[p_idx, :, :vlen_i, :] = _flash_sdpa(
                            q[p_idx, :, :vlen_i, :].contiguous(),
                            k[p_idx, :, :vlen_i, :].contiguous(),
                            v[p_idx, :, :vlen_i, :].contiguous(),
                        )
            attn_out = attn_heads.transpose(1, 2).contiguous().view(num_chunks, block_size, dim)

        # Zero out padded query positions so padded frames stay clean
        attn_out = attn_out * mask_blocks.unsqueeze(-1).to(attn_out.dtype)
        attn_out = self.out_drop(self.out_proj(attn_out))
        attn_out = attn_out * mask_blocks.unsqueeze(-1).to(attn_out.dtype)

        attn_out = attn_out.reshape(batch_size, padded_len, dim)[:, :seq_len, :]
        return attn_out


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
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        inner_dim = hidden_dim * expansion_factor
        padding = (kernel_size - 1) // 2

        self.stride = stride
        self.norm = nn.LayerNorm(hidden_dim)
        # Speedup (Section 4): nn.Linear instead of 1x1 Conv1d
        self.pointwise_in = nn.Linear(hidden_dim, inner_dim)
        self.glu = nn.GLU(dim=-1)
        self.depthwise_conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=hidden_dim,
        )
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.act = Swish()
        # Speedup (Section 4): nn.Linear instead of 1x1 Conv1d
        self.pointwise_out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.norm(x)
        x = self.pointwise_in(x)
        x = self.glu(x)  # (B, T, D)

        # Mask padded frames before temporal depthwise conv
        if lengths is not None:
            valid = (
                torch.arange(x.shape[1], device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid.to(x.dtype)

        # Depthwise temporal Conv1d operates on (B, D, T)
        x = self.depthwise_conv(x.transpose(1, 2))
        x = self.batch_norm(x)
        x = self.act(x)
        x = x.transpose(1, 2)  # (B, T_out, D)

        x = self.dropout(self.pointwise_out(x))

        new_lengths = lengths
        if lengths is not None and self.stride > 1:
            # Output length for Conv1d with padding=(k-1)//2, dilation=1, stride=2 is (L + 1) // 2
            new_lengths = torch.div(lengths + 1, self.stride, rounding_mode="floor").clamp(min=1)

        return x, new_lengths


class ConformerBlock(nn.Module):
    """Standard or Subsampling Conformer block matching Figure 2."""

    def __init__(self, cfg: TurboCTCConfig, subsample: bool = False) -> None:
        super().__init__()
        self.subsample = subsample
        stride = 2 if subsample else 1

        self.ff1 = ConformerFeedForward(
            cfg.hidden_dim,
            ff_mult=cfg.ff_mult,
            hidden_dropout=cfg.ffn_hidden_dropout,
            output_dropout=cfg.block_dropout,
        )
        self.attn = ChunkedBlockSelfAttention(
            cfg.hidden_dim,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            block_size=cfg.attention_block_size,
            dropout=cfg.block_dropout,
        )
        self.conv = ConformerConvModule(
            cfg.hidden_dim,
            kernel_size=cfg.conv_kernel_size,
            expansion_factor=cfg.conv_expansion_factor,
            stride=stride,
            dropout=cfg.block_dropout,
        )
        self.ff2 = ConformerFeedForward(
            cfg.hidden_dim,
            ff_mult=cfg.ff_mult,
            hidden_dropout=cfg.ffn_hidden_dropout,
            output_dropout=cfg.block_dropout,
        )
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

    def _pool_residual(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Average pool every 2 consecutive residual attention frames to match stride-2 conv output."""
        # Pad 1 frame at end if T is odd (matches conv padding=(k-1)//2 output length (T+1)//2)
        if x.shape[1] % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1))
        pooled = F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
        if pooled.shape[1] > target_len:
            pooled = pooled[:, :target_len, :]
        elif pooled.shape[1] < target_len:
            pooled = F.pad(pooled, (0, 0, 0, target_len - pooled.shape[1]))
        return pooled

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, lengths=lengths)

        conv_out, new_lengths = self.conv(x, lengths=lengths)
        if self.subsample:
            x = self._pool_residual(x, target_len=conv_out.shape[1]) + conv_out
        else:
            x = x + conv_out

        x = x + 0.5 * self.ff2(x)
        x = self.final_norm(x)
        return x, new_lengths


class GraniteTurboCTC(nn.Module):
    """Granite 5.0 TurboCTC encoder-only ASR model with middle-layer self-conditioning."""

    def __init__(self, cfg: Optional[TurboCTCConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or TurboCTCConfig()

        self.input_proj = nn.Linear(self.cfg.input_dim, self.cfg.hidden_dim)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(self.cfg, subsample=(idx in self.cfg.subsampling_layers))
                for idx in range(self.cfg.num_layers)
            ]
        )

        # Tied output projection between intermediate (layer 8) and final (layer 16)
        self.output_dropout = nn.Dropout(self.cfg.output_dropout)
        self.output_proj = nn.Linear(self.cfg.hidden_dim, self.cfg.vocab_size)
        # Map intermediate frame-level softmax posteriors back to hidden dimension
        self.inter_proj = nn.Linear(self.cfg.vocab_size, self.cfg.hidden_dim)

        self._init_paper_weights()

    def _init_paper_weights(self) -> None:
        """Section 3.1: PyTorch defaults except output biases and inter_proj weights/biases = 0.0."""
        if self.output_proj.bias is not None:
            nn.init.zeros_(self.output_proj.bias)
        nn.init.zeros_(self.inter_proj.weight)
        if self.inter_proj.bias is not None:
            nn.init.zeros_(self.inter_proj.bias)

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: (B, T_50hz, 320) stacked log-Mel + delta features
            feature_lengths: (B,) frame lengths at 50 Hz
        Returns:
            Dict containing:
              - logits: (B, T_12_5hz, V) final CTC logits
              - inter_logits: (B, T_12_5hz, V) intermediate layer-8 CTC logits
              - encoder_out: (B, T_12_5hz, D) final encoder hidden states (used in Stage 2 distill)
              - output_lengths: (B,) valid frame lengths at 12.5 Hz
        """
        x = self.input_proj(features)
        lengths = feature_lengths
        inter_logits: Optional[torch.Tensor] = None

        for idx, block in enumerate(self.blocks):
            x, lengths = block(x, lengths=lengths)

            if idx == self.cfg.intermediate_layer_idx:
                inter_logits = self.output_proj(self.output_dropout(x))
                inter_probs = F.softmax(inter_logits, dim=-1)
                x = x + self.inter_proj(inter_probs)

        assert inter_logits is not None, "intermediate_layer_idx out of range for num_layers"
        encoder_out = x
        final_logits = self.output_proj(self.output_dropout(encoder_out))

        if lengths is None:
            lengths = torch.full(
                (final_logits.shape[0],),
                final_logits.shape[1],
                device=final_logits.device,
                dtype=torch.long,
            )

        return {
            "logits": final_logits,
            "inter_logits": inter_logits,
            "encoder_out": encoder_out,
            "output_lengths": lengths,
        }

    def compute_ctc_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        reduction: str = "mean",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Weighted sum: 0.2 * L_CTC(inter_logits) + 0.8 * L_CTC(final_logits) (Section 2)."""
        out_lengths = outputs["output_lengths"].cpu()
        tgt_lengths = target_lengths.cpu()

        # PyTorch CTCLoss requires float32 log_probs of shape (T, B, V)
        final_log_probs = F.log_softmax(outputs["logits"].float(), dim=-1).transpose(0, 1)
        inter_log_probs = F.log_softmax(outputs["inter_logits"].float(), dim=-1).transpose(0, 1)

        loss_final = F.ctc_loss(
            final_log_probs,
            targets,
            out_lengths,
            tgt_lengths,
            blank=self.cfg.blank_id,
            reduction=reduction,
            zero_infinity=True,
        )
        loss_inter = F.ctc_loss(
            inter_log_probs,
            targets,
            out_lengths,
            tgt_lengths,
            blank=self.cfg.blank_id,
            reduction=reduction,
            zero_infinity=True,
        )

        total_loss = (
            self.cfg.intermediate_ctc_weight * loss_inter
            + self.cfg.final_ctc_weight * loss_final
        )
        metrics = {
            "ctc_total": float(total_loss.detach().item()),
            "ctc_final": float(loss_final.detach().item()),
            "ctc_inter": float(loss_inter.detach().item()),
        }
        return total_loss, metrics

    @torch.inference_mode()
    def greedy_decode(
        self,
        features: torch.Tensor,
        feature_lengths: Optional[torch.Tensor] = None,
    ) -> list:
        """Fast non-autoregressive greedy CTC decoding."""
        outputs = self.forward(features, feature_lengths=feature_lengths)
        logits = outputs["logits"]
        out_lengths = outputs["output_lengths"]
        pred_ids = logits.argmax(dim=-1)  # (B, T)

        decoded = []
        for b in range(pred_ids.shape[0]):
            seq = pred_ids[b, : int(out_lengths[b].item())].tolist()
            collapsed = []
            prev = None
            for tok in seq:
                if tok != prev and tok != self.cfg.blank_id:
                    collapsed.append(tok)
                prev = tok
            decoded.append(collapsed)
        return decoded
