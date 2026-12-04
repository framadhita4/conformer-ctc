"""Block-diagonal and chunk-wise causal self-attention with Shaw's relative positional encoding."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _efficient_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run scaled dot-product attention using EFFICIENT_ATTENTION on CUDA (Section 4).

    Shaw's relative positional encoding introduces a 4D float attention bias, which precludes
    FlashAttention and instead dispatches PyTorch's `SDPBackend.EFFICIENT_ATTENTION` on CUDA
    (with `MATH` fallback) and `SDPBackend.MATH` on CPU.
    """
    if q.is_cuda:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )


class ChunkedBlockSelfAttention(nn.Module):
    """Block-diagonal (chunkwise) multi-head self-attention with Shaw's relative positional encoding.

    Implements Section 2 and Section 4 of the Granite 5.0 TurboCTC paper:
      - Non-overlapping chunk size `block_size` (default 128 frames) for linear scaling
        and long-form generalization.
      - Shaw's relative positional embeddings (`rel_pos_emb`) within each chunk.
      - Additive float bias + key padding mask passed to PyTorch SDPA with aligned
        contiguous layout so `SDPBackend.EFFICIENT_ATTENTION` is invoked on CUDA.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        head_dim: int = 128,
        block_size: int = 128,
        dropout: float = 0.1,
        causal: bool = False,
        left_context_chunks: Optional[int] = None,
        max_pos_emb: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert hidden_dim == num_heads * head_dim
        if left_context_chunks is not None and left_context_chunks < 0:
            raise ValueError(
                f"left_context_chunks must be >= 0 or None, got {left_context_chunks}"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.causal = causal
        self.left_context_chunks = left_context_chunks
        self.max_pos_emb = max(1, max_pos_emb if max_pos_emb is not None else (block_size - 1))

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_drop = nn.Dropout(dropout)

        self.rel_pos_emb = nn.Embedding(2 * self.max_pos_emb + 1, head_dim)
        pos = torch.arange(block_size, dtype=torch.long)
        rel_dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(
            -self.max_pos_emb, self.max_pos_emb
        ) + self.max_pos_emb
        self.register_buffer("rel_dist_idx", rel_dist, persistent=False)

    def _compute_shaw_bias(self, q: torch.Tensor, rel_dist: torch.Tensor) -> torch.Tensor:
        """Compute Shaw relative positional attention bias (B, H, T_q, T_k) without (T_q, T_k, D) materialization."""
        batch_size, num_heads, q_len, _ = q.shape
        k_len = rel_dist.shape[1]
        q_rel = torch.matmul(q, self.rel_pos_emb.weight.to(dtype=q.dtype).t())
        idx = rel_dist.view(1, 1, q_len, k_len).expand(batch_size, num_heads, q_len, k_len)
        return (torch.gather(q_rel, dim=-1, index=idx) * (self.head_dim ** -0.5)).contiguous()

    def _forward_causal(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chunk-wise causal self-attention: bidirectional within each chunk, causal across chunks."""
        batch_size, seq_len, dim = x.shape
        device = x.device

        if lengths is None:
            valid_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
        else:
            valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        if not valid_mask.any():
            return torch.zeros((batch_size, seq_len, dim), device=device, dtype=x.dtype)

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        pos = torch.arange(seq_len, device=device, dtype=torch.long)
        rel_dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(
            -self.max_pos_emb, self.max_pos_emb
        ) + self.max_pos_emb
        attn_bias = self._compute_shaw_bias(q, rel_dist)

        chunk_ids = pos // self.block_size
        q_chunk = chunk_ids.unsqueeze(1)
        k_chunk = chunk_ids.unsqueeze(0)
        allowed = k_chunk <= q_chunk
        if self.left_context_chunks is not None:
            allowed = allowed & (k_chunk >= (q_chunk - self.left_context_chunks))

        allowed_mask = allowed.view(1, 1, seq_len, seq_len) & valid_mask.view(batch_size, 1, 1, seq_len)
        if not bool(valid_mask.all().item()):
            diag = torch.eye(seq_len, device=device, dtype=torch.bool).view(1, 1, seq_len, seq_len)
            allowed_mask = allowed_mask | (diag & (~valid_mask).view(batch_size, 1, seq_len, 1))

        neg_inf = torch.finfo(attn_bias.dtype).min
        attn_bias = attn_bias.masked_fill(~allowed_mask, neg_inf)

        attn_heads = _efficient_sdpa(q, k, v, attn_mask=attn_bias)
        attn_out = attn_heads.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)

        valid_mask_f = valid_mask.unsqueeze(-1).to(attn_out.dtype)
        attn_out = attn_out * valid_mask_f
        attn_out = self.out_drop(self.o_proj(attn_out))
        attn_out = attn_out * valid_mask_f
        return attn_out

    def forward_chunk(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Apply chunk-wise causal attention for streaming with cached past KV states."""
        if not self.causal:
            raise RuntimeError("forward_chunk requires ChunkedBlockSelfAttention(causal=True)")

        batch_size, chunk_len, dim = x.shape
        if chunk_len == 0:
            return x, kv_cache

        if chunk_len > self.block_size:
            outputs = []
            cur_cache = kv_cache
            for start in range(0, chunk_len, self.block_size):
                end = min(start + self.block_size, chunk_len)
                sub_len = (
                    (lengths - start).clamp(min=0, max=end - start)
                    if lengths is not None
                    else None
                )
                sub_out, cur_cache = self.forward_chunk(
                    x[:, start:end, :], kv_cache=cur_cache, lengths=sub_len
                )
                outputs.append(sub_out)
            return torch.cat(outputs, dim=1), cur_cache

        device = x.device
        if lengths is None:
            valid_mask = torch.ones((batch_size, chunk_len), device=device, dtype=torch.bool)
        else:
            valid_mask = torch.arange(chunk_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        q = self.q_proj(x).view(batch_size, chunk_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(x).view(batch_size, chunk_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(batch_size, chunk_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        if kv_cache is not None:
            k_cache, v_cache, mask_cache = kv_cache
            past_len = k_cache.shape[2]
            k_all = torch.cat([k_cache, k], dim=2)
            v_all = torch.cat([v_cache, v], dim=2)
            mask_all = torch.cat([mask_cache, valid_mask], dim=1)
        else:
            past_len = 0
            k_all = k
            v_all = v
            mask_all = valid_mask

        total_len = past_len + chunk_len
        q_pos = torch.arange(past_len, total_len, device=device, dtype=torch.long)
        k_pos = torch.arange(total_len, device=device, dtype=torch.long)
        rel_dist = (q_pos.unsqueeze(1) - k_pos.unsqueeze(0)).clamp(
            -self.max_pos_emb, self.max_pos_emb
        ) + self.max_pos_emb
        attn_bias = self._compute_shaw_bias(q, rel_dist)

        if not bool(mask_all.all().item()):
            allowed_mask = (
                mask_all.view(batch_size, 1, 1, total_len)
                .expand(batch_size, 1, chunk_len, total_len)
                .clone()
            )
            invalid_q = (~valid_mask).unsqueeze(-1)
            if invalid_q.any():
                self_diag = torch.eye(chunk_len, device=device, dtype=torch.bool)
                allowed_mask[:, 0, :, past_len:] = allowed_mask[:, 0, :, past_len:] | (
                    self_diag.unsqueeze(0) & invalid_q
                )
            neg_inf = torch.finfo(attn_bias.dtype).min
            attn_bias = attn_bias.masked_fill(~allowed_mask, neg_inf)

        attn_heads = _efficient_sdpa(q, k_all, v_all, attn_mask=attn_bias)
        attn_out = attn_heads.transpose(1, 2).contiguous().view(batch_size, chunk_len, dim)

        valid_mask_f = valid_mask.unsqueeze(-1).to(attn_out.dtype)
        attn_out = attn_out * valid_mask_f
        attn_out = self.out_drop(self.o_proj(attn_out))
        attn_out = attn_out * valid_mask_f

        if self.left_context_chunks == 0:
            new_cache = None
        elif self.left_context_chunks is not None:
            max_cache_len = self.left_context_chunks * self.block_size
            new_cache = (
                k_all[:, :, -max_cache_len:, :].contiguous(),
                v_all[:, :, -max_cache_len:, :].contiguous(),
                mask_all[:, -max_cache_len:].contiguous(),
            )
        else:
            new_cache = (k_all, v_all, mask_all)

        return attn_out, new_cache

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply chunked block-diagonal (or chunk-wise causal) self-attention over (B, T, D) inputs."""
        batch_size, seq_len, dim = x.shape
        if seq_len == 0:
            return x
        if self.causal:
            return self._forward_causal(x, lengths=lengths)

        block_size = self.block_size
        device = x.device
        x_in = x

        if lengths is None:
            valid_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
        else:
            valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        rem = seq_len % block_size
        pad_len = (block_size - rem) if rem != 0 else 0
        if pad_len > 0:
            x_in = F.pad(x_in, (0, 0, 0, pad_len))
            valid_mask = F.pad(valid_mask, (0, pad_len), value=False)

        padded_len = seq_len + pad_len
        num_blocks = padded_len // block_size
        num_chunks = batch_size * num_blocks

        x_blocks = x_in.reshape(num_chunks, block_size, dim)
        mask_blocks = valid_mask.reshape(num_chunks, block_size)
        block_lens = mask_blocks.sum(dim=-1)
        non_empty = block_lens > 0

        if not non_empty.any():
            return torch.zeros((batch_size, seq_len, dim), device=device, dtype=x.dtype)

        all_non_empty = bool(non_empty.all().item())
        if all_non_empty:
            x_active = x_blocks
            active_mask = mask_blocks
            active_lens = block_lens
        else:
            active_idx = non_empty.nonzero(as_tuple=True)[0]
            x_active = x_blocks[active_idx]
            active_mask = mask_blocks[active_idx]
            active_lens = block_lens[active_idx]

        n_active = x_active.shape[0]
        q = self.q_proj(x_active).view(n_active, block_size, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(x_active).view(n_active, block_size, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(x_active).view(n_active, block_size, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        # Shaw's relative positional attention bias: (n_active, num_heads, block_size, block_size)
        rel_emb = self.rel_pos_emb(self.rel_dist_idx).to(dtype=q.dtype)
        q_perm = q.permute(2, 0, 1, 3).reshape(block_size, n_active * self.num_heads, self.head_dim)
        pos_attn = torch.bmm(q_perm, rel_emb.transpose(1, 2))
        attn_bias = (
            pos_attn.view(block_size, n_active, self.num_heads, block_size).permute(1, 2, 0, 3)
            * (self.head_dim ** -0.5)
        ).contiguous()

        if (active_lens < block_size).any():
            neg_inf = torch.finfo(attn_bias.dtype).min
            key_mask = ~active_mask.unsqueeze(1).unsqueeze(2)
            attn_bias = attn_bias.masked_fill(key_mask, neg_inf)

        attn_heads = _efficient_sdpa(q, k, v, attn_mask=attn_bias)
        attn_active = attn_heads.transpose(1, 2).contiguous().view(n_active, block_size, dim)

        active_mask_f = active_mask.unsqueeze(-1).to(attn_active.dtype)
        attn_active = attn_active * active_mask_f
        attn_active = self.out_drop(self.o_proj(attn_active))
        attn_active = attn_active * active_mask_f

        if all_non_empty:
            attn_out = attn_active
        else:
            attn_out = torch.zeros((num_chunks, block_size, dim), device=device, dtype=attn_active.dtype)
            attn_out[active_idx] = attn_active

        return attn_out.reshape(batch_size, padded_len, dim)[:, :seq_len, :]
