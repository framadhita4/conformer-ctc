"""Granite 5.0 TurboCTC encoder-only ASR model with middle-layer self-conditioning."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from turboctc.config import TurboCTCConfig
from turboctc.models.conformer import GraniteConformerEncoder


class GraniteTurboCTC(nn.Module):
    """Granite 5.0 TurboCTC encoder-only ASR model with middle-layer self-conditioning."""

    def __init__(self, cfg: Optional[TurboCTCConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or TurboCTCConfig()
        self.encoder = GraniteConformerEncoder(self.cfg)
        self._init_paper_weights()

    def _init_paper_weights(self) -> None:
        """Section 3.1: PyTorch defaults except output biases and out_mid weights/biases = 0.0."""
        if self.encoder.out.bias is not None:
            nn.init.zeros_(self.encoder.out.bias)
        nn.init.zeros_(self.encoder.out_mid.weight)
        if self.encoder.out_mid.bias is not None:
            nn.init.zeros_(self.encoder.out_mid.bias)

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run Conformer encoder with intermediate self-conditioning."""
        x = self.encoder.input_linear(features)
        lengths = feature_lengths
        inter_logits: Optional[torch.Tensor] = None

        for idx, layer in enumerate(self.encoder.layers):
            x, lengths = layer(x, lengths=lengths)

            if idx == self.cfg.intermediate_layer_idx:
                inter_logits = self.encoder.out(self.encoder.dropout(x))
                inter_probs = F.softmax(inter_logits, dim=-1)
                x = x + self.encoder.out_mid(inter_probs)

        assert inter_logits is not None, "intermediate_layer_idx out of range for num_layers"
        encoder_out = x
        final_logits = self.encoder.out(self.encoder.dropout(encoder_out))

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

    @property
    def input_chunk_size(self) -> int:
        """Expected 50 Hz input chunk size in frames for causal chunk-wise streaming."""
        if not self.cfg.causal:
            return self.cfg.attention_block_size
        return self.cfg.causal_input_chunk_size

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[Tuple[Any, torch.Tensor]]:
        """Initialize per-layer `(kv_cache, conv_cache)` streaming states."""
        if not self.cfg.causal:
            raise RuntimeError("init_streaming_state requires TurboCTCConfig(causal=True)")
        ref_param = next(self.parameters())
        dev = device or ref_param.device
        dt = dtype or ref_param.dtype
        return [
            (None, layer.conv.init_cache(batch_size, device=dev, dtype=dt))
            for layer in self.encoder.layers
        ]

    def forward_chunk(
        self,
        features_chunk: torch.Tensor,
        state: Optional[List[Tuple[Any, torch.Tensor]]] = None,
        chunk_lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run one causal chunk through the encoder with exact KV and convolution caches."""
        if not self.cfg.causal:
            raise RuntimeError("forward_chunk requires TurboCTCConfig(causal=True)")

        x = self.encoder.input_linear(features_chunk)
        lengths = chunk_lengths
        if state is None:
            state = self.init_streaming_state(
                batch_size=features_chunk.shape[0],
                device=features_chunk.device,
                dtype=x.dtype,
            )

        new_state: List[Tuple[Any, torch.Tensor]] = []
        inter_logits: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.encoder.layers):
            x, lengths, layer_state = layer.forward_chunk(x, state=state[idx], lengths=lengths)
            new_state.append(layer_state)

            if idx == self.cfg.intermediate_layer_idx:
                inter_logits = self.encoder.out(self.encoder.dropout(x))
                inter_probs = F.softmax(inter_logits, dim=-1)
                x = x + self.encoder.out_mid(inter_probs)

        assert inter_logits is not None, "intermediate_layer_idx out of range for num_layers"
        encoder_out = x
        final_logits = self.encoder.out(self.encoder.dropout(encoder_out))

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
            "state": new_state,
        }

    @torch.inference_mode()
    def greedy_decode_streaming(
        self,
        features: torch.Tensor,
        feature_lengths: Optional[torch.Tensor] = None,
        chunk_size: Optional[int] = None,
    ) -> List[List[int]]:
        """Chunk-wise streaming greedy CTC decoding using exact KV and conv caches."""
        if not self.cfg.causal:
            raise RuntimeError("greedy_decode_streaming requires TurboCTCConfig(causal=True)")
        batch_size, seq_len, _ = features.shape
        step = chunk_size or self.input_chunk_size
        if step < 1:
            raise ValueError(f"chunk_size must be >= 1, got {step}")
        if seq_len > step and step % self.cfg.subsampling_factor != 0:
            raise ValueError(
                f"chunk_size ({step}) must be a multiple of subsampling_factor "
                f"({self.cfg.subsampling_factor}) for multi-chunk streaming"
            )

        state = self.init_streaming_state(
            batch_size=batch_size,
            device=features.device,
            dtype=features.dtype,
        )
        decoded: List[List[int]] = [[] for _ in range(batch_size)]
        prev_tokens: List[Optional[int]] = [None for _ in range(batch_size)]

        for start in range(0, seq_len, step):
            end = min(start + step, seq_len)
            chunk = features[:, start:end, :]
            chunk_lens = (
                (feature_lengths - start).clamp(min=0, max=end - start)
                if feature_lengths is not None
                else None
            )
            out = self.forward_chunk(chunk, state=state, chunk_lengths=chunk_lens)
            state = out["state"]
            pred_ids = out["logits"].argmax(dim=-1)
            out_lens = out["output_lengths"]

            for b in range(batch_size):
                valid_len = int(out_lens[b].item())
                if valid_len <= 0:
                    continue
                for tok in pred_ids[b, :valid_len].tolist():
                    if tok != prev_tokens[b] and tok != self.cfg.blank_id:
                        decoded[b].append(tok)
                    prev_tokens[b] = tok

        return decoded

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
        pred_ids = logits.argmax(dim=-1)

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
