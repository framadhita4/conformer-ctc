"""Acoustic feature extraction (80 log-Mels + 80 deltas, stacked 2x) and SpecAugment."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> torch.Tensor:
    """Create a Slaney-style triangular Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    if f_max is None:
        f_max = float(sample_rate) / 2.0

    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = _hz_to_mel(torch.tensor(f_min))
    mel_max = _hz_to_mel(torch.tensor(f_max))
    mel_pts = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)

    f_diff = hz_pts[1:] - hz_pts[:-1]
    slopes = hz_pts.unsqueeze(0) - fft_freqs.unsqueeze(1)  # (n_freqs, n_mels + 2)

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp(min=1e-12)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp(min=1e-12)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))

    # Area normalization
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]).clamp(min=1e-12)
    fb = fb * enorm.unsqueeze(0)
    return fb


def compute_deltas(spec: torch.Tensor, win_length: int = 5, causal: bool = True) -> torch.Tensor:
    """Compute first-order delta features along the time dimension.

    Args:
        spec: Tensor of shape (B, T, F).
        win_length: Odd window length for finite-difference regression (default 5).
        causal: If True, compute slope strictly from past/current frames [t - win_length + 1 .. t].
    Returns:
        Delta tensor of shape (B, T, F).
    """
    assert win_length >= 3 and win_length % 2 == 1
    n = (win_length - 1) // 2
    denom = 2.0 * sum(i * i for i in range(1, n + 1))

    # Pad time edge with replicate padding: (B, F, T)
    x = spec.transpose(1, 2)
    pad_pair = (win_length - 1, 0) if causal else (n, n)
    padded = F.pad(x, pad_pair, mode="replicate")
    # PyTorch conv1d is cross-correlation, so [-n, ..., +n] gives +n weight to newest frame t
    kernel_weights = (
        torch.arange(-n, n + 1, device=spec.device, dtype=spec.dtype) / denom
    ).view(1, 1, win_length)
    feat_dim = x.shape[1]
    kernel = kernel_weights.expand(feat_dim, 1, win_length)
    deltas = F.conv1d(padded, kernel, groups=feat_dim)
    return deltas.transpose(1, 2)


class SpecAugment(nn.Module):
    """SpecAugment matching Section 3.1 of the Granite 5.0 TurboCTC paper.

    - Frequency masks: up to 15 filters; count uniformly in {1, 2}; skipped with p=0.10.
    - Time masks: up to 24 frames; count uniformly in {0, ..., floor(0.03125 * T)}.
    - Identical time and frequency masks are applied to both static log-Mel and delta streams.
    """

    def __init__(
        self,
        freq_mask_max: int = 15,
        freq_mask_num_choices: Tuple[int, ...] = (1, 2),
        freq_mask_skip_prob: float = 0.10,
        time_mask_max: int = 24,
        time_mask_max_ratio: float = 0.03125,
        time_mask_width_ratio: Optional[float] = None,
        time_mask_num_range: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.freq_mask_max = freq_mask_max
        self.freq_mask_num_choices = freq_mask_num_choices
        self.freq_mask_skip_prob = freq_mask_skip_prob
        self.time_mask_max = time_mask_max
        self.time_mask_max_ratio = time_mask_max_ratio
        self.time_mask_width_ratio = time_mask_width_ratio
        self.time_mask_num_range = time_mask_num_range

    def forward(
        self,
        static_feats: torch.Tensor,
        delta_feats: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply identical SpecAugment masks to static and delta streams.

        Args:
            static_feats: (B, T, F)
            delta_feats: (B, T, F)
            lengths: optional (B,) valid frame counts at 100 Hz
        """
        if not self.training:
            return static_feats, delta_feats

        batch_size, max_t, num_freq = static_feats.shape
        device = static_feats.device
        mask = torch.ones((batch_size, max_t, num_freq), device=device, dtype=static_feats.dtype)

        for b in range(batch_size):
            valid_t = int(lengths[b].item()) if lengths is not None else max_t

            # Frequency masking
            if torch.rand(1).item() >= self.freq_mask_skip_prob and num_freq > 1:
                num_f_masks = self.freq_mask_num_choices[
                    int(torch.randint(len(self.freq_mask_num_choices), (1,)).item())
                ]
                for _ in range(num_f_masks):
                    f_len = int(torch.randint(0, min(self.freq_mask_max, num_freq) + 1, (1,)).item())
                    if f_len > 0:
                        f0 = int(torch.randint(0, num_freq - f_len + 1, (1,)).item())
                        mask[b, :, f0 : f0 + f_len] = 0.0

            # Time masking
            if valid_t > 1:
                if self.time_mask_num_range is not None:
                    min_t_masks, max_t_masks = self.time_mask_num_range
                    num_t_masks = int(torch.randint(min_t_masks, max_t_masks + 1, (1,)).item())
                else:
                    max_time_masks = math.floor(self.time_mask_max_ratio * valid_t)
                    num_t_masks = (
                        int(torch.randint(0, max_time_masks + 1, (1,)).item())
                        if max_time_masks > 0
                        else 0
                    )

                max_t_width = min(self.time_mask_max, valid_t)
                if self.time_mask_width_ratio is not None:
                    ratio_width = max(1, math.floor(self.time_mask_width_ratio * valid_t))
                    max_t_width = min(max_t_width, ratio_width)

                for _ in range(num_t_masks):
                    t_len = int(torch.randint(0, max_t_width + 1, (1,)).item())
                    if t_len > 0:
                        t0 = int(torch.randint(0, valid_t - t_len + 1, (1,)).item())
                        mask[b, t0 : t0 + t_len, :] = 0.0

        return static_feats * mask, delta_feats * mask


class AcousticFrontend(nn.Module):
    """Pure PyTorch acoustic frontend: 80 log-Mels + 80 deltas -> 2x frame stacking (320-dim, 50 Hz)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        win_length: int = 400,
        hop_length: int = 160,
        frame_stack: int = 2,
        spec_augment: Optional[SpecAugment] = None,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.frame_stack = frame_stack
        self.spec_augment = spec_augment
        self.causal = causal

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "mel_fb",
            create_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels),
            persistent=False,
        )

    def extract_log_mel_and_delta(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute normalized 80-dim log-Mel and 80-dim delta features at 100 Hz.

        When `self.causal` is True, STFT uses left-only padding (`center=False`),
        CMVN uses causal cumulative mean/variance, and deltas use backward windows
        so frame `t` never accesses samples or frames after `t`.
        """
        # Ensure float32 for STFT stability
        wav = waveforms.float()
        if self.causal:
            pad_left = max(0, self.n_fft - self.hop_length)
            wav_in = F.pad(wav, (pad_left, 0))
            if wav_in.shape[-1] < self.n_fft:
                wav_in = F.pad(wav_in, (0, self.n_fft - wav_in.shape[-1]))
            stft = torch.stft(
                wav_in,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(device=wav.device, dtype=wav.dtype),
                center=False,
                return_complex=True,
            )
        else:
            stft = torch.stft(
                wav,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(device=wav.device, dtype=wav.dtype),
                center=True,
                return_complex=True,
            )
        power_spec = stft.abs().pow(2.0).transpose(1, 2)  # (B, T_100hz, n_freqs)
        mel_spec = torch.matmul(power_spec, self.mel_fb.to(device=wav.device, dtype=wav.dtype))
        log_mel = torch.log(mel_spec.clamp(min=1e-6))

        if waveform_lengths is not None:
            if self.causal:
                feat_lengths = torch.div(
                    waveform_lengths, self.hop_length, rounding_mode="floor"
                ).clamp(min=1)
            else:
                feat_lengths = torch.div(waveform_lengths, self.hop_length, rounding_mode="floor") + 1
            feat_lengths = feat_lengths.clamp(max=log_mel.shape[1])
        else:
            feat_lengths = torch.full(
                (wav.shape[0],), log_mel.shape[1], device=wav.device, dtype=torch.long
            )

        max_t = log_mel.shape[1]
        valid_mask = (
            torch.arange(max_t, device=wav.device).unsqueeze(0) < feat_lengths.unsqueeze(1)
        ).unsqueeze(-1)

        if self.causal:
            # Prior-regularized causal cumulative CMVN over frames 0..t (strictly no future leakage).
            # Anchoring with a weak prior prevents t=0 from collapsing to zero across utterances and
            # avoids amplifying leading silence/noise when frame counts are small.
            prior_count = 50.0
            prior_mean = -5.0
            prior_var = 9.0
            counts = (
                torch.arange(1, max_t + 1, device=wav.device, dtype=log_mel.dtype).view(1, max_t, 1)
                + prior_count
            )
            centered = log_mel - prior_mean
            cumsum_c = centered.cumsum(dim=1)
            cumsum_c2 = (centered * centered).cumsum(dim=1)
            mean_c = cumsum_c / counts
            var = ((prior_count * prior_var + cumsum_c2) / counts) - (mean_c * mean_c)
            log_mel = (centered - mean_c) / torch.sqrt(var.clamp(min=1e-5))
            log_mel = log_mel * valid_mask
        else:
            # Utterance-level CMVN over valid frames
            denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
            mean = (log_mel * valid_mask).sum(dim=1, keepdim=True) / denom
            var = (((log_mel - mean) * valid_mask) ** 2).sum(dim=1, keepdim=True) / denom
            log_mel = (log_mel - mean) / torch.sqrt(var.clamp(min=1e-5))
            log_mel = log_mel * valid_mask

        deltas = compute_deltas(log_mel, causal=self.causal) * valid_mask
        return log_mel, deltas, feat_lengths

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features, apply SpecAugment if training, and stack every 2 frames (100Hz -> 50Hz).

        Returns:
            features: (B, T_50hz, 320)
            lengths_50hz: (B,)
        """
        log_mel, deltas, lengths_100hz = self.extract_log_mel_and_delta(waveforms, waveform_lengths)

        if self.spec_augment is not None and self.training:
            log_mel, deltas = self.spec_augment(log_mel, deltas, lengths_100hz)

        # Concatenate static + delta -> (B, T_100hz, 160)
        feats = torch.cat([log_mel, deltas], dim=-1)

        # Step 1 temporal downsampling (Section 2):
        # Stack every 2 consecutive frames and skip every other frame via reshape -> (B, T//2, 320)
        b, t, d = feats.shape
        usable_t = (t // self.frame_stack) * self.frame_stack
        if usable_t == 0:
            feats = F.pad(feats, (0, 0, 0, self.frame_stack - t))
            usable_t = self.frame_stack
        else:
            feats = feats[:, :usable_t, :]

        stacked = feats.reshape(b, usable_t // self.frame_stack, d * self.frame_stack)
        lengths_50hz = torch.div(lengths_100hz, self.frame_stack, rounding_mode="floor").clamp(min=1)
        lengths_50hz = lengths_50hz.clamp(max=stacked.shape[1])
        return stacked, lengths_50hz
