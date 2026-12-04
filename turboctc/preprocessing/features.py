"""Acoustic feature extraction (80 log-Mels + 80 deltas, stacked 2x)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from turboctc.augmentation.spec_augment import SpecAugment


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
    slopes = hz_pts.unsqueeze(0) - fft_freqs.unsqueeze(1)

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp(min=1e-12)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp(min=1e-12)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]).clamp(min=1e-12)
    return fb * enorm.unsqueeze(0)


def compute_deltas(spec: torch.Tensor, win_length: int = 5) -> torch.Tensor:
    """Compute first-order delta features along the time dimension for (B, T, F) tensors."""
    assert win_length >= 3 and win_length % 2 == 1
    n = (win_length - 1) // 2
    denom = 2.0 * sum(i * i for i in range(1, n + 1))

    x = spec.transpose(1, 2)
    padded = F.pad(x, (n, n), mode="replicate")
    kernel_weights = (
        torch.arange(-n, n + 1, device=spec.device, dtype=spec.dtype) / denom
    ).view(1, 1, win_length)
    feat_dim = x.shape[1]
    kernel = kernel_weights.expand(feat_dim, 1, win_length)
    deltas = F.conv1d(padded, kernel, groups=feat_dim)
    return deltas.transpose(1, 2)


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
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.frame_stack = frame_stack
        self.spec_augment = spec_augment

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
        """Compute utterance-normalized 80-dim log-Mel and 80-dim delta features at 100 Hz."""
        wav = waveforms.float()
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(device=wav.device, dtype=wav.dtype),
            center=True,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2.0).transpose(1, 2)
        mel_spec = torch.matmul(power_spec, self.mel_fb.to(device=wav.device, dtype=wav.dtype))
        log_mel = torch.log(mel_spec.clamp(min=1e-6))

        if waveform_lengths is not None:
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

        denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean = (log_mel * valid_mask).sum(dim=1, keepdim=True) / denom
        var = (((log_mel - mean) * valid_mask) ** 2).sum(dim=1, keepdim=True) / denom
        log_mel = (log_mel - mean) / torch.sqrt(var.clamp(min=1e-5))
        log_mel = log_mel * valid_mask

        deltas = compute_deltas(log_mel) * valid_mask
        return log_mel, deltas, feat_lengths

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features, apply SpecAugment if training, and stack every 2 frames (100Hz -> 50Hz)."""
        log_mel, deltas, lengths_100hz = self.extract_log_mel_and_delta(waveforms, waveform_lengths)

        if self.spec_augment is not None and self.training:
            log_mel, deltas = self.spec_augment(log_mel, deltas, lengths_100hz)

        feats = torch.cat([log_mel, deltas], dim=-1)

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
