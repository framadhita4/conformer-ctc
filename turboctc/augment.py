"""Pure PyTorch waveform augmentations for Stage 1 (noise) and Stage 3 (robust fine-tuning)."""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def add_background_noise(
    waveform: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
    snr_range: Tuple[float, float] = (-5.0, 20.0),
) -> torch.Tensor:
    """Mix additive background noise at SNR sampled uniformly from [snr_min, snr_max] dB.

    If no external MUSAN noise clip is supplied, generates colored/white synthetic noise fallback.
    """
    length = waveform.shape[-1]
    device = waveform.device
    dtype = waveform.dtype

    if noise is None or noise.numel() == 0:
        # Pink-ish / white noise fallback when MUSAN clips are not provided
        white = torch.randn_like(waveform)
        noise_seg = F.avg_pool1d(white.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    else:
        noise = noise.to(device=device, dtype=dtype)
        if noise.shape[-1] < length:
            reps = math.ceil(length / noise.shape[-1])
            noise_seg = noise.repeat(reps)[:length]
        elif noise.shape[-1] > length:
            start = int(torch.randint(0, noise.shape[-1] - length + 1, (1,)).item())
            noise_seg = noise[start : start + length]
        else:
            noise_seg = noise

    sig_power = waveform.pow(2).mean().clamp(min=1e-12)
    noise_power = noise_seg.pow(2).mean().clamp(min=1e-12)
    snr_db = float(torch.empty(1).uniform_(snr_range[0], snr_range[1]).item())
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = torch.sqrt(target_noise_power / noise_power)
    return waveform + scale * noise_seg


def apply_speed_perturbation(waveform: torch.Tensor, factor: float) -> torch.Tensor:
    """Resample waveform by `factor` (e.g., in {0.8, 0.9, 1.0, 1.1, 1.2}) via linear interpolation."""
    if abs(factor - 1.0) < 1e-6:
        return waveform
    orig_len = waveform.shape[-1]
    new_len = max(1, int(round(orig_len / factor)))
    return F.interpolate(
        waveform.view(1, 1, orig_len),
        size=new_len,
        mode="linear",
        align_corners=False,
    ).view(-1)


def apply_reverberation(
    waveform: torch.Tensor,
    rir: Optional[torch.Tensor] = None,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """Convolve waveform with RIR, crop to original duration, and preserve pre-convolution peak amplitude."""
    orig_len = waveform.shape[-1]
    pre_peak = waveform.abs().max().clamp(min=1e-8)

    if rir is None or rir.numel() == 0:
        # Synthetic exponential decay room impulse response fallback
        rir_len = int(0.3 * sample_rate)
        t = torch.arange(rir_len, device=waveform.device, dtype=waveform.dtype) / sample_rate
        rt60 = float(torch.empty(1).uniform_(0.15, 0.8).item())
        decay = torch.exp(-6.9078 * t / rt60)
        rir_clip = torch.randn(rir_len, device=waveform.device, dtype=waveform.dtype) * decay
        rir_clip[0] = 1.0
    else:
        rir_clip = rir.to(device=waveform.device, dtype=waveform.dtype)

    rir_clip = rir_clip / rir_clip.abs().max().clamp(min=1e-8)

    # FFT convolution for fast long-RIR processing
    n_fft = 1 << math.ceil(math.log2(orig_len + rir_clip.shape[-1] - 1))
    wav_f = torch.fft.rfft(waveform, n=n_fft)
    rir_f = torch.fft.rfft(rir_clip, n=n_fft)
    reverb = torch.fft.irfft(wav_f * rir_f, n=n_fft)[:orig_len]

    post_peak = reverb.abs().max().clamp(min=1e-8)
    return reverb * (pre_peak / post_peak)


def _sinc_band_filter(
    waveform: torch.Tensor,
    sample_rate: int,
    low_hz: Optional[float],
    high_hz: Optional[float],
    num_taps: int = 101,
) -> torch.Tensor:
    """Apply windowed-sinc FIR low-pass, high-pass, or band-pass filter in pure PyTorch."""
    device = waveform.device
    dtype = waveform.dtype
    half = (num_taps - 1) // 2
    n = torch.arange(-half, half + 1, device=device, dtype=dtype)
    window = torch.hann_window(num_taps, device=device, dtype=dtype)

    def _lowpass(cutoff_hz: float) -> torch.Tensor:
        fc = min(max(cutoff_hz / sample_rate, 1e-4), 0.49)
        n_nonzero = torch.where(n == 0, torch.ones_like(n), n)
        h = torch.where(
            n == 0,
            torch.full_like(n, 2.0 * fc),
            torch.sin(2.0 * math.pi * fc * n_nonzero) / (math.pi * n_nonzero),
        )
        h = h * window
        return h / h.sum().clamp(min=1e-8)

    if low_hz is None and high_hz is not None:
        kernel = _lowpass(high_hz)
    elif low_hz is not None and high_hz is None:
        lp = _lowpass(low_hz)
        delta = torch.zeros_like(lp)
        delta[half] = 1.0
        kernel = delta - lp
    elif low_hz is not None and high_hz is not None:
        hp = -_lowpass(low_hz)
        hp[half] += 1.0
        lp = _lowpass(high_hz)
        # Band-pass via spectral intersection (lowpass(high) - lowpass(low))
        kernel = lp - _lowpass(low_hz)
    else:
        return waveform

    filtered = F.conv1d(
        waveform.view(1, 1, -1),
        kernel.view(1, 1, -1),
        padding=half,
    ).view(-1)
    return filtered


def apply_bandwidth_perturbation(waveform: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
    """Apply random high-pass, low-pass, or band-pass (incl. 300-3400 Hz telephony) filter."""
    mode = int(torch.randint(0, 3, (1,)).item())
    if mode == 0:
        # High-pass (e.g., 100 - 500 Hz)
        low_hz = float(torch.empty(1).uniform_(100.0, 500.0).item())
        return _sinc_band_filter(waveform, sample_rate, low_hz=low_hz, high_hz=None)
    elif mode == 1:
        # Low-pass (e.g., 2400 - 6500 Hz)
        high_hz = float(torch.empty(1).uniform_(2400.0, 6500.0).item())
        return _sinc_band_filter(waveform, sample_rate, low_hz=None, high_hz=high_hz)
    else:
        # Band-pass (telephony 300-3400 Hz or more restrictive)
        low_hz = float(torch.empty(1).uniform_(250.0, 500.0).item())
        high_hz = float(torch.empty(1).uniform_(2200.0, 3800.0).item())
        return _sinc_band_filter(waveform, sample_rate, low_hz=low_hz, high_hz=high_hz)


def apply_codec_and_quantization(waveform: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
    """Simulate PCM quantization, mu-law, A-law, and lossy low-bitrate codec effects in PyTorch."""
    mode = int(torch.randint(0, 4, (1,)).item())
    peak = waveform.abs().max().clamp(min=1e-6)
    x = (waveform / peak).clamp(-1.0, 1.0)

    if mode == 0:
        # PCM bit-depth quantization (6 to 12 bits)
        bits = int(torch.randint(6, 13, (1,)).item())
        levels = float(2 ** (bits - 1) - 1)
        q = torch.round(x * levels) / levels
        return q * peak

    if mode == 1:
        # Mu-law companding (8-bit G.711 style)
        mu = 255.0
        comp = torch.sign(x) * torch.log1p(mu * x.abs()) / math.log1p(mu)
        comp_q = torch.round(comp * 127.0) / 127.0
        exp = torch.sign(comp_q) * (1.0 / mu) * ((1.0 + mu) ** comp_q.abs() - 1.0)
        return exp * peak

    if mode == 2:
        # A-law companding (8-bit G.711 style)
        a = 87.6
        inv_denom = 1.0 / (1.0 + math.log(a))
        abs_x = x.abs()
        comp = torch.where(
            abs_x < 1.0 / a,
            (a * abs_x) * inv_denom,
            (1.0 + torch.log((a * abs_x).clamp(min=1e-8))) * inv_denom,
        ) * torch.sign(x)
        comp_q = torch.round(comp * 127.0) / 127.0
        abs_y = comp_q.abs()
        exp = torch.where(
            abs_y < inv_denom,
            abs_y * (1.0 + math.log(a)) / a,
            torch.exp(abs_y * (1.0 + math.log(a)) - 1.0) / a,
        ) * torch.sign(comp_q)
        return exp * peak

    # Mode 3: Lossy GSM/ADPCM approximation via bandwidth limiting + coarse quantization
    narrow = _sinc_band_filter(x, sample_rate, low_hz=300.0, high_hz=3400.0)
    q = torch.round(narrow * 63.0) / 63.0
    return q * peak


class RobustDistortionPipeline:
    """Stage 3 paired clean/distorted augmentation pipeline (Section 3.3)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speed_factors: Tuple[float, ...] = (0.8, 0.9, 1.0, 1.1, 1.2),
        noise_prob: float = 0.25,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        reverb_prob: float = 0.50,
        bandwidth_prob: float = 0.30,
        codec_prob: float = 0.15,
        noise_bank: Optional[List[torch.Tensor]] = None,
        rir_bank: Optional[List[torch.Tensor]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.speed_factors = speed_factors
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.reverb_prob = reverb_prob
        self.bandwidth_prob = bandwidth_prob
        self.codec_prob = codec_prob
        self.noise_bank = noise_bank or []
        self.rir_bank = rir_bank or []

    def __call__(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (clean_view x_c, distorted_view x_d) after shared speed perturbation."""
        factor = self.speed_factors[int(torch.randint(len(self.speed_factors), (1,)).item())]
        x_clean = apply_speed_perturbation(waveform, factor)
        x_distorted = x_clean.clone()

        if torch.rand(1).item() < self.noise_prob:
            noise = (
                self.noise_bank[int(torch.randint(len(self.noise_bank), (1,)).item())]
                if self.noise_bank
                else None
            )
            x_distorted = add_background_noise(x_distorted, noise=noise, snr_range=self.noise_snr_range)

        if torch.rand(1).item() < self.reverb_prob:
            rir = (
                self.rir_bank[int(torch.randint(len(self.rir_bank), (1,)).item())]
                if self.rir_bank
                else None
            )
            x_distorted = apply_reverberation(x_distorted, rir=rir, sample_rate=self.sample_rate)

        if torch.rand(1).item() < self.bandwidth_prob:
            x_distorted = apply_bandwidth_perturbation(x_distorted, sample_rate=self.sample_rate)

        if torch.rand(1).item() < self.codec_prob:
            x_distorted = apply_codec_and_quantization(x_distorted, sample_rate=self.sample_rate)

        return x_clean, x_distorted
