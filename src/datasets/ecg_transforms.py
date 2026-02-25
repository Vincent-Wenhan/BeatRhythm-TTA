# src/datasets/ecg_transforms.py
import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F

class ZScoreNormalize(nn.Module):
    """
    Standardize ECG signals: (x - mean) / std.
    Applied channel-wise.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # x shape: (C, T)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-8

        is_bad = std < 1e-6
        save_std = torch.where(is_bad, torch.ones_like(std), std)

        x_norm = (x - mean) / save_std
        x_norm = torch.nan_to_num(x_norm, nan=0.0, posinf=0.0, neginf=0.0)
        x_norm = torch.where(is_bad, torch.zeros_like(x_norm), x_norm)
        x_norm = torch.clamp(x_norm, min=-20.0, max=20.0)
        return x_norm

class RandomApply(nn.Module):
    """
    Apply a given transform with a certain probability.
    """
    def __init__(self, transform: nn.Module, p: float = 0.5):
        super().__init__()
        self.transform = transform
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0:
            return x
        if self.p >= 1.0:
            return self.transform(x)
        if torch.rand(1).item() < self.p:
            return self.transform(x)
        return x
    
class RandomGain(nn.Module):
    """
    Multiply signal by a random scaling factor.
    """
    def __init__(self, min_gain=0.9, max_gain=1.1):
        super().__init__()
        self.min_gain = min_gain
        self.max_gain = max_gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gain = torch.empty(1).uniform_(self.min_gain, self.max_gain).item()
        return x * gain


class RandomNoise(nn.Module):
    """
    Add Gaussian white noise.
    """
    def __init__(self, std=0.01):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


class RandomMask(nn.Module):
    """
    Randomly mask (zero out) a contiguous segment.
    """
    def __init__(self, max_ratio=0.1):
        super().__init__()
        self.max_ratio = max_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Clone to avoid in-place modification errors
        x = x.clone()
        C, T = x.shape
        
        mask_len = int(T * self.max_ratio)
        if mask_len > 0 and mask_len < T:
            start = torch.randint(0, T - mask_len, (1,)).item()
            x[:, start : start + mask_len] = 0
            
        return x

class RandomTimeShift(nn.Module):
    """
    Randomly shift the signal in time.
    """
    def __init__(self, max_shift_ratio=0.1, mode="zero"):
        super().__init__()
        self.max_shift_ratio = max_shift_ratio
        assert mode in ["zero", "circular"]
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, T = x.shape
        max_shift = int(T * self.max_shift_ratio)
        if max_shift <= 0:
            return x
        shift = torch.randint(-max_shift, max_shift + 1, (1,)).item()
        if shift == 0:
            return x
        
        if self.mode == "circular":
            return torch.roll(x, shifts=shift, dims=1)
        
        out = torch.zeros_like(x)
        if shift > 0:
            out[:, shift:] = x[:, :T - shift]
        else:
            s = -shift
            out[:, :T - s] = x[:, s:]
        return out
    
class RandomTimeStretch(nn.Module):
    """
    Random time stretching/compression via linear interpolation.
    Keeps final length T.
    """
    def __init__(self, min_scale=0.9, max_scale=1.1):
        super().__init__()
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, T)
        C, T = x.shape
        scale = torch.empty(1).uniform_(self.min_scale, self.max_scale).item()
        if abs(scale - 1.0) < 1e-6:
            return x

        new_len = max(2, int(round(T * scale)))
        # interpolate needs (N, C, L)
        y = F.interpolate(x.unsqueeze(0), size=new_len, mode="linear", align_corners=False)
        y = y.squeeze(0)

        # back to T
        y = F.interpolate(y.unsqueeze(0), size=T, mode="linear", align_corners=False).squeeze(0)
        return y


class RandomBaselineWander(nn.Module):
    """
    Add low-frequency baseline wander: sum of a few sinusoids.
    amplitude is relative to signal (after/ before normalize).
    """
    def __init__(self, max_amp=0.15, min_freq=0.05, max_freq=0.5, n_sines=2):
        super().__init__()
        self.max_amp = float(max_amp)
        self.min_freq = float(min_freq)
        self.max_freq = float(max_freq)
        self.n_sines = int(n_sines)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, T = x.shape
        t = torch.linspace(0, 1, T, device=x.device, dtype=x.dtype)  # normalized time
        wander = torch.zeros((T,), device=x.device, dtype=x.dtype)

        for _ in range(self.n_sines):
            freq = torch.empty(1).uniform_(self.min_freq, self.max_freq).item()
            phase = torch.empty(1).uniform_(0, 2 * math.pi).item()
            amp = torch.empty(1).uniform_(0, self.max_amp).item()
            wander = wander + amp * torch.sin(2 * math.pi * freq * t + phase)

        # broadcast to channels
        return x + wander.unsqueeze(0).repeat(C, 1)


class RandomChannelDrop(nn.Module):
    """
    Randomly drop some channels (set to 0).
    Useful for multi-lead training robustness.
    For beat task using only Lead II, this is usually OFF.
    """
    def __init__(self, drop_prob=0.2):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, T = x.shape
        if C <= 1:
            return x
        mask = (torch.rand(C, device=x.device) > self.drop_prob).to(x.dtype)
        # ensure not all dropped
        if mask.sum().item() < 1:
            mask[torch.randint(0, C, (1,)).item()] = 1.0
        return x * mask.view(C, 1)


def build_ecg_transforms(
    is_train=True,
    normalize=True,
    normalize_last=True,

    # existing augs
    random_gain=True,
    random_noise=True,
    random_mask=False,

    # new augs
    random_shift=True,
    random_stretch=True,
    random_baseline=True,
    random_chdrop=False,

    # probs
    p_gain=0.5,
    p_noise=0.5,
    p_mask=0.2,
    p_shift=0.5,
    p_stretch=0.3,
    p_baseline=0.3,
    p_chdrop=0.1,

    # hyperparams
    gain_min=0.9,
    gain_max=1.1,
    noise_std=0.01,
    mask_ratio=0.1,
    shift_ratio=0.1,
    shift_mode="zero",
    stretch_min=0.9,
    stretch_max=1.1,
    baseline_amp=0.15,
    baseline_fmin=0.05,
    baseline_fmax=0.5,
    baseline_nsines=2,
    chdrop_prob=0.2,
    **kwargs
):
    """
    If normalize_last=True: z-score at the end makes the model less sensitive to amplitude scale,
    but it also reduces the effect of gain/noise amplitude differences.
    If normalize_last=False: normalize first, then apply augs to preserve amplitude/noise variations.
    """

    transforms = []

    if is_train:
        if random_shift:
            transforms.append(RandomApply(RandomTimeShift(max_shift_ratio=shift_ratio, mode=shift_mode), p=p_shift))
        if random_stretch:
            transforms.append(RandomApply(RandomTimeStretch(min_scale=stretch_min, max_scale=stretch_max), p=p_stretch))
        if random_baseline:
            transforms.append(RandomApply(RandomBaselineWander(
                max_amp=baseline_amp, min_freq=baseline_fmin, max_freq=baseline_fmax, n_sines=baseline_nsines
            ), p=p_baseline))

        if random_gain:
            transforms.append(RandomApply(RandomGain(min_gain=gain_min, max_gain=gain_max), p=p_gain))
        if random_noise:
            transforms.append(RandomApply(RandomNoise(std=noise_std), p=p_noise))
        if random_mask:
            transforms.append(RandomApply(RandomMask(max_ratio=mask_ratio), p=p_mask))

        if random_chdrop:
            transforms.append(RandomApply(RandomChannelDrop(drop_prob=chdrop_prob), p=p_chdrop))

    # normalization
    if normalize and normalize_last:
        transforms.append(ZScoreNormalize())
    elif normalize and not normalize_last:
        transforms.insert(0, ZScoreNormalize())

    return nn.Sequential(*transforms)