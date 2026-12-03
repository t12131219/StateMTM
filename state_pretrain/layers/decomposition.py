"""Reversible normalization and multiscale time-series views."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RevINStats:
    mean: Tensor
    scale: Tensor


class RevIN(nn.Module):
    """Normalize over time per sample and channel, with explicit inverse statistics."""

    def __init__(self, num_channels: int, affine: bool = False, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels)) if affine else None
        self.bias = nn.Parameter(torch.zeros(num_channels)) if affine else None

    def forward(self, x: Tensor, visible: Tensor | None = None) -> tuple[Tensor, RevINStats]:
        """Normalize [batch, time, channels] using optionally only visible samples."""
        if visible is None:
            mean = x.mean(dim=1, keepdim=True)
            variance = x.var(dim=1, keepdim=True, unbiased=False)
        else:
            count = visible.sum(dim=1, keepdim=True).clamp_min(1)
            mean = x.masked_fill(~visible, 0).sum(dim=1, keepdim=True) / count
            centered = (x - mean).masked_fill(~visible, 0)
            variance = centered.square().sum(dim=1, keepdim=True) / count
        stats = RevINStats(mean.detach(), (variance + self.eps).sqrt().detach())
        normalized = (x - stats.mean) / stats.scale
        if self.weight is not None:
            normalized = normalized * self.affine_scale() + self.bias
        return normalized, stats

    def affine_scale(self) -> Tensor:
        return self.weight.abs().clamp_min(self.eps)

    def denormalize(self, x: Tensor, stats: RevINStats) -> Tensor:
        """Invert normalization for any sequence length with the same channel count."""
        if self.weight is not None:
            x = (x - self.bias) / self.affine_scale()
        return x * stats.scale + stats.mean


@dataclass(frozen=True)
class DecompositionViews:
    trends: tuple[Tensor, ...]
    seasonals: tuple[Tensor, ...]
    frequency: Tensor


class MultiScaleDecomposition(nn.Module):
    """Extract moving averages, their residuals, and per-patch FFT magnitudes."""

    def __init__(self, kernels: tuple[int, ...] = (3, 9), patch_size: int = 8):
        super().__init__()
        if not kernels or min(kernels) < 1 or patch_size < 1:
            raise ValueError("Kernels and patch size must be positive.")
        self.kernels = kernels
        self.patch_size = patch_size

    def forward(self, x: Tensor, visible: Tensor | None = None) -> DecompositionViews:
        """Return time views as [B, T, C] and frequency as [B, C, patches, bins]."""
        if x.size(1) < self.patch_size or x.size(1) % self.patch_size:
            raise ValueError("Time length must be a positive multiple of patch size.")
        if visible is None:
            visible = torch.ones_like(x[:, :, :1], dtype=torch.bool)
        values = x.masked_fill(~visible, 0).transpose(1, 2)
        support = visible.transpose(1, 2).to(x.dtype)
        trends = []
        for kernel in self.kernels:
            padding = ((kernel - 1) // 2, kernel // 2)
            total = F.avg_pool1d(F.pad(values, padding), kernel, stride=1)
            fraction = F.avg_pool1d(F.pad(support, padding), kernel, stride=1)
            trends.append((total / fraction.clamp_min(1 / kernel)).transpose(1, 2))
        seasonals = tuple(values.transpose(1, 2) - trend for trend in trends)
        patches = values.unfold(-1, self.patch_size, self.patch_size)
        fft_input = patches.float() if patches.dtype in (torch.float16, torch.bfloat16) else patches
        frequency = torch.fft.rfft(fft_input, norm="ortho").abs().to(x.dtype)
        return DecompositionViews(tuple(trends), seasonals, frequency)
