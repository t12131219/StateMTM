"""PyTorch baselines that accept standardized [batch, time, channels] windows."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..layers.decomposition import RevIN
from .state_mtm import ForecastingHead


class PatchTSTBaseline(nn.Module):
    """Apply a shared Transformer to overlapping patches of each channel."""

    def __init__(
        self, num_channels: int, context_length: int, patch_size: int = 8,
        d_model: int = 64, depth: int = 2, n_heads: int = 4, horizon: int = 12,
        num_classes: int | None = None, encode_chunk_size: int = 4096,
    ):
        super().__init__()
        if min(num_channels, context_length, patch_size, depth, horizon, encode_chunk_size) < 1:
            raise ValueError("Channels, context, patch size, depth, horizon and chunk size must be positive.")
        if min(d_model, n_heads) < 1 or d_model % n_heads:
            raise ValueError("d_model must be a positive multiple of n_heads.")
        self.num_channels = num_channels
        self.context_length = context_length
        self.encode_chunk_size = encode_chunk_size
        self.patch_size = patch_size
        self.stride = self._patch_stride(patch_size)
        self.num_patches = 1 + (max(0, context_length - patch_size) + self.stride - 1) // self.stride
        self.padding = (self.num_patches - 1) * self.stride + patch_size - context_length

        self.normalization = RevIN(num_channels)
        self.patch_embedding = nn.Linear(patch_size, d_model)
        self.position = nn.Parameter(torch.empty(self.num_patches, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout=0.0, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.forecasting_head = ForecastingHead(self.num_patches * d_model, horizon)
        self.classification_head = (
            nn.Linear(num_channels * d_model, num_classes) if num_classes is not None else None
        )

    def _patch_stride(self, patch_size: int) -> int:
        return max(1, patch_size // 2)

    def _check_input(self, x: Tensor) -> None:
        if x.ndim != 3 or x.shape[1:] != (self.context_length, self.num_channels):
            raise ValueError(f"Expected input shape [B, {self.context_length}, {self.num_channels}].")

    def _patches(self, x: Tensor) -> Tensor:
        channels_first = x.transpose(1, 2)
        if self.padding:
            channels_first = F.pad(channels_first, (0, self.padding), mode="replicate")
        return channels_first.unfold(-1, self.patch_size, self.stride)

    def _encode_chunk(self, patches: Tensor) -> Tensor:
        tokens = self.patch_embedding(patches)
        return self.encoder(tokens + self.position.to(tokens.dtype))

    def _encode(self, patches: Tensor) -> Tensor:
        flat = patches.flatten(0, 1)
        if len(flat) <= self.encode_chunk_size:
            encoded = self._encode_chunk(flat)
        else:
            encoded = torch.cat([
                checkpoint(self._encode_chunk, chunk, use_reentrant=False)
                if torch.is_grad_enabled() and self.patch_embedding.weight.requires_grad
                else self._encode_chunk(chunk)
                for chunk in flat.split(self.encode_chunk_size)
            ])
        return encoded.unflatten(0, patches.shape[:2])

    def forecast(self, x: Tensor) -> Tensor:
        """Predict [batch, horizon, channels] using a shared linear readout."""
        self._check_input(x)
        normalized, stats = self.normalization(x)
        return self.normalization.denormalize(
            self.forecasting_head(self._encode(self._patches(normalized))), stats,
        )

    def classify(self, x: Tensor) -> Tensor:
        """Pool over patches and predict [batch, classes]."""
        self._check_input(x)
        if self.classification_head is None:
            raise ValueError("Specify num_classes to enable classification.")
        normalized, _ = self.normalization(x)
        encoded = self._encode(self._patches(normalized))
        return self.classification_head(encoded.mean(dim=2).flatten(1))


class ShuffleMTMBaseline(PatchTSTBaseline):
    """Reconstruct the original series from masked and channel-shuffled views."""

    def __init__(
        self, num_channels: int, context_length: int, patch_size: int = 8,
        d_model: int = 64, depth: int = 2, n_heads: int = 4, horizon: int = 12,
        num_classes: int | None = None, encode_chunk_size: int = 4096,
        mask_ratio: float = 0.4,
    ):
        super().__init__(
            num_channels, context_length, patch_size, d_model, depth, n_heads, horizon,
            num_classes, encode_chunk_size,
        )
        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must be in (0, 1).")
        self.mask_ratio = mask_ratio
        self.decoder = nn.TransformerDecoderLayer(
            d_model, n_heads, 4 * d_model, dropout=0.0, activation="gelu", batch_first=True,
        )
        self.reconstruction_head = nn.Linear(d_model, patch_size)

    def _patch_stride(self, patch_size: int) -> int:
        return patch_size

    @staticmethod
    def _shuffle_visible(patches: Tensor, hidden: Tensor) -> Tensor:
        # Match the ranks of visible destination slots to randomly ordered donors.
        # Masked slots sort last on both sides and keep their zero values.
        rank = hidden.int().argsort(dim=1, stable=True).argsort(dim=1)
        donors = (torch.rand(hidden.shape, device=patches.device) + hidden).argsort(dim=1)
        indices = donors.gather(1, rank).unsqueeze(-1).expand_as(patches)
        return patches.gather(1, indices)

    def _reconstruct_chunk(self, original: Tensor, mixed: Tensor) -> Tensor:
        decoded = self.decoder(self._encode_chunk(original), self._encode_chunk(mixed))
        return self.reconstruction_head(decoded)

    def pretrain_loss(self, x: Tensor) -> Tensor:
        """Fuse the two masked views by cross-attention and reconstruct normalized patches."""
        self._check_input(x)
        if self.num_patches < 2:
            raise ValueError("ShuffleMTM pretraining requires at least two patches.")
        shape = (len(x), self.num_channels, self.num_patches)
        count = max(1, int(self.num_patches * self.mask_ratio))
        order = torch.rand(shape, device=x.device).argsort(dim=2)
        hidden = torch.zeros(shape, dtype=torch.bool, device=x.device).scatter_(2, order[:, :, :count], True)
        visible = (~hidden).repeat_interleave(self.patch_size, dim=2)[..., :self.context_length]
        normalized, _ = self.normalization(x, visible.transpose(1, 2))
        targets = self._patches(normalized)
        masked = targets.masked_fill(hidden.unsqueeze(-1), 0)
        shuffled = self._shuffle_visible(masked, hidden)

        checkpoint_chunks = torch.is_grad_enabled() and shape[0] * shape[1] > self.encode_chunk_size
        loss = x.new_zeros(())
        chunks = (view.flatten(0, 1).split(self.encode_chunk_size) for view in (masked, shuffled, targets))
        for original, mixed, target in zip(*chunks):
            prediction = (
                checkpoint(self._reconstruct_chunk, original, mixed, use_reentrant=False)
                if checkpoint_chunks else self._reconstruct_chunk(original, mixed)
            )
            loss = loss + F.mse_loss(prediction.float(), target.float(), reduction="sum")
        return loss / targets.numel()


class _CausalBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.padding = 2 * dilation
        self.convolutions = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size=3, dilation=dilation) for _ in range(2)
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        for conv in self.convolutions:
            x = conv(F.pad(F.gelu(x), (self.padding, 0)))
        return x + residual


def _contrast(first: Tensor, second: Tensor) -> Tensor:
    """Compute paired-view InfoNCE along the second axis, excluding self logits."""
    size = first.size(1)
    if size == 1:
        return first.sum() * 0
    views = torch.cat((first, second), dim=1)
    indices = torch.arange(2 * size, device=views.device)
    with torch.autocast(views.device.type, enabled=False):
        views = views.float() if views.dtype in (torch.float16, torch.bfloat16) else views
        logits = views @ views.transpose(1, 2)
        logits = logits.masked_fill(torch.eye(2 * size, device=views.device, dtype=torch.bool), -torch.inf)
        positive = logits[:, indices, (indices + size) % (2 * size)]
        return (logits.logsumexp(dim=-1) - positive).mean()


class TS2VecBaseline(nn.Module):
    """Encode multivariate timestamps jointly with residual causal convolutions."""

    def __init__(
        self, num_channels: int, context_length: int, d_model: int = 64, depth: int = 2,
        horizon: int = 12, num_classes: int | None = None, encode_chunk_size: int = 4096,
    ):
        super().__init__()
        if min(num_channels, context_length, d_model, depth, horizon, encode_chunk_size) < 1:
            raise ValueError("Channels, context, width, depth, horizon and chunk size must be positive.")
        self.num_channels = num_channels
        self.context_length = context_length
        self.encode_chunk_size = encode_chunk_size
        self.input_projection = nn.Linear(num_channels, d_model)
        self.encoder = nn.Sequential(*(_CausalBlock(d_model, 2 ** level) for level in range(depth)))
        self.forecasting_head = nn.Linear(d_model, horizon * num_channels)
        self.classification_head = nn.Linear(d_model, num_classes) if num_classes is not None else None

    def _check_input(self, x: Tensor) -> None:
        if x.ndim != 3 or x.shape[1:] != (self.context_length, self.num_channels):
            raise ValueError(f"Expected input shape [B, {self.context_length}, {self.num_channels}].")

    def _encode(self, x: Tensor, *, mask: bool = False) -> Tensor:
        encoded = []
        for chunk in x.split(self.encode_chunk_size):
            tokens = self.input_projection(chunk)
            if mask:
                hidden = torch.rand(tokens.shape[:2], device=x.device) < 0.5
                tokens = tokens.masked_fill(hidden.unsqueeze(-1), 0)
            encoded.append(self.encoder(tokens.transpose(1, 2)).transpose(1, 2))
        return torch.cat(encoded)

    def pretrain_loss(self, x: Tensor) -> Tensor:
        """Contrast aligned timestamps of overlapping crops at successive pooled scales."""
        self._check_input(x)
        length = x.size(1)
        overlap = int(torch.randint(min(2, length), length + 1, ()))
        start = int(torch.randint(length - overlap + 1, ()))
        end = start + overlap
        left = int(torch.randint(start + 1, ()))
        right = int(torch.randint(end, length + 1, ()))
        # Shift both views together independently for each instance.
        shift = torch.randint(-left, length - right + 1, (len(x), 1), device=x.device)
        rows = torch.arange(len(x), device=x.device)[:, None]
        first = self._encode(x[rows, shift + torch.arange(left, end, device=x.device)], mask=True)
        second = self._encode(x[rows, shift + torch.arange(start, right, device=x.device)], mask=True)
        first, second = first[:, -overlap:], second[:, :overlap]

        losses = []
        while True:
            instance = _contrast(first.transpose(0, 1), second.transpose(0, 1))
            losses.append((instance + _contrast(first, second)) / 2)
            if first.size(1) == 1:
                return torch.stack(losses).mean()
            first, second = (
                F.max_pool1d(view.transpose(1, 2), 2).transpose(1, 2) for view in (first, second)
            )

    def forecast(self, x: Tensor) -> Tensor:
        """Predict [batch, horizon, channels] from the last causal state."""
        self._check_input(x)
        return self.forecasting_head(self._encode(x)[:, -1]).unflatten(1, (-1, self.num_channels))

    def classify(self, x: Tensor) -> Tensor:
        """Max-pool timestamp representations and predict [batch, classes]."""
        self._check_input(x)
        if self.classification_head is None:
            raise ValueError("Specify num_classes to enable classification.")
        return self.classification_head(self._encode(x).amax(dim=1))
