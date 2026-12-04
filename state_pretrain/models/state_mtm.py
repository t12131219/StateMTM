"""Multi-State Consistency Masked Time-Series Pre-Training."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from ..layers.decomposition import MultiScaleDecomposition, RevIN, RevINStats
from ..layers.soft_connection import LagAwareSoftAttention

Mode = Literal["mode1", "mode2"]


@dataclass(frozen=True)
class StateMTMOutput:
    """Hold the masked reconstruction and representations used for consistency."""

    reconstruction: Tensor  # [B, C, masked patches, patch size]
    targets: Tensor          # Same shape as reconstruction
    mask_indices: Tensor     # [B, masked patches]
    visible_indices: Tensor  # [B, visible patches]
    local_states: Tensor     # [B, groups, views, D]
    global_state: Tensor     # [B, patches, D]


class ForecastingHead(nn.Module):
    """Use a shared linear readout of all unmasked feature and patch tokens."""

    def __init__(self, input_dim: int, horizon: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, horizon)

    def forward(self, encoded: Tensor) -> Tensor:
        return self.linear(encoded.flatten(start_dim=2)).transpose(1, 2)


class ClassificationHead(nn.Module):
    """Classify a global state sequence after learned attention pooling."""

    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)
        self.output = nn.Linear(d_model, num_classes)

    def forward(self, global_state: Tensor) -> Tensor:
        weights = self.score(global_state).softmax(dim=1)
        return self.output((weights * global_state).sum(dim=1))


class StateMTM(nn.Module):
    """Encode [batch, time, channels] windows with shared patch Transformer weights.

    By default, attention keeps all keys for up to 16 channels and keeps 20%
    of keys (with a minimum of eight) above that threshold. An explicit top_k
    overrides the adaptive policy.
    Set use_shared_private=True to enable the private prediction bypass.
    """

    def __init__(
        self,
        num_channels: int,
        context_length: int,
        patch_size: int = 8,
        d_model: int = 32,
        num_heads: int = 4,
        depth: int = 2,
        kernels: tuple[int, ...] = (3, 9),
        mode: Mode = "mode2",
        mask_ratio: float = 0.4,
        max_lag: int | None = None,
        top_k: int | None = None,
        horizon: int = 12,
        num_classes: int | None = None,
        dropout: float = 0.0,
        use_lag_bias: bool = True,
        adaptive_topk: bool = True,
        use_shared_private: bool = False,
        encode_chunk_size: int = 4096,
<<<<<<< HEAD
=======
        arch: Literal["v1", "v2"] = "v1",
>>>>>>> e000ef7 (12_4 21:20 V2)
    ):
        super().__init__()
        if num_channels < 1 or patch_size < 1 or context_length < patch_size:
            raise ValueError("Channels, patch size, and context length must be positive.")
        if context_length % patch_size:
            raise ValueError("Context length must be a multiple of patch size.")
        if mode not in ("mode1", "mode2"):
            raise ValueError("Expected mode1 or mode2.")
        if encode_chunk_size < 1:
            raise ValueError("Encoder chunk size must be positive.")
        if not 0 <= mask_ratio < 1 or depth < 1 or horizon < 1:
            raise ValueError("Expected a mask ratio in [0, 1), positive depth and positive horizon.")
<<<<<<< HEAD
=======
        if arch not in ("v1", "v2"):
            raise ValueError("Expected arch v1 or v2.")
        self.arch = arch
>>>>>>> e000ef7 (12_4 21:20 V2)
        self.mode = mode
        self.encode_chunk_size = encode_chunk_size
        self.mask_ratio = mask_ratio
        self.num_channels = num_channels
        self.context_length = context_length
        self.patch_size = patch_size
        self.num_patches = context_length // patch_size
        self.num_features = 2 * len(kernels) + 1
        self.effective_top_k = top_k
        top_k_ratio = 0.20 if top_k is None and adaptive_topk and num_channels > 16 else None

        self.normalization = RevIN(num_channels)
        self.decomposition = MultiScaleDecomposition(kernels, patch_size)
        self.time_embedding = nn.Linear(patch_size, d_model)
        self.frequency_embedding = nn.Linear(patch_size // 2 + 1, d_model)
        self.position = nn.Embedding(self.num_patches, d_model)
        self.feature = nn.Embedding(self.num_features, d_model)
        self.channel = nn.Embedding(num_channels, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, 4 * d_model, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.state_projection = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
<<<<<<< HEAD
        self.private_proj = nn.Linear(d_model, d_model) if use_shared_private else None
=======
        self.private_proj = nn.Linear(d_model, d_model) if arch == "v1" and use_shared_private else None
>>>>>>> e000ef7 (12_4 21:20 V2)
        self.aggregation = LagAwareSoftAttention(
            d_model, num_heads, self.num_patches - 1 if max_lag is None else max_lag,
            top_k=self.effective_top_k, use_lag_bias=use_lag_bias, top_k_ratio=top_k_ratio,
        )
        self.state_norm = nn.LayerNorm(d_model)
<<<<<<< HEAD
        self.decoder = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, patch_size))
        self.forecasting_head = ForecastingHead(self.num_features * self.num_patches * d_model, horizon)
        self.classification_head = ClassificationHead(d_model, num_classes) if num_classes is not None else None
=======
        if arch == "v1":
            self.decoder = nn.Sequential(
                nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, patch_size),
            )
        self.forecasting_head = ForecastingHead(self.num_features * self.num_patches * d_model, horizon)
        self.classification_head = (
            ClassificationHead(d_model, num_classes) if num_classes is not None and arch == "v1" else None
        )

        if arch == "v2":
            self.mask_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)
            self.v2_channel_decoder = nn.TransformerEncoderLayer(
                d_model, num_heads, 2 * d_model, dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True,
            )
            self.v2_global_gate = nn.Parameter(torch.tensor(0.1))
            self.v2_forecast_gate = nn.Parameter(torch.zeros(1))
            self.v2_patch_head = nn.Linear(d_model, patch_size)
            if num_classes is not None:
                self.v2_classification_pool = nn.Linear(d_model, 1)
                width = d_model + num_channels * d_model
                self.v2_classification_head = nn.Sequential(
                    nn.LayerNorm(width), nn.Dropout(0.1), nn.Linear(width, num_classes),
                )
>>>>>>> e000ef7 (12_4 21:20 V2)

    def _partition(self, x: Tensor, ratio: float) -> tuple[Tensor, Tensor]:
        if not 0 <= ratio < 1:
            raise ValueError("Mask ratio must be in [0, 1).")
        positions = torch.arange(self.num_patches, device=x.device).expand(x.size(0), -1)
        if ratio == 0:
            return positions, positions[:, :0]
        if self.num_patches < 2:
            raise ValueError("Masked pre-training requires at least two patches.")
        masked_count = min(self.num_patches - 1, max(1, int(self.num_patches * ratio)))
        order = torch.rand(positions.shape, device=x.device).argsort(dim=1)
        return order[:, masked_count:].sort(dim=1).values, order[:, :masked_count].sort(dim=1).values

    def _patches(self, x: Tensor) -> Tensor:
        return x.transpose(1, 2).unfold(-1, self.patch_size, self.patch_size)

    def _encode(self, x: Tensor, visible: Tensor) -> tuple[Tensor, RevINStats]:
        visible_patches = torch.zeros(
            x.size(0), self.num_patches, dtype=torch.bool, device=x.device
        ).scatter(1, visible, True)
        sample_mask = visible_patches.repeat_interleave(self.patch_size, dim=1).unsqueeze(-1)
        normalized, stats = self.normalization(x, sample_mask)
        views = self.decomposition(normalized, sample_mask)

        # Gather before embedding so the encoder sees only visible patches.
        batch_indices = torch.arange(x.size(0), device=x.device)[:, None]

        def select(patches: Tensor) -> Tensor:
            return patches.transpose(1, 2)[batch_indices, visible].transpose(1, 2)

        time_views = [
            self.time_embedding(select(self._patches(view)))
            for view in (*views.trends, *views.seasonals)
        ]
        frequency = self.frequency_embedding(select(views.frequency))
        tokens = torch.stack([*time_views, frequency], dim=2)
        tokens = tokens + self.position(visible)[:, None, None] + self.feature.weight[None, None, :, None]
        batch, channels, features, length, width = tokens.shape
        tokens_flat = tokens.reshape(batch * channels * features, length, width)
        # Keep the SDPA batch grid bounded for high-channel inputs.
        if tokens_flat.size(0) > self.encode_chunk_size:
            encoded = torch.cat(
                [self.encoder(chunk) for chunk in tokens_flat.split(self.encode_chunk_size, dim=0)],
                dim=0,
            )
        else:
            encoded = self.encoder(tokens_flat)
        return encoded.reshape(batch, channels, features, length, width), stats

    def _aggregate(self, states: Tensor, visible: Tensor) -> tuple[Tensor, Tensor]:
        batch, channels, features, length, width = states.shape
        query_positions = torch.arange(self.num_patches, device=states.device)[None]
        queries = self.position(query_positions)
        channel_ids = self.channel.weight[None, :, None, :]
        key_positions = visible[:, None, :].expand(-1, channels, -1).reshape(batch, channels * length)

        if self.mode == "mode2":
            local = states.mean(dim=3)
            context = (states.mean(dim=2) + channel_ids).flatten(1, 2)
            fused = self.aggregation(
                queries.expand(batch, -1, -1), context, query_positions, key_positions
            )
        else:
            local = states.mean(dim=3).transpose(1, 2)
            context = states + channel_ids.unsqueeze(2)
            context = context.transpose(1, 2).reshape(batch * features, channels * length, width)
            feature_queries = queries + self.feature.weight[:, None, :]
            feature_queries = feature_queries.repeat(batch, 1, 1)
            feature_states = self.aggregation(
                feature_queries, context, query_positions, key_positions.repeat_interleave(features, dim=0)
            )
            fused = feature_states.reshape(batch, features, self.num_patches, width).mean(dim=1)
        return local, self.state_norm(fused + queries)

    def _check_input(self, x: Tensor) -> None:
        if x.ndim != 3 or x.shape[1:] != (self.context_length, self.num_channels):
            raise ValueError(f"Expected input shape [B, {self.context_length}, {self.num_channels}].")

    def _decode(self, encoded: Tensor, global_state: Tensor, visible: Tensor, positions: Tensor) -> Tensor:
        batch_indices = torch.arange(len(encoded), device=encoded.device)[:, None]
        state = global_state[batch_indices, positions][:, None].expand(-1, self.num_channels, -1, -1)
        if self.private_proj is not None:
            # Use the nearest visible patch from each channel to supply local context.
            nearest = (positions.unsqueeze(-1) - visible.unsqueeze(1)).abs().argmin(dim=-1)
            private = self.private_proj(encoded.mean(dim=2))
            state = state + private.transpose(1, 2)[batch_indices, nearest].transpose(1, 2)
        channels = self.channel.weight[None, :, None, :].expand_as(state)
        return self.decoder(torch.cat((state, channels), dim=-1))

<<<<<<< HEAD
    def reconstruct(self, x: Tensor) -> Tensor:
        """Decode every patch from the unmasked encoder in input units."""
        self._check_input(x)
        visible, _ = self._partition(x, 0.0)
        encoded, stats = self._encode(x, visible)
        _, global_state = self._aggregate(self.state_projection(encoded), visible)
        patches = self._decode(encoded, global_state, visible, visible)
=======
    def _v2_decode_all(self, encoded: Tensor, global_state: Tensor, visible: Tensor) -> Tensor:
        channel_states = encoded.mean(dim=2)
        batch, channels, _, width = channel_states.shape
        indices = visible[:, None, :, None].expand(-1, channels, -1, width)
        tokens = self.mask_token.to(channel_states).expand(batch, channels, self.num_patches, width)
        tokens = tokens.scatter(2, indices, channel_states)
        all_pos = torch.arange(self.num_patches, device=encoded.device)
        tokens = (tokens + self.position(all_pos)).flatten(0, 1)
        decoded = torch.cat([
            self.v2_channel_decoder(chunk) for chunk in tokens.split(self.encode_chunk_size)
        ], dim=0).reshape(batch, channels, self.num_patches, width)
        return self.v2_patch_head(decoded + self.v2_global_gate * global_state[:, None])

    def reconstruct(self, x: Tensor, mask_ratio: float = 0.0) -> Tensor:
        """Decode every patch in input units, optionally from masked v2 inputs."""
        self._check_input(x)
        visible, _ = self._partition(x, mask_ratio if self.arch == "v2" else 0.0)
        encoded, stats = self._encode(x, visible)
        _, global_state = self._aggregate(self.state_projection(encoded), visible)
        if self.arch == "v2":
            patches = self._v2_decode_all(encoded, global_state, visible)
        else:
            patches = self._decode(encoded, global_state, visible, visible)
>>>>>>> e000ef7 (12_4 21:20 V2)
        return self.normalization.denormalize(patches.flatten(2).transpose(1, 2), stats)

    def forward(self, x: Tensor, mask_ratio: float | None = None) -> StateMTMOutput:
        """Sample one masked view and reconstruct its hidden patches in original units."""
        self._check_input(x)
        visible, masked = self._partition(x, self.mask_ratio if mask_ratio is None else mask_ratio)
        encoded, stats = self._encode(x, visible)
        local, global_state = self._aggregate(self.state_projection(encoded), visible)
<<<<<<< HEAD
        reconstruction = self._decode(encoded, global_state, visible, masked)
=======
        batch_indices = torch.arange(x.size(0), device=x.device)[:, None]
        if self.arch == "v2":
            patches = self._v2_decode_all(encoded, global_state, visible)
            reconstruction = patches.transpose(1, 2)[batch_indices, masked].transpose(1, 2)
        else:
            reconstruction = self._decode(encoded, global_state, visible, masked)
>>>>>>> e000ef7 (12_4 21:20 V2)
        reconstruction = (
            reconstruction * stats.scale.transpose(1, 2).unsqueeze(-1)
            + stats.mean.transpose(1, 2).unsqueeze(-1)
        )
<<<<<<< HEAD
        batch_indices = torch.arange(x.size(0), device=x.device)[:, None]
=======
>>>>>>> e000ef7 (12_4 21:20 V2)
        targets = self._patches(x).transpose(1, 2)[batch_indices, masked].transpose(1, 2)
        return StateMTMOutput(reconstruction, targets, masked, visible, local, global_state)

    def forecast(self, x: Tensor) -> Tensor:
        """Predict [batch, horizon, channels] from the unmasked shared encoder."""
        self._check_input(x)
        visible, _ = self._partition(x, 0.0)
        encoded, stats = self._encode(x, visible)
<<<<<<< HEAD
        if self.private_proj is not None:
=======
        if self.arch == "v2":
            _, global_state = self._aggregate(self.state_projection(encoded), visible)
            encoded = encoded + self.v2_forecast_gate * global_state[:, None, None, :, :]
        elif self.private_proj is not None:
>>>>>>> e000ef7 (12_4 21:20 V2)
            _, global_state = self._aggregate(self.state_projection(encoded), visible)
            encoded = self.private_proj(encoded) + global_state[:, None, None, :, :]
        return self.normalization.denormalize(self.forecasting_head(encoded), stats)

    def classify(self, x: Tensor) -> Tensor:
        """Predict class logits from unmasked global states."""
<<<<<<< HEAD
        if self.classification_head is None:
=======
        if self.classification_head is None and not hasattr(self, "v2_classification_head"):
>>>>>>> e000ef7 (12_4 21:20 V2)
            raise ValueError("Specify num_classes to enable classification.")
        self._check_input(x)
        visible, _ = self._partition(x, 0.0)
        encoded, _ = self._encode(x, visible)
        _, global_state = self._aggregate(self.state_projection(encoded), visible)
<<<<<<< HEAD
=======
        if self.arch == "v2":
            weights = self.v2_classification_pool(global_state).softmax(dim=1)
            pooled = (weights * global_state).sum(dim=1)
            channels = encoded.mean(dim=(2, 3)).flatten(1)
            return self.v2_classification_head(torch.cat((pooled, channels), dim=1))
>>>>>>> e000ef7 (12_4 21:20 V2)
        return self.classification_head(global_state)
