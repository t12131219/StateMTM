"""Cross-attention with signed relative patch offsets."""

import torch
from torch import Tensor, nn


class LagAwareSoftAttention(nn.Module):
    """Attend across channels and positions, optionally keeping top-k keys per head."""

    def __init__(
        self, d_model: int, num_heads: int, max_lag: int, top_k: int | None = None,
        use_lag_bias: bool = True, top_k_ratio: float | None = None,
    ):
        super().__init__()
        if num_heads < 1 or d_model < 1 or d_model % num_heads:
            raise ValueError("d_model must be divisible by a positive num_heads.")
        if max_lag < 0 or (top_k is not None and top_k < 1):
            raise ValueError("max_lag must be nonnegative and top_k must be positive.")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_lag = max_lag
        self.top_k = top_k
        self.top_k_ratio = top_k_ratio
        self.use_lag_bias = use_lag_bias
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.lag_bias = nn.Embedding(2 * max_lag + 1, num_heads)
        nn.init.zeros_(self.lag_bias.weight)

    def forward(
        self, queries: Tensor, context: Tensor, query_positions: Tensor, key_positions: Tensor
    ) -> Tensor:
        """Use [B, tokens, D] inputs and integer positions shaped [B, tokens]."""
        batch, query_count, d_model = queries.shape
        key_count = context.size(1)
        q = self.query(queries).reshape(batch, query_count, self.num_heads, self.head_dim)
        k = self.key(context).reshape(batch, key_count, self.num_heads, self.head_dim)
        v = self.value(context).reshape(batch, key_count, self.num_heads, self.head_dim)
        scores = (q.transpose(1, 2) @ k.permute(0, 2, 3, 1)) * self.head_dim ** -0.5
        if self.use_lag_bias:
            offsets = key_positions[:, None, :] - query_positions[:, :, None]
            offsets = offsets.clamp(-self.max_lag, self.max_lag) + self.max_lag
            scores = scores + self.lag_bias(offsets).permute(0, 3, 1, 2).to(scores.dtype)
        keep = self.top_k
        if keep is None and self.top_k_ratio is not None:
            keep = max(8, int(round(key_count * self.top_k_ratio)))
        if keep is not None and keep < key_count:
            best_scores, best_indices = scores.topk(keep, dim=-1)
            scores = torch.full_like(scores, -torch.inf).scatter(-1, best_indices, best_scores)
        attended = scores.softmax(dim=-1) @ v.transpose(1, 2)
        return self.output(attended.transpose(1, 2).reshape(batch, query_count, d_model))
