"""Symmetric contrastive state consistency and uncertainty loss weighting."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..models.state_mtm import StateMTMOutput


class StateConsistencyLoss(nn.Module):
    """Match representations of the same example across views against batch negatives."""

<<<<<<< HEAD
    def __init__(self, temperature: float = 0.2):
=======
    def __init__(self, temperature: float = 0.2, same_state_consistency: bool = False):
>>>>>>> e000ef7 (12_4 21:20 V2)
        super().__init__()
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")
        self.temperature = temperature
<<<<<<< HEAD
=======
        self.same_state_consistency = same_state_consistency
>>>>>>> e000ef7 (12_4 21:20 V2)

    def _contrast(self, states: Tensor) -> Tensor:
        # Layout [batch, groups, views, embedding]. Use each ordered view pair.
        views = states.size(2)
        if views < 2:
            return states.sum() * 0
        anchor, positive = torch.where(~torch.eye(views, dtype=torch.bool, device=states.device))
        unit = F.normalize(states.float() if states.dtype in (torch.float16, torch.bfloat16) else states, dim=-1)
        unit = unit.permute(1, 2, 0, 3)
        logits = (unit[:, anchor] @ unit[:, positive].transpose(-1, -2)) / self.temperature
        return -logits.log_softmax(dim=-1).diagonal(dim1=-2, dim2=-1).mean()

    def forward(self, first: StateMTMOutput, second: StateMTMOutput) -> Tensor:
        """Add local consistency across both masks and pooled global two-view consistency."""
<<<<<<< HEAD
        local = (self._contrast(first.local_states) + self._contrast(second.local_states)) / 2
=======
        if self.same_state_consistency:
            local_views = torch.stack(
                (first.local_states.flatten(1, 2), second.local_states.flatten(1, 2)), dim=2
            )
            local = self._contrast(local_views)
        else:
            local = (self._contrast(first.local_states) + self._contrast(second.local_states)) / 2
>>>>>>> e000ef7 (12_4 21:20 V2)
        global_views = torch.stack(
            (first.global_state.mean(dim=1), second.global_state.mean(dim=1)), dim=1
        )
        return local + self._contrast(global_views.unsqueeze(1))


class AutomaticWeightedLoss(nn.Module):
    """Weight each loss with L / (2 p²) + log(1 + p²), with p initialized to one."""

    def __init__(self, num_losses: int = 2):
        super().__init__()
        if num_losses < 1:
            raise ValueError("At least one loss is required.")
        self.log_scales = nn.Parameter(torch.zeros(num_losses))

    def forward(self, *losses: Tensor) -> Tensor:
        if len(losses) != self.log_scales.numel():
            raise ValueError("Pass one loss for each learned scale.")
        log_variance = 2 * self.log_scales
        return (0.5 * torch.stack(losses) * (-log_variance).exp() + F.softplus(log_variance)).sum()
