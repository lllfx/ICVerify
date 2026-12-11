"""Static-gate ablation for CMR-Net.

This variant keeps the full multi-scale and multi-delay architecture but
replaces every return-conditioned gate with a learned, sample-independent
feature vector. It is therefore a controlled test of dynamic versus static
feature weighting.
"""

from __future__ import annotations

import torch
from torch import nn

from src.DownGate import DownGate


class StaticFeatureGate(nn.Module):
    """Apply one learned feature vector to every sample and time step."""

    def __init__(self, in_dim: int, delay: int):
        super().__init__()
        self.in_dim = in_dim
        self.delay = delay
        # tanh matches the output range of the dynamic AttentionScore gate.
        # Initializing at one gives a non-degenerate weight of tanh(1) ~= 0.76.
        self.gate_logits = nn.Parameter(torch.ones(in_dim))
        self.attention_weights = None

    @property
    def feature_weights(self) -> torch.Tensor:
        return torch.tanh(self.gate_logits)

    def forward(
        self, x: torch.Tensor, _close: torch.Tensor | None = None
    ) -> torch.Tensor:
        weights = self.feature_weights.view(1, 1, self.in_dim)
        self.attention_weights = weights.detach()
        return x * weights


class DownGate_static(DownGate):
    """CMR-Net with delay-specific but sample-independent feature gates."""

    def __init__(
        self,
        d_model: int = 256,
        in_dim: int = 158,
        seq_len: int = 20,
        delay_lst=None,
        down_count: int = 2,
    ):
        if delay_lst is None:
            delay_lst = [1, 3, 5]
        super().__init__(
            d_model=d_model,
            in_dim=in_dim,
            seq_len=seq_len,
            delay_lst=delay_lst,
            down_count=down_count,
        )
        self.gate_nets = nn.ModuleList(
            StaticFeatureGate(in_dim, delay) for delay in self.delay_lst
        )
