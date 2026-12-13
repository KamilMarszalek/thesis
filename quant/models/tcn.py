"""Causal dilated Temporal Convolutional Network (TCN-RankNet) for cross-sectional ranking.

Maps hourly feature sequences of shape `[batch, channels, sequence_length]` to unconstrained
scalar ranking scores of shape `[batch, 1]`. Left-only causal padding prevents any leakage
from future time steps.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalResidualBlock(nn.Module):
    """Two-layer causal dilated 1D convolutional residual block with GELU activations."""

    def __init__(
        self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = nn.functional.pad(x, (self.pad, 0))
        y1 = self.drop1(self.act1(self.conv1(x1)))

        x2 = nn.functional.pad(y1, (self.pad, 0))
        y2 = self.drop2(self.act2(self.conv2(x2)))
        return x + y2


class TCNRankNet(nn.Module):
    """Lightweight dilated TCN producing a scalar ranking score from the latest time step."""

    def __init__(
        self,
        in_channels: int = 22,
        hidden_channels: int = 16,
        sequence_length: int = 12,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.sequence_length = sequence_length
        if dilations is None:
            # Receptive field R = 1 + sum(4 * d): [1, 2] -> 13 for L<=12; [1, 2, 4] -> 29 for L=24.
            dilations = [1, 2] if sequence_length <= 12 else [1, 2, 4]
        self.dilations = dilations

        self.input_conv = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.input_act = nn.GELU()
        self.input_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TemporalResidualBlock(hidden_channels, kernel_size=3, dilation=d, dropout=dropout)
                for d in self.dilations
            ]
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_channels, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    @property
    def receptive_field(self) -> int:
        return 1 + sum(4 * d for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score causal trajectories `[batch, in_channels, sequence_length]` -> `[batch, 1]`."""
        h = self.input_drop(self.input_act(self.input_conv(x)))
        for block in self.blocks:
            h = block(h)
        return self.head(h[:, :, -1])
