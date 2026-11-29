"""Neural Architecture Definitions for TCN-RankNet with Variable Temporal History Length.

Lightweight Temporal Convolutional Network with Dilated Receptive Fields
for 22-Feature Cross-Sectional Return Ranking in Crypto Asset Portfolios.
Supports ablation of temporal history length L in {6, 12, 24} hours.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalResidualBlock(nn.Module):
    """Causal Dilated 1D Convolutional Residual Block with Weight Normalization."""

    def __init__(
        self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1
    ):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, C, L]
        # First conv with left-only causal padding
        x1 = nn.functional.pad(x, (self.pad, 0))
        y1 = self.drop1(self.act1(self.conv1(x1)))

        # Second conv with left-only causal padding
        x2 = nn.functional.pad(y1, (self.pad, 0))
        y2 = self.drop2(self.act2(self.conv2(x2)))

        return x + y2


class TCNRankNet(nn.Module):
    """
    Temporal Convolutional RankNet (TCN-RankNet).

    Maps an input sequence of hourly feature snapshots X in R^{B x C x L} (C=22 features)
    to an unconstrained real-valued scalar ranking score s in R^{B x 1}.
    """

    def __init__(
        self,
        in_channels: int = 22,
        hidden_channels: int = 16,
        sequence_length: int = 12,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.sequence_length = sequence_length
        if dilations is None:
            # Receptive field R = 1 + sum(4 * d).
            # For L <= 12, [1, 2] yields R = 13 >= 12.
            # For L = 24, [1, 2, 4] yields R = 29 >= 24.
            dilations = [1, 2] if sequence_length <= 12 else [1, 2, 4]
        self.dilations = dilations

        # 1. Input projection
        self.input_conv = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.input_act = nn.GELU()
        self.input_drop = nn.Dropout(dropout)

        # 2. Causal Dilated Residual Blocks
        self.blocks = nn.ModuleList(
            [
                TemporalResidualBlock(hidden_channels, kernel_size=3, dilation=d, dropout=dropout)
                for d in self.dilations
            ]
        )

        # 3. Output Scoring Head (evaluating representation at the most recent time step t)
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
        """
        Forward pass.
        Args:
            x: Tensor of shape [B, C=22, L] representing causal feature trajectories.
        Returns:
            scores: Tensor of shape [B, 1].
        """
        h = self.input_drop(self.input_act(self.input_conv(x)))
        for block in self.blocks:
            h = block(h)

        # Extract representation at the latest time step (index -1)
        h_latest = h[:, :, -1]

        score = self.head(h_latest)
        return score
