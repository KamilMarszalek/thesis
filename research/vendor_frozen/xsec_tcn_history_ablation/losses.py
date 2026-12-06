"""Cost-Aware / Tail-Weighted Pairwise RankNet Losses for TCN-RankNet.

Designed for cross-sectional crypto return ranking under turnover-constrained execution.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def padded_index(sizes: torch.Tensor | list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Local row positions of a batch's timestamps on a [K, N_max] grid, plus validity mask."""
    sizes = torch.as_tensor(sizes, dtype=torch.long, device=device)
    starts = torch.cumsum(sizes, 0) - sizes
    width = int(sizes.max())
    column = torch.arange(width, device=device)
    mask = column[None, :] < sizes[:, None]
    index = torch.where(mask, starts[:, None] + column[None, :], torch.zeros_like(column)[None, :])
    return index, mask


def pad(values: torch.Tensor, index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Scatter 1D row values onto the 2D padded grid."""
    return torch.where(mask, values[index], torch.zeros((), dtype=values.dtype, device=values.device))


def standard_ranknet_loss(scores: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Uniform all-pairs RankNet (standard baseline)."""
    width = scores.shape[1]
    upper = torch.triu(torch.ones(width, width, dtype=torch.bool, device=scores.device), diagonal=1)
    z = torch.sign(targets[:, :, None] - targets[:, None, :])
    d = scores[:, :, None] - scores[:, None, :]
    valid = mask[:, :, None] & mask[:, None, :] & upper & (z != 0)
    pair = F.softplus(-z * d)
    pair = torch.where(valid, pair, torch.zeros((), dtype=pair.dtype, device=pair.device))
    counts = valid.sum(dim=(1, 2))
    has_pairs = counts > 0
    per_timestamp = pair.sum(dim=(1, 2)) / counts.clamp(min=1).to(pair.dtype)
    per_timestamp = torch.where(has_pairs, per_timestamp, torch.zeros_like(per_timestamp))
    return per_timestamp.sum() / has_pairs.sum().clamp(min=1).to(pair.dtype)


def cost_aware_ranknet_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    alpha_tail: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Cost-Aware & Tail-Weighted Pairwise RankNet Loss.

    Weights each pair (i, j) within a timestamp by:
      w_ij = |y_i - y_j| * (1.0 + alpha_tail * is_tail_ij)
    where:
      - |y_i - y_j| downweights noise pairs with negligible return difference,
        preventing the network from fitting micro-fluctuations that cause rank churning.
      - is_tail_ij indicates if either asset belongs to the extreme 20% tails (top/bottom quintiles)
        which constitute the actual traded portfolio legs.
    """
    width = scores.shape[1]
    upper = torch.triu(torch.ones(width, width, dtype=torch.bool, device=scores.device), diagonal=1)
    valid_row = mask[:, :, None] & mask[:, None, :]

    # Fractional rank of targets per timestamp among valid assets:
    is_less = (targets[:, :, None] > targets[:, None, :]) & valid_row
    rank_count = is_less.sum(dim=2).to(scores.dtype)  # shape [B, N]
    n_valid = mask.sum(dim=1, keepdim=True).to(scores.dtype)  # shape [B, 1]
    denom = (n_valid - 1.0).clamp(min=1.0)
    frac_rank = rank_count / denom  # in [0, 1]

    # Extreme quintiles: bottom 20% (short candidates) and top 20% (long candidates)
    is_tail = ((frac_rank <= 0.20) | (frac_rank >= 0.80)) & mask
    is_tail_pair = is_tail[:, :, None] | is_tail[:, None, :]

    # Target divergence and direction
    diff_target = targets[:, :, None] - targets[:, None, :]
    z = torch.sign(diff_target)
    dy = torch.abs(diff_target)

    # Pair weights: magnitude divergence * tail multiplier
    tail_multiplier = 1.0 + alpha_tail * is_tail_pair.to(scores.dtype)
    w_ij = dy * tail_multiplier

    # Valid pairs must have both entries valid, strictly above diagonal, and nonzero target diff
    valid_pair = valid_row & upper & (dy > 0)
    w_ij = torch.where(valid_pair, w_ij, torch.zeros((), dtype=scores.dtype, device=scores.device))

    # Pairwise loss: softplus(-z * (s_i - s_j))
    d = scores[:, :, None] - scores[:, None, :]
    pair_loss = F.softplus(-z * d)

    weighted_loss = torch.where(valid_pair, w_ij * pair_loss, torch.zeros((), dtype=scores.dtype, device=scores.device))
    w_sum = w_ij.sum(dim=(1, 2))
    has_pairs = w_sum > eps

    loss_per_ts = torch.where(has_pairs, weighted_loss.sum(dim=(1, 2)) / w_sum.clamp(min=eps), torch.zeros_like(w_sum))
    return loss_per_ts.sum() / has_pairs.sum().clamp(min=1).to(scores.dtype)


LOSSES = {
    "RANK": standard_ranknet_loss,
    "COST_AWARE": cost_aware_ranknet_loss,
}
