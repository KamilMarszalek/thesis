"""Training objectives compared in the study.  All ranking losses come from the frozen module.

  L0 MSE            mean over rows of (s - z)^2, z = (y - mu) / sd with mu, sd fitted on the
                    fold's (inner-)training targets only (after the same winsor clip)
  L1 RANKNET        frozen standard_ranknet_loss: uniform weight per ordered pair, ties dropped
  L2 RANKNET_DY     frozen cost_aware_ranknet_loss with alpha_tail = 0: weight |y_i - y_j|
  L3 RANKNET_DY_TAIL frozen cost_aware_ranknet_loss with alpha_tail = 2 (the system's loss)

Every loss sees the same padded per-timestamp grid built from whole cross-sections, so the hourly
grouping, tie handling (zero target differences carry no pair) and per-timestamp averaging are
identical for the ranking losses; MSE averages over valid rows of the same batch.
"""

import torch

from research.tcn_input_ablation import common as AB

_FROZEN = None
LOSS_SHA = "43a92b7b4a938b95154d393bcbf805661fa23057ede51870407f17f24257b1f3"
MODEL_SHA = "6cba152c022739668563fbc5ea4cc56f494860ecf5db295cab6e6e535dd213a0"


def frozen():
    global _FROZEN
    if _FROZEN is None:
        _FROZEN = AB.module_at(AB.LOSS_SOURCE, "tes_frozen_losses", LOSS_SHA)
    return _FROZEN


LOSSES = ("L0", "L1", "L2", "L3")


def loss_value(name, scores, targets, mask):
    f = frozen()
    if name == "L3":
        return f.cost_aware_ranknet_loss(scores, targets, mask, alpha_tail=2.0)
    if name == "L2":
        return f.cost_aware_ranknet_loss(scores, targets, mask, alpha_tail=0.0)
    if name == "L1":
        return f.standard_ranknet_loss(scores, targets, mask)
    if name == "L0":
        err = torch.where(mask, (scores - targets) ** 2, torch.zeros((), dtype=scores.dtype, device=scores.device))
        return err.sum() / mask.sum().clamp(min=1).to(scores.dtype)
    raise KeyError(name)


def padded_index(sizes, device):
    return frozen().padded_index(sizes, device)


def pad(values, index, mask):
    return frozen().pad(values, index, mask)
