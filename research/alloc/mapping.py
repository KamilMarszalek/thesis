"""ALLOC-DESIGN-0: the one place a long/short allocator may touch the frozen XSEC-7 book.

The insertion point is the output of `sizing.size_legs`, one signal timestamp at a time, before
the twelve-sleeve aggregation and before the PORT-1 blend. There, and only there, the two legs
are disjoint sets of names with a known gross each, so a leg can be scaled by one common
multiplier without touching which names are held or how the leg is split between them.

The mapping is frozen ex ante and has no free parameter left:

    a_t = 2 p_t - 1
    q_t = clip(q0_t + 0.25 a_t, 0.25, 0.75)
    L_t = q_t G0_t,   S_t = (1 - q_t) G0_t

It is applied as two multipliers, c_L = q_t / q0_t and c_S = (1 - q_t) / (1 - q0_t), rather
than as L_t / L0_t. For p_t = 0.5 the tilt is exactly 0.0 in IEEE arithmetic, q_t is q0_t
bit for bit, both ratios are exactly 1.0, and every weight is returned unchanged -- which is
what makes the neutral allocator reproduce the frozen book rather than approximate it.
"""

import numpy as np
import pandas as pd

DELTA_MAX = 0.25
SHARE_BOUNDS = (0.25, 0.75)
NEUTRAL_P = 0.5


def leg_gross(weights):
    """Long gross, short gross, total gross and long share per signal timestamp."""
    positive = weights.weight.clip(lower=0.0)
    negative = (-weights.weight).clip(lower=0.0)
    frame = pd.DataFrame(
        dict(timestamp=weights.timestamp.to_numpy(), long=positive.to_numpy(),
             short=negative.to_numpy(), n_long=(weights.weight > 0).to_numpy().astype(int),
             n_short=(weights.weight < 0).to_numpy().astype(int))
    )
    out = frame.groupby("timestamp", sort=True).sum()
    out["gross"] = out.long + out.short
    out["q0"] = out.long / out.gross
    out["net"] = out.long - out.short
    return out


def target_share(q0, p, delta_max=DELTA_MAX, bounds=SHARE_BOUNDS):
    """The frozen continuous mapping. No threshold, no dead zone, no discretisation."""
    a = 2.0 * np.asarray(p, dtype=float) - 1.0
    return np.clip(np.asarray(q0, dtype=float) + delta_max * a, bounds[0], bounds[1])


def allocate(weights, p):
    """Rescale each leg of a signal-level book by one common multiplier per timestamp.

    `weights` is long form (timestamp, symbol, weight); `p` maps every timestamp to a number
    in [0, 1]. A timestamp without p, or with a leg that is empty, is refused rather than
    handled: both would need a rule this phase has not frozen.
    """
    gross = leg_gross(weights)
    if ((gross.n_long == 0) | (gross.n_short == 0)).any():
        raise ValueError("A signal timestamp has an empty leg; the leg split is undefined there")
    p = pd.Series(p).reindex(gross.index)
    if p.isna().any():
        raise ValueError("Every signal timestamp needs an allocator probability")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("Allocator probabilities must lie in [0, 1]")
    q = pd.Series(target_share(gross.q0.to_numpy(), p.to_numpy()), index=gross.index)
    c_long = q / gross.q0
    c_short = (1.0 - q) / (1.0 - gross.q0)
    stamps = weights.timestamp
    multiplier = np.where(
        weights.weight.to_numpy() > 0,
        c_long.reindex(stamps).to_numpy(),
        c_short.reindex(stamps).to_numpy(),
    )
    out = weights.copy()
    out["weight"] = weights.weight.to_numpy() * multiplier
    return out
