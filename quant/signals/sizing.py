"""Cross-sectional quintile portfolio selection and leg sizing.

Selects the top 20% of finite-scored assets for the long leg and bottom 20% for the short leg,
breaking exact numeric ties deterministically by ascending symbol name. Each leg targets 0.5
gross exposure (1.0 total gross when both legs are active), either equal-weighted or proportional
to directional signal strength.
"""

import numpy as np
import pandas as pd

from quant.signals.persistence import MIN_NAMES


def select_quintiles(scores: pd.Series) -> tuple[pd.Index, pd.Index]:
    """Select long (top 20%) and short (bottom 20%) symbols in deterministic precedence order."""
    if scores.index.has_duplicates:
        raise ValueError("Duplicate symbol in cross-section")
    if any(not isinstance(symbol, str) or not symbol for symbol in scores.index):
        raise ValueError("Expected non-empty symbol names")
    finite = scores[np.isfinite(scores)]
    if len(finite) < MIN_NAMES:
        return finite.index[:0], finite.index[:0]
    ordered = finite.reindex(sorted(finite.index))
    count = len(ordered) // 5
    long = ordered.sort_values(ascending=False, kind="stable").index[:count]
    short = ordered.sort_values(ascending=True, kind="stable").index[:count]
    return long, short


def size_target(scores: pd.Series, strength: pd.Series | None = None) -> pd.Series:
    """Size long/short quintile legs (0.5 gross each) and return non-zero netted weights."""
    long, short = select_quintiles(scores)
    if not len(long):
        return pd.Series(dtype=float)
    legs = []
    for sign, ranked in ((1.0, long), (-1.0, short)):
        names = ranked.sort_values()
        if strength is None:
            leg = pd.Series(sign * 0.5 / len(names), index=names)
        else:
            raw = strength.reindex(names)
            positive = (sign * raw.where(np.isfinite(raw), 0.0)).clip(lower=0.0)
            total = float(positive.sum())
            if total == 0.0:
                continue
            leg = sign * 0.5 * positive / total
        legs.append(leg[leg != 0])
    if not legs:
        return pd.Series(dtype=float)
    net = legs[0].add(legs[1], fill_value=0.0) if len(legs) == 2 else legs[0]
    return net[net != 0].sort_index()
