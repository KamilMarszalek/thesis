"""Causal quintile membership and equal- or magnitude-weighted target legs."""

import hashlib

import numpy as np
import pandas as pd

from crypto_quant.predictions.contracts import canonical_metadata_bytes

from .persistence import MIN_NAMES

CAUSAL_TIE_POLICY_ID = "SP550_B1_CAUSAL_ASOF_TIES_V1"
CAUSAL_TIE_POLICY_CONFIG = canonical_metadata_bytes(
    {
        "schema": "SP550_B1_TIE_POLICY_CONFIG_V1",
        "id": CAUSAL_TIE_POLICY_ID,
        "population": "single_finalized_origin_eligible_population",
        "primary_long": "descending",
        "primary_short": "ascending",
        "tie_equality": "exact_numeric",
        "secondary_both_legs": "exact_archival_symbol_unicode_ascending",
        "duplicate_symbols": "reject",
        "legs": "independent",
        "overlapping_weights": "add_signed_then_omit_zero",
    }
)
CAUSAL_TIE_POLICY_SHA256 = hashlib.sha256(CAUSAL_TIE_POLICY_CONFIG).hexdigest()


def select_quintiles(scores: pd.Series) -> tuple[pd.Index, pd.Index]:
    """Return each leg's selected symbols in precedence order before sizing."""
    if scores.index.has_duplicates:
        raise ValueError("Duplicate symbol in target cross-section")
    if any(not isinstance(symbol, str) or not symbol for symbol in scores.index):
        raise ValueError("Expected nonempty archived symbols")
    finite = scores[np.isfinite(scores)]
    if len(finite) < MIN_NAMES:
        return finite.index[:0], finite.index[:0]
    ordered = finite.reindex(sorted(finite.index))
    count = len(ordered) // 5
    long = ordered.sort_values(ascending=False, kind="stable").index[:count]
    short = ordered.sort_values(ascending=True, kind="stable").index[:count]
    return long, short


def size_target(scores: pd.Series, strength: pd.Series | None = None) -> pd.Series:
    """Size the independently selected legs and net signed weights by symbol."""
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
