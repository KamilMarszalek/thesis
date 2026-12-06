"""Magnitude-aware position sizing inside an already-selected long/short book.

XSEC-6 established that a magnitude objective learns something and that the portfolio then
throws it away: the prediction is ranked, the rank is averaged, and the top and bottom
quintiles are held at equal weight. Only the ordering survives. This module changes exactly
one thing -- how much of each leg goes to each already-selected name -- and nothing else.

The strength a name is sized by is the trailing 72 hour mean of its cross-sectionally centred
raw prediction. Centring removes any common shift in the model's output, so sizing responds
to predicted *relative* magnitude rather than to the level of the prediction; the 72 hour mean
gives sizing the same memory the selection already has. Neither step rescales by dispersion,
because a period in which the model predicts a wide spread is a period in which the spread is
genuinely wider.

A name selected into the long leg whose strength is not positive gets no capital rather than
a floor, and a leg with no positive strength at all is simply not held that hour. Both are
the same refusal: inventing a fallback weight would be a second sizing rule.

This module is new rather than an edit to persistence.py, whose bytes are pinned by the
XSEC-5 and XSEC-6 contracts.
"""

import numpy as np
import pandas as pd

from research.xsec.persistence import WINDOW_HOURS, persistent_score

MIN_CROSS_SECTION = 20
LEG_GROSS = 0.5
CONCENTRATION_P99_LIMIT = 0.10
CONCENTRATION_MAX_LIMIT = 0.20


def centred(frame, column, min_assets=MIN_CROSS_SECTION):
    """Prediction minus the cross-sectional median of predictions in the same hour."""
    sizes = frame.groupby(level=0, sort=False).symbol.transform("size")
    usable = frame[(sizes >= min_assets) & np.isfinite(frame[column])][["symbol", column]].copy()
    values = usable[column].astype("float64")
    usable["centred"] = values - values.groupby(level=0, sort=False).transform("median")
    return usable


def wide_centred(frame, column, min_assets=MIN_CROSS_SECTION):
    """Centred predictions on a dense hourly timestamp x symbol grid, gaps left as gaps."""
    table = centred(frame, column, min_assets).reset_index().pivot_table(
        index="timestamp", columns="symbol", values="centred", aggfunc="first"
    )
    grid = pd.date_range(table.index.min(), table.index.max(), freq="h", tz="UTC")
    return table.reindex(grid)


def persistent_strength(frame, column, min_assets=MIN_CROSS_SECTION, window=WINDOW_HOURS):
    """Trailing mean of exactly `window` consecutive centred predictions."""
    return persistent_score(wide_centred(frame, column, min_assets), window=window)


def size_legs(membership, strength, leg_gross=LEG_GROSS):
    """Re-weight an unchanged membership in proportion to positive strength.

    `membership` carries the frozen equal-weight vector: its sign says which leg a name is
    in and its support says which names were selected. Only the magnitudes change here.
    """
    rows = []
    empty_long, empty_short, timestamps = 0, 0, 0
    for stamp, part in membership.groupby("timestamp", sort=True):
        timestamps += 1
        available = strength.reindex(index=[stamp], columns=part.symbol.to_numpy())
        if stamp not in strength.index:
            continue
        values = available.iloc[0]
        for sign, leg in ((1.0, part[part.weight > 0]), (-1.0, part[part.weight < 0])):
            if leg.empty:
                continue
            raw = values.reindex(leg.symbol.to_numpy()).to_numpy(dtype=float)
            positive = np.where(np.isfinite(raw), np.maximum(sign * raw, 0.0), 0.0)
            total = float(positive.sum())
            if total <= 0.0:
                if sign > 0:
                    empty_long += 1
                else:
                    empty_short += 1
                continue
            rows.append(
                pd.DataFrame(
                    dict(
                        timestamp=stamp,
                        symbol=leg.symbol.to_numpy(),
                        weight=sign * leg_gross * positive / total,
                    )
                )
            )
    sized = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["timestamp", "symbol", "weight"])
    )
    sized = sized[sized.weight != 0.0].reset_index(drop=True)
    return sized, dict(
        timestamps=timestamps,
        long_legs_without_strength=empty_long,
        short_legs_without_strength=empty_short,
    )


def leg_concentration(weights):
    """Herfindahl and effective count per leg, from a long-form weight table."""
    rows = []
    for stamp, part in weights.groupby("timestamp", sort=True):
        for name, leg in (("long", part[part.weight > 0]), ("short", part[part.weight < 0])):
            if leg.empty:
                continue
            share = leg.weight.abs() / leg.weight.abs().sum()
            hhi = float((share**2).sum())
            rows.append(
                dict(
                    timestamp=stamp, leg=name, names=int(len(leg)), hhi=hhi,
                    effective_n=1.0 / hhi if hhi > 0 else np.nan,
                    largest_share=float(share.max()),
                )
            )
    return pd.DataFrame(rows)


def concentration_audit(weights):
    """The safety gate's inputs: how big a single name gets in the desired book."""
    absolute = weights.weight.abs()
    return dict(
        rows=int(len(weights)),
        mean_absolute_weight=float(absolute.mean()),
        p95_absolute_weight=float(np.percentile(absolute, 95)),
        p99_absolute_weight=float(np.percentile(absolute, 99)),
        max_absolute_weight=float(absolute.max()),
        p99_limit=CONCENTRATION_P99_LIMIT,
        max_limit=CONCENTRATION_MAX_LIMIT,
        passes=bool(
            np.percentile(absolute, 99) <= CONCENTRATION_P99_LIMIT
            and absolute.max() <= CONCENTRATION_MAX_LIMIT
        ),
    )
