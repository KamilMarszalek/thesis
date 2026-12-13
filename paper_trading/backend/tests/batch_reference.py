"""Batch reference implementation of the session strategy using `quant` alone.

Drives `quant.signals.cross_sectional`, `quant.execution.replay_book`, and `quant.funding.ObservedFunding`
over a full session grid so the application's hour-by-hour stateful engines can be verified against
the pure batch calculation.
"""

from dataclasses import dataclass

import pandas as pd

from quant.execution import replay_book
from quant.funding import ObservedFunding
from quant.nat import not_nat
from quant.signals.cross_sectional import (
    TargetWeights,
    blend_weights,
    desired_book,
    momentum_weights,
    prepare_futures,
    tcn_weights,
)
from quant.signals.persistence import HourlySchedule

HOUR = not_nat(pd.Timedelta(hours=1))
WARMUP = 73 * HOUR


@dataclass
class BatchResult:
    blended: pd.DataFrame  # timestamp, symbol, tcn_weight, momentum_weight, weight
    desired: pd.DataFrame  # book rows x symbols
    ledger: pd.DataFrame  # index timestamp


def _wide(scored, column):
    frame = scored.reset_index().pivot(index="timestamp", columns="symbol", values=column)
    frame.columns = pd.Index([str(c) for c in frame.columns], dtype=object)
    return frame.rename_axis(index=None, columns=None)


def _weights(target, stamps):
    weights = target.weights
    keep = weights.index.get_level_values("timestamp").isin(stamps)
    return weights[keep]


def run(scored, prices, observations, start, end, *, spot_closes=None):
    """Run the batch strategy on `[start, end)` given warm-up scores from `start - 73h`."""
    start, end = not_nat(pd.Timestamp(start)), not_nat(pd.Timestamp(end))
    anchor = start - WARMUP
    scored = scored[(scored.index >= anchor) & (scored.index < end)]
    schedule = HourlySchedule(anchor, end)
    scores = _wide(scored, "score").reindex(schedule.grid)
    anchors = _wide(scored, "return_168h_rank").reindex(schedule.grid)
    closes = prices.reindex(index=schedule.grid, columns=scores.columns)
    support = prepare_futures(scores, schedule, closes, end)
    tcn = tcn_weights(support)
    momentum = momentum_weights(support, anchors)
    blended = blend_weights(tcn, momentum)

    origins = schedule.grid[schedule.grid >= start]
    session = _weights(blended, origins)
    frame = session.rename("weight").reset_index()
    for name, part in (("tcn_weight", tcn), ("momentum_weight", momentum)):
        frame = frame.merge(
            _weights(part, origins).rename(name).reset_index(),
            on=["timestamp", "symbol"],
            how="left",
        )
    blended_rows = frame[["timestamp", "symbol", "tcn_weight", "momentum_weight", "weight"]].fillna(
        {"tcn_weight": 0.0, "momentum_weight": 0.0}
    )

    applied = TargetWeights(schedule, "tcn+momentum", session)
    desired = desired_book(applied, end)
    book_grid = HourlySchedule(start, end).grid
    symbols = sorted(set(desired.columns) | set(prices.columns))
    desired = desired.reindex(index=book_grid, columns=symbols, fill_value=0.0)
    ledger = replay_book(
        desired,
        prices.reindex(index=book_grid, columns=symbols),
        ObservedFunding(observations),
        spot_closes=spot_closes,
    )
    return BatchResult(
        blended_rows.sort_values(["timestamp", "symbol"], ignore_index=True), desired, ledger
    )
