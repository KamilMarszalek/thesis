"""Cross-sectional perpetual futures sleeve: TCN + 7-day momentum blend and 12-tranche book.

Decision timeline (UTC candle-open stamps):
  - Origin `t`: model scores become available at `t + 1h` (when spot candle `t` closes).
  - Finalization at `t + 2h`: perpetual closes at `t` and `t + 1h` confirm tradability;
    72h persistent ranks & strengths are sized into TCN weights (magnitude-weighted quintiles)
    and weekly momentum weights (equal-weighted `return_168h_rank` quintiles), then blended 50/50.
  - Desired book for bar `r`: average of the 12 finalized tranches from origins `r - 13h .. r - 2h`,
    executed at the close of bar `r` (`r + 1h`).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum

import numpy as np
import pandas as pd

from quant.signals.persistence import (
    HOUR,
    HourlySchedule,
    persistent_signals,
    utc_stamp,
    validate_wide,
)
from quant.signals.sizing import size_target

TARGET_INDEX = ["timestamp", "symbol"]
TRANCHE_COUNT = 12
DEFAULT_TCN_BLEND_SHARE = 0.5


@dataclass(frozen=True, slots=True)
class TargetWeights:
    """Validated `(timestamp, symbol) -> weight` target table over an `HourlySchedule`."""

    schedule: HourlySchedule
    name: str
    weights: pd.Series

    def __post_init__(self) -> None:
        index = self.weights.index
        if not isinstance(index, pd.MultiIndex) or list(index.names) != TARGET_INDEX:
            raise ValueError("Expected MultiIndex with levels ('timestamp', 'symbol')")
        if index.has_duplicates or not np.isfinite(self.weights).all():
            raise ValueError("Duplicate target key or non-finite weight")
        weights = self.weights.copy()
        if len(index):
            stamps = index.get_level_values("timestamp")
            if not isinstance(stamps, pd.DatetimeIndex) or stamps.tz is None:
                raise ValueError("Target timestamps must be timezone-aware")
            if not stamps.isin(self.schedule.grid).all():
                raise ValueError("Target timestamps fall outside the schedule")
            if any(not isinstance(s, str) or not s for s in index.get_level_values("symbol")):
                raise ValueError("Expected non-empty symbol names")
            weights.index = pd.MultiIndex.from_arrays(
                [stamps.tz_convert("UTC"), index.get_level_values("symbol")], names=TARGET_INDEX
            )
        object.__setattr__(self, "weights", weights.sort_index())


@dataclass(frozen=True, slots=True)
class FuturesSupport:
    """Persistent ranks, strengths, and tradability mask for finalized decision origins."""

    schedule: HourlySchedule
    ranks: pd.DataFrame
    strength: pd.DataFrame
    members: pd.DataFrame


def prepare_futures(
    scores: pd.DataFrame,
    schedule: HourlySchedule,
    closes: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    available_from: Mapping[str, pd.Timestamp] | None = None,
) -> FuturesSupport:
    """Compute 72h persistent signals and mark symbols eligible for sizing at each finalized origin.

    An origin `t` is finalized once `t + 2h <= as_of`. A symbol is eligible at `t` when it has
    a finite 72h persistent rank, valid positive perpetual closes at both `t` and `t + 1h`, and
    (if `available_from` is supplied) `t + 2h >= available_from[symbol]`.
    """
    now = utc_stamp(as_of)
    validate_wide(scores, "h")
    validate_wide(closes, "h")
    candidates = schedule.grid[:-2]  # Final two origins cannot enter any in-schedule tranche.
    finalized = candidates[candidates + 2 * HOUR <= now]
    ranks, strength = persistent_signals(scores.reindex(finalized))

    close0 = closes.reindex(index=finalized, columns=ranks.columns)
    close1 = closes.reindex(index=finalized + HOUR, columns=ranks.columns)
    close1.index = finalized
    valid_prices = np.isfinite(close0) & (close0 > 0) & np.isfinite(close1) & (close1 > 0)

    if available_from is None:
        members = ranks.notna() & valid_prices
    else:
        clock = pd.Series(finalized + 2 * HOUR, index=finalized)
        since = pd.Series(
            {
                symbol: utc_stamp(available_from[symbol])
                for symbol in ranks.columns
                if symbol in available_from
            },
            dtype="datetime64[ns, UTC]",
        ).reindex(ranks.columns)
        known = pd.DataFrame(
            clock.to_numpy()[:, None] >= since.to_numpy()[None, :],
            index=finalized,
            columns=ranks.columns,
        )
        members = ranks.notna() & valid_prices & known

    return FuturesSupport(schedule, ranks, strength, members)


def _rows_at(stamp: pd.Timestamp, weights: pd.Series) -> pd.Series:
    index = pd.MultiIndex.from_product([[stamp], weights.index], names=TARGET_INDEX)
    return pd.Series(weights.to_numpy(), index=index, dtype=float)


def _combine_rows(rows: list[pd.Series]) -> pd.Series:
    return (
        pd.concat(rows)
        if rows
        else pd.Series(dtype=float, index=pd.MultiIndex.from_arrays([[], []], names=TARGET_INDEX))
    )


def tcn_weights(support: FuturesSupport) -> TargetWeights:
    """Size magnitude-weighted TCN quintile legs over eligible assets at each finalized origin."""
    out = []
    for stamp in pd.DatetimeIndex(support.members.index):
        members = support.members.loc[stamp]
        sized = size_target(support.ranks.loc[stamp, members], support.strength.loc[stamp, members])
        if not sized.empty:
            out.append(_rows_at(stamp, sized))
    return TargetWeights(support.schedule, "tcn", _combine_rows(out))


def momentum_weights(support: FuturesSupport, weekly_ranks: pd.DataFrame) -> TargetWeights:
    """Size equal-weighted 7-day momentum (`return_168h_rank`) quintile legs on the same support."""
    validate_wide(weekly_ranks, "h")
    aligned = weekly_ranks.reindex(index=support.ranks.index, columns=support.ranks.columns)
    if (support.ranks.notna() & ~np.isfinite(aligned)).to_numpy().any():
        raise ValueError("Missing or non-finite weekly momentum rank for a ready origin")
    out = []
    for stamp in pd.DatetimeIndex(support.members.index):
        members = support.members.loc[stamp]
        sized = size_target(aligned.loc[stamp, members])
        if not sized.empty:
            out.append(_rows_at(stamp, sized))
    return TargetWeights(support.schedule, "momentum", _combine_rows(out))


def blend_weights(
    tcn: TargetWeights,
    momentum: TargetWeights,
    *,
    tcn_share: float = DEFAULT_TCN_BLEND_SHARE,
) -> TargetWeights:
    """Combine TCN and weekly momentum targets at the signal level (default 50/50)."""
    if not isinstance(tcn, TargetWeights) or not isinstance(momentum, TargetWeights):
        raise ValueError("Expected TargetWeights inputs")
    if tcn.schedule != momentum.schedule:
        raise ValueError("Target components must share the same schedule")
    if (tcn.name, momentum.name) != ("tcn", "momentum"):
        raise ValueError("Expected ('tcn', 'momentum') targets in that order")
    if not 0.0 <= tcn_share <= 1.0:
        raise ValueError("tcn_share must be in [0, 1]")
    blended = (tcn_share * tcn.weights).add((1.0 - tcn_share) * momentum.weights, fill_value=0.0)
    return TargetWeights(tcn.schedule, "tcn+momentum", blended[blended != 0])


def desired_book(
    targets: TargetWeights,
    as_of: pd.Timestamp,
    *,
    symbols: tuple[str, ...] | None = None,
    last_only: bool = False,
) -> pd.DataFrame:
    """Average origins `r - 13h .. r - 2h` for all closed bars or just the latest one."""
    if not isinstance(targets, TargetWeights):
        raise ValueError("Expected TargetWeights")
    now = utc_stamp(as_of)
    grid = targets.schedule.grid
    grid = grid[grid + HOUR <= now]
    known = targets.weights[
        targets.weights.index.get_level_values("timestamp").isin(grid - 2 * HOUR)
    ]
    wide = known.unstack("symbol").reindex(grid)
    if symbols is not None:
        if len(set(symbols)) != len(symbols) or not wide.columns.isin(symbols).all():
            raise ValueError("Invalid desired book symbol roster")
        wide = wide.reindex(columns=sorted(symbols))
    lagged = wide.fillna(0.0).shift(2, fill_value=0.0)
    if last_only:
        lagged = lagged.tail(TRANCHE_COUNT)
    # Sum each window independently. A cancellation residue changes the nonzero
    # target count used to size every instrument's no-trade band.
    totals = lagged.rolling(TRANCHE_COUNT, min_periods=1).apply(fsum, raw=True)
    return (totals.tail(1) if last_only else totals) / TRANCHE_COUNT
