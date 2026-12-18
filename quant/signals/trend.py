"""Daily long-only Binance spot trend-following sleeve (sleeve B).

Universe is refreshed on the first run day and on the 1st of each UTC month: top 10 liquid
non-stable/non-leveraged USDT spot pairs with >= 180 days of history and complete last 7 days,
ranked by 90-day median quote volume.

Each day uses bars strictly prior to `day` (close <= day - 1):
  - Trend signal: average sign of 20d, 60d, and 120d log returns, clipped at 0 (long-only).
  - Volatility scaling: target 50% annualized vol using 60-day realized log-return volatility
    (capped at 1.0x), divided equally across the top 10 universe slots.
  - Rebalance band: holds drifted positions unless `|desired - drifted| > 2%` or exiting to 0.
"""

from dataclasses import dataclass
from math import fsum

import numpy as np
import pandas as pd

from quant.nat import not_nat
from quant.signals.persistence import utc_stamp, validate_wide
from quant.universe import EXCLUDED_BASES, leveraged_known_days

TCN_SLEEVE_WEIGHT = 0.669608
TREND_SLEEVE_WEIGHT = 0.330392
DAY = not_nat(pd.Timedelta(days=1))

_TOP_N = 10
_BAND = 0.02
_MIN_HISTORY_DAYS = 180
_RECENT_DAYS = 7
_VOLUME_DAYS = 90
_LOOKBACKS = (20, 60, 120)
_TARGET_VOLATILITY = 0.50
_VOLATILITY_DAYS = 60
TREND_ONE_WAY_FEE = 0.0015

TREND_PARAMETERS = {
    "top_n": _TOP_N,
    "volume_days": _VOLUME_DAYS,
    "min_history": _MIN_HISTORY_DAYS,
    "recent_days": _RECENT_DAYS,
    "lookbacks": list(_LOOKBACKS),
    "target_vol": _TARGET_VOLATILITY,
    "vol_days": _VOLATILITY_DAYS,
    "band": _BAND,
    "cost": TREND_ONE_WAY_FEE,
}


def _spot_roster(symbols: pd.Index) -> list[str]:
    """Static valuation roster. Monthly exclusions must never drop an existing holding."""
    bases = {symbol[:-4] for symbol in symbols if symbol.endswith("USDT")}
    return [base + "USDT" for base in sorted(bases - EXCLUDED_BASES)]


@dataclass(frozen=True, slots=True)
class DailyBars:
    """Contiguous UTC daily close and quote-volume panels over a shared spot symbol roster."""

    close: pd.DataFrame
    quote_volume: pd.DataFrame
    # Supply the full archive registry when the price panel only covers a signal window.
    leveraged_from: dict[str, pd.Timestamp] | None = None

    def __post_init__(self) -> None:
        validate_wide(self.close, "D")
        validate_wide(self.quote_volume, "D")
        if (
            len(self.close) == 0
            or not self.close.index.sort_values().equals(self.quote_volume.index.sort_values())
            or set(self.close.columns) != set(self.quote_volume.columns)
        ):
            raise ValueError("Daily close and quote_volume panels must share index and columns")
        grid = self.close.index.sort_values()
        if (grid[1:] - grid[:-1] != DAY).any():
            raise ValueError("Trend sleeve requires a consecutive daily grid with explicit gaps")
        if self.leveraged_from is None:
            close = self.close.sort_index()
            valid = np.isfinite(close) & (close > 0)
            observed = valid.any() & close.columns.str.endswith("USDT")
            first = valid.loc[:, observed].idxmax().rename_axis("symbol").reset_index(name="date")
            object.__setattr__(self, "leveraged_from", leveraged_known_days(first))


@dataclass(frozen=True, slots=True)
class TrendSignal:
    """Daily universe membership and unbanded target weights computed before `day` opens."""

    day: pd.Timestamp
    members: tuple[str, ...]
    indicator_targets: pd.Series

    @property
    def available_at(self) -> pd.Timestamp:
        return self.day

    @property
    def close_at(self) -> pd.Timestamp:
        return self.day + DAY


@dataclass(frozen=True, slots=True)
class SpotTarget:
    """Banded end-of-day long-only spot target weights and residual cash weight."""

    close_at: pd.Timestamp
    weights: pd.Series
    cash_weight: float


def signal_for_day(
    daily: DailyBars,
    day: pd.Timestamp,
    first: pd.Timestamp,
    *,
    previous: TrendSignal | None = None,
) -> TrendSignal:
    """Compute target weights for `day` using daily bars strictly before `day`.

    Membership refreshes on `first` and on the 1st of every UTC month; all other days
    carry `previous.members`.
    """
    day, first = utc_stamp(day), utc_stamp(first)
    if (
        day < first
        or day != day.floor("D")
        or first != first.floor("D")
        or day - DAY not in daily.close.index
    ):
        raise ValueError("Invalid trend run date or missing previous daily bar")
    symbols = _spot_roster(daily.close.columns)
    close = daily.close.loc[daily.close.index < day, symbols].sort_index()
    if len(close) < _MIN_HISTORY_DAYS:
        raise ValueError("Trend sleeve requires at least 180 daily bars of history")
    has = np.isfinite(close) & (close > 0)

    if day == first or day.day == 1:
        history_ok = has.loc[has.index <= day - _MIN_HISTORY_DAYS * DAY].any(axis=0)
        recent_ok = has.iloc[-_RECENT_DAYS:].all(axis=0)
        volume = daily.quote_volume.reindex(index=close.index[-_VOLUME_DAYS:], columns=symbols)
        median = volume.where(has.iloc[-_VOLUME_DAYS:]).median(axis=0)
        known = pd.to_datetime(median.index.map(daily.leveraged_from or {}), utc=True)
        allowed = known.isna() | (known > day)
        eligible = median[history_ok & recent_ok & np.isfinite(median) & allowed]
        members = tuple(eligible.sort_values(ascending=False, kind="stable").index[:_TOP_N])
    else:
        if previous is None or previous.day != day - DAY:
            raise ValueError("Trend sleeve requires the previous day's membership state")
        members = previous.members
        if not set(members) <= set(symbols):
            raise ValueError("Previous trend membership does not match the spot roster")

    logc = np.log(close.where(has).ffill())
    indicator = sum(np.sign(logc.iloc[-1] - logc.iloc[-1 - lag]) for lag in _LOOKBACKS)
    returns = logc.iloc[-(_VOLATILITY_DAYS + 1) :].diff().iloc[1:]
    volatility = returns.std(ddof=1, skipna=False) * np.sqrt(365)
    scale = (_TARGET_VOLATILITY / volatility).clip(upper=1.0)
    desired = ((indicator / len(_LOOKBACKS)).clip(lower=0.0) * scale / _TOP_N).fillna(0.0)
    desired.loc[~desired.index.isin(members)] = 0.0
    return TrendSignal(day, members, desired)


def mark_for_day(daily: DailyBars, day: pd.Timestamp, as_of: pd.Timestamp) -> pd.Series:
    """Return end-of-day spot close marks (carrying forward the last valid close on gaps)."""
    day = utc_stamp(day)
    if day not in daily.close.index or utc_stamp(as_of) < day + DAY:
        raise ValueError("Trend mark requires the daily bar close")
    close = daily.close.loc[daily.close.index <= day, _spot_roster(daily.close.columns)]
    return close.sort_index().where(np.isfinite(close) & (close > 0)).ffill().iloc[-1]


def apply_band(signal: TrendSignal, drifted_weights: pd.Series, as_of: pd.Timestamp) -> SpotTarget:
    """Apply the 2% rebalance no-trade band to end-of-day drifted holdings."""
    if utc_stamp(as_of) < signal.close_at:
        raise ValueError("Applying the rebalance band requires the daily close")
    if (
        drifted_weights.index.has_duplicates
        or not drifted_weights.index.isin(signal.indicator_targets.index).all()
        or not np.isfinite(drifted_weights).all()
        or (drifted_weights < 0).any()
    ):
        raise ValueError("Expected finite long-only spot holdings")
    desired = signal.indicator_targets
    drifted = drifted_weights.reindex(desired.index, fill_value=0.0)
    move = ((desired - drifted).abs() > _BAND) | ((desired == 0) & (drifted != 0))
    weights = desired.where(move, drifted)
    return SpotTarget(signal.close_at, weights, 1.0 - fsum(weights))


@dataclass(frozen=True, slots=True)
class TrendReplay:
    """Daily net returns, gross exposure, turnover, and ending state of a trend replay."""

    daily: pd.DataFrame
    weights: pd.Series
    signal: TrendSignal | None


def replay(daily: DailyBars, first: pd.Timestamp, end: pd.Timestamp) -> TrendReplay:
    """Simulate the daily trend sleeve across `[first, end)` from a flat book.

    Each day earns close-to-close returns on prior holdings, drifts those weights, trades to
    the banded target at day close, and pays `TREND_ONE_WAY_FEE * turnover`.
    """
    first, end = utc_stamp(first), utc_stamp(end)
    grid = daily.close.index.sort_values()
    if end <= first:
        raise ValueError("Trend replay needs at least one day")
    if grid[-1] != end - DAY:
        raise ValueError("Trend replay requires daily bars through the last replayed day only")
    universe = _spot_roster(daily.close.columns)
    close = daily.close.reindex(index=grid, columns=universe)
    held = close.where(np.isfinite(close) & (close > 0)).ffill()
    returns = (held / held.shift(1) - 1.0).fillna(0.0)
    weights = pd.Series(0.0, index=universe)
    signal = None
    rows = []
    # fsum keeps reductions invariant when unseen symbols add zeros to the book.
    for day in pd.date_range(first, end, freq="D", inclusive="left"):
        earned = fsum(weights * returns.loc[day])
        if 1.0 + earned != 0:
            weights = weights * (1.0 + returns.loc[day]) / (1.0 + earned)
        signal = signal_for_day(daily, day, first, previous=signal)
        drifted = weights.reindex(signal.indicator_targets.index, fill_value=0.0)
        target = apply_band(signal, drifted, day + DAY).weights.reindex(universe, fill_value=0.0)
        turnover = fsum((target - weights).abs())
        rows.append((day, earned - TREND_ONE_WAY_FEE * turnover, fsum(target), turnover))
        weights = target
    frame = pd.DataFrame(rows, columns=["date", "net", "gross", "turnover"]).set_index("date")
    return TrendReplay(frame, weights, signal)
