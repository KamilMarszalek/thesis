"""Separate daily Binance spot TREND target interface for the SP550 static product."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_quant.predictions.contracts import canonical_metadata_bytes

from .persistence import utc_stamp, validate_wide

FUTURES_RETURN_COEFFICIENT = 0.669608
TREND_RETURN_COEFFICIENT = 0.330392
TREND_DAILY_SHA256 = "443fbb619d878517f143c30126507be6705e5106d1260f6b8b026827343a6e9c"
DAY = pd.Timedelta(days=1)
_TOP_N = 10
_BAND = 0.02

# WT01 research/carry/engine.py static base exclusions.
_EXCLUDED_BASES = frozenset(
    """
USDC BUSD TUSD USDP PAX DAI FDUSD SUSD USDS USDSB USDSOLD UST USTC AEUR EURI XUSD USD1 PYUSD
RLUSD USDE BFUSD EUR GBP AUD TRY BRL RUB UAH NGN ZAR IDRT BIDR JPY PLN RON ARS CZK MXN COP WBTC
WBETH BETH WETH STETH WSOL WNXM RENBTC
""".split()
)


def verify_trend_reference(path: Path) -> None:
    """Bind the frozen daily product input by bytes without calculating returns."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != TREND_DAILY_SHA256:
            raise ValueError("Invalid frozen TREND daily digest")


def _spot_universe(symbols: pd.Index) -> list[str]:
    bases = {symbol[:-4] for symbol in symbols if symbol.endswith("USDT")}
    leveraged = {
        base
        for base in bases
        for own, counterpart in (("UP", "DOWN"), ("DOWN", "UP"), ("BULL", "BEAR"), ("BEAR", "BULL"))
        if base.endswith(own) and base[: -len(own)] and base[: -len(own)] + counterpart in bases
    }
    return [base + "USDT" for base in sorted(bases - _EXCLUDED_BASES - leveraged)]


@dataclass(frozen=True, slots=True)
class Daily:
    """Exact daily bar opens, close and quote-volume panels on a fixed spot source roster."""

    close: pd.DataFrame
    quote_volume: pd.DataFrame

    def __post_init__(self) -> None:
        validate_wide(self.close, "D")
        validate_wide(self.quote_volume, "D")
        if (
            len(self.close) == 0
            or not self.close.index.sort_values().equals(self.quote_volume.index.sort_values())
            or set(self.close.columns) != set(self.quote_volume.columns)
        ):
            raise ValueError("TREND daily close and volume keys must match")
        grid = self.close.index.sort_values()
        if (grid[1:] - grid[:-1] != DAY).any():
            raise ValueError("TREND needs a consecutive daily grid with missing bars explicit")


@dataclass(frozen=True, slots=True)
class TrendSignal:
    day: pd.Timestamp
    members: tuple[str, ...]
    indicator_targets: pd.Series

    @property
    def available_at(self) -> pd.Timestamp:
        return self.day

    @property
    def close_at(self) -> pd.Timestamp:
        return self.day + DAY

    @property
    def sha256(self) -> str:
        payload = canonical_metadata_bytes(
            {
                "schema": "SP550_TREND_SPOT_DAILY_SIGNAL_V1",
                "day": self.day.isoformat(),
                "members": self.members,
                "rows": [
                    [s, float(w).hex()] for s, w in self.indicator_targets.sort_index().items()
                ],
            }
        )
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class SpotTarget:
    close_at: pd.Timestamp
    weights: pd.Series
    cash_weight: float


def signal_for_day(
    daily: Daily,
    day: pd.Timestamp,
    first: pd.Timestamp,
    *,
    previous: TrendSignal | None = None,
) -> TrendSignal:
    """Use bars through day-1, refresh on first/month-open, and retain membership otherwise."""
    day, first = utc_stamp(day), utc_stamp(first)
    if (
        day < first
        or day != day.floor("D")
        or first != first.floor("D")
        or day - DAY not in daily.close.index
    ):
        raise ValueError("Invalid TREND run date or missing previous daily grid row")
    symbols = _spot_universe(daily.close.columns)
    close = daily.close.loc[daily.close.index < day, symbols].sort_index()
    if len(close) < 180:
        raise ValueError("TREND requires 180 daily slots of history before the decision")
    has = np.isfinite(close) & (close > 0)
    if day == first or day.day == 1:
        history_ok = has.loc[has.index <= day - 180 * DAY].any(axis=0)
        recent_ok = has.iloc[-7:].all(axis=0)
        volume = daily.quote_volume.reindex(index=close.index[-90:], columns=symbols)
        median = volume.where(has.iloc[-90:]).median(axis=0)
        eligible = median[history_ok & recent_ok & np.isfinite(median)]
        members = tuple(eligible.sort_values(ascending=False, kind="stable").index[:_TOP_N])
    else:
        if previous is None or previous.day != day - DAY:
            raise ValueError("TREND requires the previous daily membership state")
        members = previous.members
        if not set(members) <= set(symbols):
            raise ValueError("Previous TREND membership does not match the spot roster")

    logc = np.log(close.where(has).ffill())
    indicator = sum(np.sign(logc.iloc[-1] - logc.iloc[-1 - lag]) for lag in (20, 60, 120))
    volatility = logc.iloc[-61:].diff().iloc[1:].std(ddof=1, skipna=False) * np.sqrt(365)
    scale = (0.50 / volatility).clip(upper=1.0)
    desired = ((indicator / 3).clip(lower=0.0) * scale / _TOP_N).fillna(0.0)
    desired.loc[~desired.index.isin(members)] = 0.0
    return TrendSignal(day, members, desired)


def mark_for_day(daily: Daily, day: pd.Timestamp, as_of: pd.Timestamp) -> pd.Series:
    """Return the spot mark at the daily close; missing bars may carry their previous mark."""
    day = utc_stamp(day)
    if day not in daily.close.index or utc_stamp(as_of) < day + DAY:
        raise ValueError("TREND mark requires the daily close")
    close = daily.close.loc[daily.close.index <= day, _spot_universe(daily.close.columns)]
    return close.sort_index().where(np.isfinite(close) & (close > 0)).ffill().iloc[-1]


def apply_band(signal: TrendSignal, drifted_weights: pd.Series, as_of: pd.Timestamp) -> SpotTarget:
    """Apply the historical band to caller-supplied spot holdings drifted to this daily close."""
    if utc_stamp(as_of) < signal.close_at:
        raise ValueError("TREND targets after weight drift require the daily close")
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
    # The archive left residual cash implicit and did not rescue gross after the band.
    return SpotTarget(signal.close_at, weights, 1.0 - float(weights.sum()))
