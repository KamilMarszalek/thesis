"""Hourly signal persistence: 72-hour rolling averages of cross-sectional ranks and strengths."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.nat import not_nat

HOUR = not_nat(pd.Timedelta(hours=1))
MIN_NAMES = 20
WINDOW_HOURS = 72


def utc_stamp(value: pd.Timestamp) -> pd.Timestamp:
    """Validate and normalize a timestamp to UTC."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is None:
        raise ValueError("Expected a timezone-aware timestamp")
    return stamp.tz_convert("UTC")


@dataclass(frozen=True, slots=True)
class HourlySchedule:
    """Contiguous UTC hourly decision grid `[start, end_exclusive)`."""

    start: pd.Timestamp
    end_exclusive: pd.Timestamp

    def __post_init__(self) -> None:
        start, end = utc_stamp(self.start), utc_stamp(self.end_exclusive)
        if start != start.floor("h") or end != end.floor("h") or start >= end:
            raise ValueError("Invalid UTC hourly schedule")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end_exclusive", end)

    @property
    def grid(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, self.end_exclusive, freq="h", inclusive="left")


def validate_wide(frame: pd.DataFrame, frequency: str) -> None:
    """Verify a wide `[timestamp x symbol]` frame has unique aligned UTC timestamps and symbols."""
    index = frame.index
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.tz is None
        or not index.is_unique
        or index.hasnans
        or (index.as_unit("ns").asi8 % pd.Timedelta(f"1{frequency}").value != 0).any()
        or frame.columns.has_duplicates
        or any(not isinstance(symbol, str) or not symbol for symbol in frame.columns)
    ):
        raise ValueError("Expected unique aligned UTC timestamps and non-empty symbol columns")


def persistent_signals(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 72-hour rolling means of hourly percentile ranks and median-centered scores.

    Hours with fewer than `MIN_NAMES` finite scores are masked out before ranking.
    Both outputs require all 72 consecutive hours in the rolling window to be finite.
    """
    validate_wide(scores, "h")
    ordered = scores.sort_index().sort_index(axis=1)
    if len(ordered) and (ordered.index[1:] - ordered.index[:-1] != HOUR).any():
        raise ValueError("Persistence requires a consecutive hourly grid")
    finite = ordered.where(np.isfinite(ordered))
    usable = finite.where(finite.count(axis=1) >= MIN_NAMES, axis=0)
    ranks = usable.rank(axis=1, pct=True, method="average")
    centered = usable.sub(usable.median(axis=1), axis=0)
    return (
        ranks.rolling(WINDOW_HOURS, min_periods=WINDOW_HOURS).mean(),
        centered.rolling(WINDOW_HOURS, min_periods=WINDOW_HOURS).mean(),
    )
