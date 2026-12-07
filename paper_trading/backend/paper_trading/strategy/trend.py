"""TREND sleeve (sleeve B): `crypto_quant.portfolio.sleeves.trend.replay` on daily spot bars.

The replay walks the session's days from its first TREND day with daily bars closed before each
decision. Cutting the data at any day changes no earlier row (tests/canonical, prefix
invariance), so the application recomputes the session from its first day each time a daily bar
closes and stores the new day(s); the weights after the last day are the current TREND positions.
"""

from dataclasses import dataclass, field

import pandas as pd

from crypto_quant.portfolio.sleeves import trend
from paper_trading.market.bars import load_daily

DAY = pd.Timedelta(days=1)


@dataclass
class TrendResult:
    daily: pd.DataFrame  # index date; net, gross, turnover
    weights: dict = field(default_factory=dict)  # symbol -> weight after the last day
    members: dict = field(default_factory=dict)  # symbol -> True for the last reconstitution's top-N


def panels(daily, history_start, end):
    """Close and quote-volume panels on the consecutive daily grid [history_start, end)."""
    bars = daily.loc[daily.date.ge(history_start) & daily.date.lt(end)]
    grid = pd.date_range(history_start, end, freq="D", inclusive="left")
    close = bars.pivot(index="date", columns="symbol", values="close").reindex(grid)
    volume = bars.pivot(index="date", columns="symbol", values="quote_volume").reindex(grid)
    close.columns = close.columns.astype(str)
    volume.columns = volume.columns.astype(str)
    return trend.Daily(close.rename_axis(columns=None), volume.rename_axis(columns=None))


class TrendEngine:
    def __init__(self, history_start):
        self.history_start = pd.Timestamp(history_start)
        if self.history_start.tzinfo is None:
            self.history_start = self.history_start.tz_localize("UTC")

    def run(self, daily, start, end):
        """Days [start, end); `daily` must hold only bars with date < end (closed before `end`)."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if end <= start:
            return TrendResult(pd.DataFrame(columns=["net", "gross", "turnover"], dtype=float))
        if len(daily) and daily.date.max() >= end:
            raise ValueError("TREND input contains a bar that has not closed by the end of the replay")
        result = trend.replay(panels(daily, self.history_start, end), start, end)
        frame = result.daily.copy()
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        weights = {s: float(w) for s, w in result.weights.items() if w != 0}
        members = dict.fromkeys(result.signal.members, True) if result.signal is not None else {}
        return TrendResult(frame, weights, members)

    @staticmethod
    def load(dirs, end):
        return load_daily(dirs, end)
