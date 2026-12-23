"""Daily spot trend sleeve adapter (sleeve B) backed by `quant.signals.trend.replay`.

With fixed historical observations, the session recomputes
from its first trend day at each daily UTC close and stores the latest day's return and weights.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from paper_trading.market.bars import load_daily
from quant.nat import not_nat
from quant.signals import trend
from quant.universe import leveraged_known_days

DAY = not_nat(pd.Timedelta(days=1))


@dataclass
class TrendResult:
    daily: pd.DataFrame  # index date; net, gross, turnover
    weights: dict[str, float] = field(default_factory=dict)  # symbol -> weight after the last day
    members: dict = field(default_factory=dict)  # symbol -> True for last reconstitution top-N


def panels(daily: pd.DataFrame, history_start: pd.Timestamp, end: pd.Timestamp) -> trend.DailyBars:
    """Build contiguous `[history_start, end)` close and quote-volume panels."""
    bars = daily.loc[daily.date.ge(history_start) & daily.date.lt(end)]
    grid = pd.date_range(history_start, end, freq="D", inclusive="left")
    close = bars.pivot(index="date", columns="symbol", values="close").reindex(grid)
    volume = bars.pivot(index="date", columns="symbol", values="quote_volume").reindex(grid)
    close.columns = close.columns.astype(str)
    volume.columns = volume.columns.astype(str)
    # Retain evidence preceding the signal window, including delisted counterparts.
    observed = daily.loc[
        daily.date.lt(end)
        & daily.symbol.str.endswith("USDT")
        & np.isfinite(daily.close)
        & daily.close.gt(0)
    ]
    known = leveraged_known_days(observed, received_at=observed.get("received_at"))
    return trend.DailyBars(
        close.rename_axis(columns=None), volume.rename_axis(columns=None), leveraged_from=known
    )


class TrendEngine:
    VERSION = "causal-pair-clock-v1"

    def __init__(self, history_start: pd.Timestamp | str) -> None:
        self.history_start = not_nat(pd.Timestamp(history_start))
        if self.history_start.tzinfo is None:
            self.history_start = self.history_start.tz_localize("UTC")

    def run(self, daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> TrendResult:
        """Simulate days `[start, end)` using bars closed strictly before `end`."""
        start, end = not_nat(pd.Timestamp(start)), not_nat(pd.Timestamp(end))
        if end <= start:
            return TrendResult(pd.DataFrame(columns=["net", "gross", "turnover"], dtype=float))
        if len(daily) and daily.date.max() >= end:
            raise ValueError(
                "Trend input contains a bar that has not closed by the end of the replay"
            )
        result = trend.replay(panels(daily, self.history_start, end), start, end)
        frame = result.daily.copy()
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        weights = {str(s): float(w) for s, w in result.weights.items() if w != 0}
        members = dict.fromkeys(result.signal.members, True) if result.signal is not None else {}
        return TrendResult(frame, weights, members)

    @staticmethod
    def load(dirs: list[Path], end: pd.Timestamp) -> pd.DataFrame:
        return load_daily(dirs, end)
