"""TREND sleeve (sleeve B): `causal_trend.replay` on daily spot bars closed before the decision day.

The research replay walks month segments from `start` through `end` with the vendored
`trend_continue` loop body. Its audit (`causal_trend.main`) proves prefix invariance: cutting the
daily data at any day changes no earlier row (atol 1e-12). The application therefore recomputes
the whole session from its first day each time a new daily bar closes and appends only the new
day(s); the carried weights at the end of the replay are the current TREND positions.
"""

from dataclasses import dataclass, field

import pandas as pd

from research.tcn_l24_final_2026 import causal_trend, causal_universe

from paper_trading import vendor

DAY = pd.Timedelta(days=1)


@dataclass
class TrendResult:
    daily: pd.DataFrame  # index date; net, gross, turnover
    weights: dict = field(default_factory=dict)  # symbol -> weight after the last day
    members: dict = field(default_factory=dict)  # symbol -> True for the last reconstitution's top-N


def params_from(raw):
    module = vendor.trend()
    values = dict(raw)
    if "lookbacks" in values:
        values["lookbacks"] = tuple(values["lookbacks"])
    return module.TrendParams(**values)


class TrendEngine:
    def __init__(self, history_start, params=None):
        self.module = vendor.trend()
        self.params = params or self.module.TrendParams()
        self.history_start = pd.Timestamp(history_start)
        if self.history_start.tzinfo is None:
            self.history_start = self.history_start.tz_localize("UTC")
        self._continue = vendor.trend_continue()

    def run(self, daily, start, end):
        """Days [start, end); `daily` must hold only bars with date < end (closed before `end`)."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if end <= start:
            return TrendResult(pd.DataFrame(columns=["net", "gross", "turnover"], dtype=float))
        if len(daily) and daily.date.max() >= end:
            raise ValueError("TREND input contains a bar that has not closed by the end of the replay")
        captured = {}

        def continue_trend(data, params, state, left, right):
            if left >= right:
                # `causal_trend.replay` lists month starts with pd.date_range(start + MonthBegin, end,
                # inclusive="left"), which returns [end] when the two are equal (a run that ends exactly
                # one month boundary after `start`). That yields an empty trailing segment (end, end);
                # the research runs never hit it (Jan 1 -> Nov 1). An empty segment changes nothing.
                empty = pd.DataFrame({"net": [], "gross": [], "turnover": []}, dtype=float,
                                     index=pd.DatetimeIndex([], tz="UTC"))
                return empty, state, captured.get("members", {})
            segment, weights, members = self._continue(data, params, state, left, right)
            captured["weights"], captured["members"] = weights, members
            return segment, weights, members

        frame = causal_trend.replay(
            daily,
            self.history_start,
            start,
            end,
            daily_type=self.module.Daily,
            params=self.params,
            continue_trend=continue_trend,
        )
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        return TrendResult(frame, captured.get("weights", {}), captured.get("members", {}))

    @staticmethod
    def load(dirs, end):
        return causal_universe.load_daily(dirs, end)
