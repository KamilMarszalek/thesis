"""Tests for observed perpetual funding settlements and coverage states."""

import numpy as np
import pandas as pd

from quant.funding import COMPLETE, OVERDUE, UNKNOWN_RATE, UNKNOWN_START, ObservedFunding


def _settlements(times: list[str], rates: list[float], hours: float = 8.0) -> pd.DataFrame:
    index = pd.DatetimeIndex(times, tz="UTC")
    return pd.DataFrame(
        {"last_funding_rate": rates, "funding_interval_hours": [hours] * len(rates)}, index=index
    )


def test_observed_funding_books_each_settlement_in_its_close_interval():
    events = ObservedFunding(
        {"A": _settlements(["2026-01-01 00:00", "2026-01-01 08:00"], [0.0001, 0.0002])}
    )
    grid = pd.date_range("2025-12-31 23:00", periods=11, freq="h", tz="UTC")
    carried = np.full((len(grid), 1), 2.0)
    cash = events.funding(carried, grid, ["A"])[:, 0]
    assert cash[1] == -2.0 * 0.0001 and cash[9] == -2.0 * 0.0002
    assert np.count_nonzero(cash) == 2

    status = events.coverage(["A", "B"], grid)
    assert status[0, 0] == UNKNOWN_START and (status[1:, 0] == COMPLETE).all()
    assert (status[:, 1] == UNKNOWN_START).all()


def test_observed_funding_coverage_flags_overdue_and_invalid_rates():
    events = ObservedFunding(
        {"A": _settlements(["2026-01-01 00:00", "2026-01-01 08:00"], [0.0001, np.nan])}
    )
    grid = pd.date_range("2026-01-01 00:00", periods=24, freq="h", tz="UTC")
    status = events.coverage(["A"], grid)[:, 0]
    assert (status[:8] == COMPLETE).all() and (status[8:] == UNKNOWN_RATE).all()

    late = ObservedFunding({"A": _settlements(["2026-01-01 00:00"], [0.0001])}).coverage(
        ["A"], grid
    )[:, 0]
    # Stale once the interval opening at u starts 12 h (1.5 cadences) after the settlement.
    assert late[12] == COMPLETE and late[13] == OVERDUE
