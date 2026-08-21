import numpy as np
import pandas as pd
import pytest

from research.scripts.crosscheck_backtest import buy_and_hold_curve, test_window


def _frame(start: str, periods: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="1h", tz="UTC")
    return pd.DataFrame({"open": np.arange(periods, dtype=float) + 1.0}, index=index)


class TestTestWindow:
    def test_without_an_end_it_runs_to_the_last_bar(self):
        frame = _frame("2023-12-31 22:00", 6)

        result = test_window(frame, "2024-01-01", None)

        assert len(result) == 4
        assert result.index[0] == pd.Timestamp("2024-01-01", tz="UTC")

    def test_the_end_is_exclusive(self):
        frame = _frame("2024-01-01", 48)

        result = test_window(frame, "2024-01-01", "2024-01-02")

        assert len(result) == 24
        assert result.index[-1] == pd.Timestamp("2024-01-01 23:00", tz="UTC")

    def test_a_naive_boundary_is_read_as_utc(self):
        frame = _frame("2024-01-01", 48)

        assert len(test_window(frame, "2024-01-01", "2024-01-02")) == 24

    def test_an_unsorted_frame_is_sorted_before_slicing(self):
        frame = _frame("2024-01-01", 48).sample(frac=1.0, random_state=0)

        result = test_window(frame, "2024-01-01", "2024-01-02")

        assert result.index.is_monotonic_increasing
        assert len(result) == 24


class TestBuyAndHoldCurve:
    def test_a_flat_market_loses_exactly_one_side_of_cost(self):
        prices = np.full(10, 100.0)

        equity, bar_returns = buy_and_hold_curve(prices, 2, 1000.0, 0.0015)

        assert len(equity) == 7
        assert equity[-1] == 1000.0 * (1.0 - 0.0015)
        assert bar_returns[0] == pytest.approx(-0.0015)
