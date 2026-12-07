"""Tests for fixed-capital additive accounting and portfolio performance metrics."""

import pandas as pd
import pytest

from quant.metrics import (
    equity_path,
    hourly_to_daily,
    is_halted,
    product_daily,
    summary_metrics,
)


def test_summary_metrics_handles_empty_and_short_histories():
    empty = summary_metrics([], 10_000.0)
    assert empty["days"] == 0 and empty["equity"] == 10_000.0 and empty["sharpe"] is None

    short = summary_metrics([0.01, -0.005, 0.02], 10_000.0)
    assert short["days"] == 3
    assert short["cumulative_return"] == pytest.approx(0.025)
    assert short["equity"] == pytest.approx(10_250.0)
    assert short["max_drawdown"] == pytest.approx(-0.005)
    # Ratios stay None below 30 closed days.
    assert short["sharpe"] is None
    assert short["sortino"] is None
    assert short["volatility_annual"] is None


def test_summary_metrics_computes_ratios_and_halt_after_min_days():
    days = pd.date_range("2026-01-01", periods=40, freq="D", tz="UTC")
    returns = pd.Series([0.005 if i % 3 else -0.002 for i in range(40)], index=days)
    stats = summary_metrics(returns, 10_000.0)
    assert stats["days"] == 40
    assert stats["sharpe"] > 0 and stats["sortino"] > 0 and stats["volatility_annual"] > 0
    assert stats["hit_rate"] == pytest.approx((returns > 0).mean())

    curve = equity_path(pd.Series([0.05, -0.30, 0.02], index=days[:3]))
    assert is_halted(curve["drawdown"], -0.2146)
    assert not is_halted(curve["drawdown"], -0.50)


def test_hourly_to_daily_and_product_combination():
    hours = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")
    days = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    daily_a = hourly_to_daily(pd.Series(0.001, index=hours), days)
    assert daily_a.tolist() == pytest.approx([0.024, 0.024, 0.0])
    daily_b = pd.Series([0.01, -0.01, 0.02], index=days)
    combined = product_daily(daily_a, daily_b, 0.7, 0.3)
    expected = [0.7 * 0.024 + 0.3 * 0.01, 0.7 * 0.024 - 0.3 * 0.01, 0.006]
    assert combined.tolist() == pytest.approx(expected)
