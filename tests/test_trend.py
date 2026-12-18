"""Tests for the daily spot trend-following sleeve."""

from math import fsum

import numpy as np
import pandas as pd
import pytest

from quant.signals import trend

DAY = pd.Timedelta(days=1)


def _trend_panel(days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(3)
    grid = pd.date_range("2025-01-01", periods=days, freq="D", tz="UTC")
    names = [f"S{i:02d}USDT" for i in range(14)] + ["USDCUSDT"]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.002, 0.04, (days, len(names))), axis=0)),
        index=grid,
        columns=names,
    )
    close.iloc[250:253, 2] = np.nan
    volume = pd.DataFrame(rng.uniform(1e6, 1e8, close.shape), index=grid, columns=names)
    return close, volume


def test_trend_replay_accounts_returns_drift_band_and_fees():
    close, volume = _trend_panel(300)
    first, end = close.index[200], close.index[-1] + DAY
    result = trend.replay(trend.DailyBars(close, volume), first, end)
    assert len(result.daily) == 100
    assert result.signal is not None and result.signal.day == close.index[-1]
    assert "USDCUSDT" not in result.weights.index
    assert (result.daily.gross <= 1.0 + 1e-12).all() and (result.weights >= 0).all()

    held = close[result.weights.index].ffill()
    returns = (held / held.shift(1) - 1).fillna(0.0)
    weights, signal = pd.Series(0.0, index=result.weights.index), None
    daily = result.daily
    for day, net, turnover_paid in zip(daily.index, daily.net, daily.turnover, strict=True):
        earned = fsum(weights * returns.loc[day])
        weights = weights * (1 + returns.loc[day]) / (1 + earned)
        signal = trend.signal_for_day(trend.DailyBars(close, volume), day, first, previous=signal)
        target = trend.apply_band(signal, weights, day + DAY).weights.reindex(weights.index)
        turnover = fsum((target - weights).abs())
        assert net == earned - trend.TREND_ONE_WAY_FEE * turnover
        assert turnover_paid == turnover
        weights = target
    assert weights.equals(result.weights)


def test_spot_ledger_is_exactly_invariant_to_zero_weight_columns():
    close, volume = _trend_panel(235)
    first, end = close.index[200], close.index[-1] + DAY
    baseline = trend.replay(trend.DailyBars(close, volume), first, end)
    extra = trend.DailyBars(close.assign(AUSDT=np.nan), volume.assign(AUSDT=np.nan))
    extended = trend.replay(extra, first, end)
    pd.testing.assert_frame_equal(baseline.daily, extended.daily, check_exact=True)
    pd.testing.assert_series_equal(
        baseline.weights, extended.weights.drop("AUSDT"), check_exact=True
    )


def test_trend_replay_is_prefix_invariant():
    close, volume = _trend_panel(300)
    first = close.index[200]
    full = trend.replay(trend.DailyBars(close, volume), first, close.index[-1] + DAY).daily
    cut = close.index[260]
    head = trend.replay(trend.DailyBars(close.loc[:cut], volume.loc[:cut]), first, cut + DAY).daily
    pd.testing.assert_frame_equal(head, full.loc[:cut], check_exact=True)
    with pytest.raises(ValueError, match="through the last replayed day"):
        trend.replay(trend.DailyBars(close, volume), first, cut + DAY)
