"""Future observations and ticker names must not change earlier trend trades."""

import numpy as np
import pandas as pd
import pytest

from quant.nat import not_nat
from quant.signals import trend

FIRST = not_nat(pd.Timestamp("2025-07-01", tz="UTC"))
DAY = not_nat(pd.Timedelta(days=1))


def _bars(symbol="XUPUSDT", partner="XDOWNUSDT", listing="2025-07-03", end="2025-07-04"):
    grid = pd.date_range("2025-01-01", end, tz="UTC")
    n = np.arange(len(grid))
    close = pd.DataFrame({symbol: np.exp(0.002 * n + 0.001 * (n % 2)), "NUSDT": 10.0}, index=grid)
    volume = pd.DataFrame({symbol: 2e6, "NUSDT": 1e6}, index=grid)
    if partner:
        listed = grid >= pd.Timestamp(listing, tz="UTC")
        close[partner] = np.where(listed, 2.0, np.nan)
        volume[partner] = np.where(listed, 1e6, np.nan)
    return trend.DailyBars(close, volume)


@pytest.mark.parametrize("end", ["2025-07-02", "2025-07-04"])
def test_empty_or_future_counterpart_preserves_july_trades(end):
    short = _bars(partner=None, end="2025-07-02")
    full = _bars(end=end)
    full.close.loc[FIRST + 2 * DAY :, "XUPUSDT"] *= 7
    full.quote_volume.loc[FIRST + 2 * DAY :, "NUSDT"] *= 10
    cut = FIRST + 2 * DAY
    before = trend.replay(short, FIRST, cut)
    after = trend.replay(full, FIRST, full.close.index[-1] + DAY)
    assert before.daily.net.iloc[0] == -0.0015 * 0.1
    assert before.daily.net.iloc[1] > 0
    pd.testing.assert_frame_equal(before.daily, after.daily.iloc[:2], check_exact=True)
    for day in (FIRST, FIRST + DAY):
        a = trend.replay(_prefix(short, day), FIRST, day + DAY)
        b = trend.replay(_prefix(full, day), FIRST, day + DAY)
        assert a.signal is not None and b.signal is not None
        assert a.signal.members == b.signal.members == ("XUPUSDT", "NUSDT")
        for left, right in (
            (a.signal.indicator_targets, b.signal.indicator_targets),
            (a.weights, b.weights),
        ):
            assert left["XUPUSDT"] > 0
            pd.testing.assert_series_equal(
                left.reindex(right.index, fill_value=0.0), right, check_exact=True
            )
        assert 0.0015 * a.daily.turnover.iloc[-1] == 0.0015 * b.daily.turnover.iloc[-1]


def _prefix(bars, day):
    return trend.DailyBars(bars.close.loc[:day], bars.quote_volume.loc[:day])


@pytest.mark.parametrize(
    ("symbol", "partner"),
    [
        ("XUPUSDT", "XDOWNUSDT"),
        ("XDOWNUSDT", "XUPUSDT"),
        ("BULLUSDT", "BEARUSDT"),
        ("BEARUSDT", "BULLUSDT"),
    ],
)
def test_pair_recognition_waits_for_close_and_reconstitution(symbol, partner):
    bars = _bars(symbol, partner, "2025-07-01", end="2025-08-01")
    start = trend.signal_for_day(bars, FIRST, FIRST)
    assert start.members == (symbol, "NUSDT")
    assert start.indicator_targets[symbol] == 0.1
    # The same July 2 clock retains July 1 members, but a new session excludes the pair.
    assert trend.signal_for_day(bars, FIRST + DAY, FIRST, previous=start).members == start.members
    assert trend.signal_for_day(bars, FIRST + DAY, FIRST + DAY).members == ("NUSDT",)

    august = not_nat(pd.Timestamp("2025-08-01", tz="UTC"))
    before = trend.replay(_prefix(bars, august - DAY), FIRST, august)
    assert before.signal is not None
    assert before.signal.members == start.members
    assert before.weights[symbol] > 0
    after = trend.replay(bars, FIRST, august + DAY)
    assert after.signal is not None
    assert after.signal.members == ("NUSDT",)
    assert after.signal.indicator_targets[symbol] == after.weights[symbol] == 0.0
    mark = trend.mark_for_day(bars, august, august + DAY)
    assert mark[symbol] == bars.close.at[august, symbol]
    change = mark[symbol] / bars.close.at[august - DAY, symbol] - 1
    earned = before.weights[symbol] * change
    exit_weight = before.weights[symbol] * (1 + change) / (1 + earned)
    assert after.daily.loc[august, "turnover"] == exit_weight
    assert after.daily.loc[august, "net"] == earned - 0.0015 * exit_weight


def test_last_june_bar_known_at_july_open():
    bars = _bars(listing="2025-06-30")
    assert trend.signal_for_day(bars, FIRST, FIRST).members == ("NUSDT",)
