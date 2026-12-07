"""Live paper-trading entry points: universe, observed funding, C13 hour, TREND, TCN frames."""

import numpy as np
import pandas as pd
import pytest

from crypto_quant.accounting.funding.observed import (
    COMPLETE,
    OVERDUE,
    UNKNOWN_RATE,
    UNKNOWN_START,
    ObservedFunding,
)
from crypto_quant.execution.book_tracking import (
    HOURLY_TURNOVER_CAP,
    ONE_WAY_FEE,
    _TrackedBook,
    track_hour,
)
from crypto_quant.portfolio.sleeves import trend
from crypto_quant.universe.membership import membership

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
T0 = pd.Timestamp("2026-01-01", tz="UTC")


# ---------------------------------------------------------------- C13 hour
def test_track_hour_is_the_tracked_book_step():
    rng = np.random.default_rng(7)
    symbols = ("A", "B", "C")
    book = _TrackedBook(tuple((s, f"synthetic:{s}") for s in symbols))
    quantity, last = np.zeros(3), np.full(3, np.nan)
    for k in range(40):
        stamp = T0 + k * HOUR
        prices = 100 * np.exp(rng.normal(0, 0.01, 3))
        if k in (17, 18):
            prices[1] = np.nan  # held name without a price: forced exit
        desired = rng.normal(0, 0.2, 3)
        step = book.step(
            stamp, stamp, stamp + HOUR, tuple(desired), tuple((p, stamp + HOUR) for p in prices)
        )
        hour = track_hour(quantity, last, desired, prices)
        quantity, last = hour.quantity, hour.last
        assert step.price_pnl == hour.price_pnl and step.gross == hour.gross
        assert step.turnover == hour.turnover and step.forced_exits == int(hour.stranded.sum())
        assert [p.post_quantity for p in step.positions] == quantity.tolist()


def test_track_hour_forces_exit_at_last_mark_outside_the_cap():
    first = track_hour(
        np.zeros(2), np.full(2, np.nan), np.array([0.001, -0.001]), np.array([10.0, 20.0])
    )
    assert first.alpha == 1.0 and first.quantity.tolist() == [0.0001, -0.00005]
    second = track_hour(first.quantity, first.last, np.array([0.5, -0.5]), np.array([11.0, np.nan]))
    assert second.stranded.tolist() == [False, True]
    assert second.forced.tolist() == [0.0, 0.001]  # buy back the short at its last mark (20)
    assert second.forced_turnover == 0.001 and second.quantity[1] == 0.0
    assert second.alpha < 1.0 and np.isclose(second.discretionary_turnover, HOURLY_TURNOVER_CAP)
    assert second.price_pnl == pytest.approx(0.0001)
    assert ONE_WAY_FEE * second.turnover == pytest.approx(
        ONE_WAY_FEE * (0.001 + HOURLY_TURNOVER_CAP)
    )


def test_track_hour_accepts_an_empty_roster():
    empty = np.zeros(0)
    hour = track_hour(empty, empty, empty, empty)
    assert hour.gross == hour.largest == hour.turnover == 0.0


# ---------------------------------------------------------------- observed funding
def _settlements(times, rates, hours=8.0):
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
    # stale once the interval opening at u starts 12 h (1.5 cadences) after the settlement
    assert late[12] == COMPLETE and late[13] == OVERDUE


# ---------------------------------------------------------------- universe
def _daily(symbol, first_day, days, volume):
    dates = pd.date_range(first_day, periods=days, freq="D", tz="UTC")
    return pd.DataFrame({"date": dates, "symbol": symbol, "close": 1.0, "quote_volume": volume})


def test_membership_applies_liquidity_age_static_and_causal_leveraged_rules():
    start = pd.Timestamp("2025-01-01", tz="UTC")
    daily = pd.concat(
        [
            _daily("AAAUSDT", start, 200, 6e6),
            _daily("BBBUSDT", start, 200, 4e6),  # below the 5 M USDT floor
            _daily("USDCUSDT", start, 200, 9e9),  # stablecoin
            _daily("XUPUSDT", start, 200, 7e6),
            _daily("XDOWNUSDT", start + 150 * DAY, 50, 7e6),  # pair becomes identifiable later
            _daily("NEWUSDT", start + 150 * DAY, 50, 7e6),  # too young
        ],
        ignore_index=True,
    )
    members = membership(daily, start + 200 * DAY)
    grouped = {d: set(g.symbol) for d, g in members.groupby("date")}

    def on(day):
        return grouped.get(start + day * DAY, set())

    assert on(90) == set()  # row D uses bars through D-1: 89 days of age
    assert on(91) == {"AAAUSDT", "XUPUSDT"}
    assert on(150) == {"AAAUSDT", "XUPUSDT"}
    assert on(151) == {"AAAUSDT"}  # both leveraged names have closed a bar by now
    assert members.date.max() == start + 200 * DAY
    assert (members.date <= start + 200 * DAY).all()
    with_future = pd.concat(
        [daily, _daily("AAAUSDT", start + 200 * DAY, 5, 1.0)], ignore_index=True
    )
    assert membership(with_future, start + 200 * DAY).equals(members)


# ---------------------------------------------------------------- TREND
def _trend_panel(days):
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
    result = trend.replay(trend.Daily(close, volume), first, end)
    assert len(result.daily) == 100 and result.signal.day == close.index[-1]
    assert "USDCUSDT" not in result.weights.index
    assert (result.daily.gross <= 1.0 + 1e-12).all() and (result.weights >= 0).all()
    held = close[result.weights.index].ffill()
    returns = (held / held.shift(1) - 1).fillna(0.0)
    weights, signal = pd.Series(0.0, index=result.weights.index), None
    for day, row in result.daily.iterrows():
        earned = float((weights * returns.loc[day]).sum())
        weights = weights * (1 + returns.loc[day]) / (1 + earned)
        signal = trend.signal_for_day(trend.Daily(close, volume), day, first, previous=signal)
        target = trend.apply_band(signal, weights, day + DAY).weights.reindex(weights.index)
        turnover = float((target - weights).abs().sum())
        assert row.net == earned - trend.TREND_ONE_WAY_FEE * turnover
        assert row.turnover == turnover
        weights = target
    assert weights.equals(result.weights)


def test_trend_replay_is_prefix_invariant():
    close, volume = _trend_panel(300)
    first = close.index[200]
    full = trend.replay(trend.Daily(close, volume), first, close.index[-1] + DAY).daily
    cut = close.index[260]
    head = trend.replay(trend.Daily(close.loc[:cut], volume.loc[:cut]), first, cut + DAY).daily
    pd.testing.assert_frame_equal(head, full.loc[:cut], check_exact=True)
    with pytest.raises(ValueError, match="through the last replayed day"):
        trend.replay(trend.Daily(close, volume), first, cut + DAY)


# ---------------------------------------------------------------- TCN frames
def test_tcn_frames_give_the_ledger_windows_from_sparse_bars(tmp_path, monkeypatch):
    from research.scripts import w9_6b_tcn_demo as demo
    from research.scripts.w9_5b_capital_demo import at, hours
    from research.serving import tcn_features as tf

    captured = {}
    original = tf.compute_tcn_features

    def spy(frames, origins):
        captured["frames"] = frames
        return original(frames, origins)

    monkeypatch.setattr(tf, "compute_tcn_features", spy)
    fixture = demo.Fixture(tmp_path)
    grid = demo.FOLD.grid
    origins = tuple(grid[(grid + 2 * HOUR <= at(hours(demo.LAST_DECISION))) & (grid < grid[-2])])
    roster = fixture.scenario.instruments
    inputs = tf.prepare_tcn_inputs(
        fixture.scenario.ledger.open_snapshot(fixture.checkpoint),
        demo.SOURCES,
        origins,
        {symbol: account.route.signal.instrument_id for symbol, account in roster.items()},
    )
    frames = captured["frames"]
    sparse = tf.TCNFrames(
        rosters=frames.rosters,
        spot={name: bars.dropna(how="all") for name, bars in frames.spot.items()},
        daily_volume={name: volume.dropna() for name, volume in frames.daily_volume.items()},
        btc=frames.btc.dropna(how="all"),
        eth=frames.eth.dropna(how="all"),
    )
    features = original(sparse, origins)
    assert len(features.windows) == len(inputs)
    for windows, expected in zip(features.windows, inputs, strict=True):
        assert (windows.origin, windows.members, windows.symbols) == (
            expected.origin,
            expected.members,
            expected.symbols,
        )
        assert np.array_equal(windows.values.view(np.uint32), expected.values.view(np.uint32))
    assert list(features.ranks.columns) == ["timestamp", "symbol", *tf.CHANNELS]
