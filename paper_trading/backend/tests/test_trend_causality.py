"""Causal TREND replays through real Parquet loading and isolated session storage."""

import numpy as np
import pandas as pd
import pytest
from paper_trading.clock import ReplayClock
from paper_trading.strategy.trend import TrendEngine

from quant.nat import not_nat
from quant.signals import trend
from tests.conftest import make_orchestrator, run_hours

DAY = not_nat(pd.Timedelta(days=1))
HISTORY = not_nat(pd.Timestamp("2025-01-01", tz="UTC"))
FIRST = not_nat(pd.Timestamp("2025-07-01", tz="UTC"))


def _archive(root, first=FIRST, listing=None, received_at=None):
    dates = pd.date_range(HISTORY, first + 3 * DAY, name="open_time")
    n = np.arange(len(dates))
    close = np.exp(0.002 * n + 0.001 * (n % 2))
    for symbol, values, volume in [("XUPUSDT", close, 2e6), ("NUSDT", 10.0, 1e6)]:
        pd.DataFrame({"close": values, "quote_volume": volume}, index=dates).to_parquet(
            root / f"{symbol}.parquet"
        )
    listing = first + 2 * DAY if listing is None else listing
    other = pd.DataFrame(
        {"close": 2.0, "quote_volume": 1e6}, index=pd.DatetimeIndex([listing], name="open_time")
    )
    if received_at is not None:
        other["received_at"] = received_at
    other.to_parquet(root / "XDOWNUSDT.parquet")


def test_later_symbol_does_not_change_adapter_prefix_or_batch(tmp_path):
    _archive(tmp_path)
    engine = TrendEngine(HISTORY)
    short, end = FIRST + 2 * DAY, FIRST + 4 * DAY
    before = engine.run(engine.load([tmp_path], short), FIRST, short)
    daily = engine.load([tmp_path], end)
    after = engine.run(daily, FIRST, end)
    assert before.weights["XUPUSDT"] > 0
    pd.testing.assert_frame_equal(before.daily, after.daily.iloc[:2], check_exact=True)
    by_key = daily.set_index(["date", "symbol"])
    batch = trend.replay(
        trend.DailyBars(by_key.close.unstack(), by_key.quote_volume.unstack()), FIRST, end
    )
    pd.testing.assert_frame_equal(after.daily, batch.daily, check_exact=True)
    assert batch.signal is not None
    assert tuple(after.members) == batch.signal.members == ("XUPUSDT", "NUSDT")
    assert after.weights == {"XUPUSDT": batch.weights["XUPUSDT"]}


@pytest.mark.parametrize("listing", [HISTORY - DAY, FIRST - DAY])
@pytest.mark.parametrize("delay", [0, 1])
def test_pre_window_observation_and_actual_receipt_bound_pair_clock(tmp_path, listing, delay):
    _archive(tmp_path, listing=listing, received_at=FIRST + pd.Timedelta(seconds=delay))
    engine = TrendEngine(HISTORY)
    end = FIRST + 2 * DAY
    daily = engine.load([tmp_path], end)
    result = engine.run(daily, FIRST, end)
    assert ("XUPUSDT" in result.members) == bool(delay)
    assert "XUPUSDT" not in engine.run(daily, FIRST + DAY, end).members


def test_restarted_session_replays_from_first_day_with_new_pair(world, tmp_path):
    _archive(world.root / "spot_1d", first=world.start)
    # Force XUP into the top ten in a larger synthetic market.
    path = world.root / "spot_1d" / "XUPUSDT.parquet"
    pd.read_parquet(path).assign(quote_volume=1e9).to_parquet(path)
    db = tmp_path / "restart.sqlite3"
    initial, clock = make_orchestrator(world, db_path=db)
    initial.initialise()
    initial.warm_up()
    run_hours(initial, clock, 48)
    first_two = initial.db.frame("SELECT * FROM trend_days ORDER BY day")
    assert len(first_two) == 2
    resumed, clock = make_orchestrator(world, db_path=db, clock=ReplayClock(clock.now()))
    resumed.initialise()
    resumed.warm_up()
    run_hours(resumed, clock, 24)
    rows = resumed.db.frame("SELECT * FROM trend_days ORDER BY day")
    assert len(rows) == 3
    pd.testing.assert_frame_equal(first_two, rows.iloc[:2], check_exact=True)
    positions = resumed.db.frame(
        "SELECT * FROM trend_positions WHERE symbol = 'XUPUSDT' ORDER BY day"
    )
    assert len(positions) == 3 and (positions.weight > 0).all()


def test_legacy_session_cannot_resume_with_new_trend_rules(world, tmp_path):
    db = tmp_path / "legacy.sqlite3"
    previous, _ = make_orchestrator(world, db_path=db)
    previous.initialise()
    with previous.db.transaction() as conn:
        conn.execute(
            "UPDATE sessions SET config_json = json_remove(config_json, '$.trend_version')"
        )
    resumed, _ = make_orchestrator(world, db_path=db)
    with pytest.raises(RuntimeError, match="TREND"):
        resumed.initialise()
