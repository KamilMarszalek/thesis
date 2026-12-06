"""Incremental engines == the research batch functions, on synthetic inputs (bitwise)."""

import numpy as np
import pandas as pd
import pytest

from research.tcn_l24_final_2026 import causal_execution as causal
from research.xsec import tracking

from paper_trading.strategy.book import PaperBook
from paper_trading.strategy.signals import PortfolioEngine, SignalEngine
from tests.synthetic import make_world


def _events(world):
    frames = {}
    for s in world.symbols:
        frames[s] = pd.read_parquet(f"{world.settings.archives.funding[0]}/{s}.parquet")
        frames[s].index = frames[s].index.as_unit("ns")
    return causal.CausalFundingEvents(frames)


def _prices(world, grid):
    out = {}
    for s in world.symbols:
        bars = pd.read_parquet(f"{world.settings.archives.perp_1h[0]}/{s}.parquet")
        bars.index = bars.index.as_unit("ns")
        out[s] = bars.close.reindex(grid)
    return pd.DataFrame(out, index=grid)


@pytest.fixture
def synthetic(tmp_path):
    world = make_world(tmp_path, hours=120, missing_prices=["2026-03-02 05:00", "2026-03-03 10:00"])
    grid = pd.date_range(world.start, world.end, freq="h", inclusive="left", name="timestamp").as_unit("ns")
    return world, grid, _prices(world, grid), _events(world)


def test_signal_and_portfolio_engines_equal_batch(synthetic):
    world, grid, prices, events = synthetic
    scored = world.scores[world.scores.index + pd.Timedelta(hours=1) < world.end]
    batch = causal.simulate(scored, prices, events, world.start, world.end)
    signals, portfolio = SignalEngine(world.start), PortfolioEngine(world.start)
    blended = []
    for stamp, part in scored.groupby(level=0, sort=True):
        signals.add_scores(stamp, part.reset_index(drop=True))
        if stamp >= world.start:
            decision = signals.decide(stamp, prices.loc[[stamp]])
            portfolio.add(stamp, decision.blended)
            blended.append(decision.blended)
    mine = pd.concat(blended, ignore_index=True).sort_values(["timestamp", "symbol"], ignore_index=True)
    ref = batch.decisions.blended.sort_values(["timestamp", "symbol"], ignore_index=True)
    assert len(mine) == len(ref) > 0
    for column in ("w_x7", "w_b3", "weight"):
        assert np.array_equal(mine[column].to_numpy(), ref[column].to_numpy())
    target = batch.book.target
    for stamp in grid:
        row = portfolio.target_row(stamp).reindex(target.columns, fill_value=0.0)
        assert np.array_equal(row.to_numpy(), target.loc[stamp].to_numpy())


def test_book_steps_equal_replay_bitwise_and_survive_restart(synthetic):
    world, grid, prices, events = synthetic
    rng = np.random.default_rng(3)
    symbols = world.symbols
    target = pd.DataFrame(rng.normal(0, 0.02, (len(grid), len(symbols))), index=grid, columns=symbols)
    target.iloc[:3] = 0.0
    ref = causal.replay(target, prices, events)
    book = PaperBook(symbols)
    rows = []
    for i, stamp in enumerate(grid):
        if i == 50:  # persist and restore mid-way, as after a process restart
            book = PaperBook.from_state(book.state())
        rows.append(book.step(stamp, target.loc[stamp], prices.loc[stamp], events).row)
    mine = pd.DataFrame(rows).set_index("timestamp")
    # numpy's SIMD row sum of the batch's 2-D funding matrix depends on the row's memory alignment,
    # so the funding total (and the returns that add it) can differ in the last bits (observed 2e-22).
    summed = {"funding", "net_return", "net_return_complete"}
    for column in ref.ledger.columns:
        a, b = mine[column].to_numpy(dtype=float), ref.ledger[column].to_numpy(dtype=float)
        if column in summed:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-15, equal_nan=True, err_msg=column)
        else:
            assert np.array_equal(a, b, equal_nan=True), column
    assert ref.ledger.blocked_orders.sum() > 0  # missing prices were exercised


def test_book_refuses_out_of_order_steps(synthetic):
    world, grid, prices, events = synthetic
    book = PaperBook(world.symbols)
    book.step(grid[0], pd.Series(dtype=float), prices.loc[grid[0]], events)
    with pytest.raises(ValueError):
        book.step(grid[2], pd.Series(dtype=float), prices.loc[grid[2]], events)


def test_append_only_registry_matches_within_tolerance(synthetic):
    """Live registers symbols as they appear; only float summation order can differ (<= 1e-12)."""
    world, grid, prices, events = synthetic
    rng = np.random.default_rng(5)
    target = pd.DataFrame(rng.normal(0, 0.02, (len(grid), len(world.symbols))), index=grid, columns=world.symbols)
    ref = causal.replay(target, prices, events)
    book = PaperBook()
    rows = []
    for stamp in grid:
        desired = target.loc[stamp]
        desired = desired[::-1]  # different registration order
        rows.append(book.step(stamp, desired, prices.loc[stamp], events).row)
    mine = pd.DataFrame(rows).set_index("timestamp")
    np.testing.assert_allclose(mine.net_return, ref.ledger.net_return, rtol=0, atol=1e-12)
    assert (mine.filled_orders.to_numpy() == ref.ledger.filled_orders.to_numpy()).all()


def test_tracking_constants_used():
    assert tracking.SLEEVES == 12 and tracking.ENTRY_OFFSET_HOURS == 1 and tracking.EXIT_OFFSET_HOURS == 13


def test_trend_run_ending_one_month_after_its_start(tmp_path):
    """Regression: the session's first month end (start + MonthBegin == end) must not crash."""
    from pathlib import Path

    from paper_trading.strategy.trend import TrendEngine

    world = make_world(tmp_path, start="2026-03-01", hours=24 * 31 + 2, n=30)
    daily = TrendEngine.load([Path(world.settings.archives.spot_1d[0])], pd.Timestamp("2026-04-01", tz="UTC"))
    engine = TrendEngine("2025-01-01")
    start = pd.Timestamp("2026-03-01", tz="UTC")
    month = engine.run(daily, start, pd.Timestamp("2026-04-01", tz="UTC"))
    assert len(month.daily) == 31 and month.daily.index[-1] == pd.Timestamp("2026-03-31", tz="UTC")
    shorter = engine.run(daily.loc[daily.date < pd.Timestamp("2026-03-20", tz="UTC")], start,
                         pd.Timestamp("2026-03-20", tz="UTC"))
    np.testing.assert_array_equal(shorter.daily.net.to_numpy(), month.daily.net.iloc[:19].to_numpy())
