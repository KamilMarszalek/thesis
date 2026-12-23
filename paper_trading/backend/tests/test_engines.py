"""The application's hour-by-hour engines == quant's batch run of the same session (synthetic)."""

import numpy as np
import pandas as pd
import pytest
from paper_trading.parity import run_engines
from paper_trading.strategy.book import PaperBook

from quant.execution import replay_book
from quant.funding import ObservedFunding
from quant.nat import not_nat
from quant.no_trade_band import spot_vol_multipliers
from tests import batch_reference
from tests.synthetic import make_world

HOUR = not_nat(pd.Timedelta(hours=1))


def _observations(world):
    frames = {}
    for s in world.symbols:
        frames[s] = pd.read_parquet(f"{world.settings.archives.funding[0]}/{s}.parquet")
        frames[s].index = pd.DatetimeIndex(frames[s].index).as_unit("ns")
    return frames


def _prices(world, grid, kind="perp_1h"):
    directory = getattr(world.settings.archives, kind)[0]
    out = {}
    for s in world.symbols:
        bars = pd.read_parquet(f"{directory}/{s}.parquet")
        bars.index = pd.DatetimeIndex(bars.index).as_unit("ns")
        out[s] = bars.close.reindex(grid)
    return pd.DataFrame(out, index=grid)


@pytest.fixture
def synthetic(tmp_path):
    world = make_world(tmp_path, hours=120, missing_prices=["2026-03-02 05:00", "2026-03-03 10:00"])
    grid = pd.date_range(
        world.start - 73 * HOUR, world.end, freq="h", inclusive="left", name="timestamp"
    ).as_unit("ns")
    spot_grid = pd.date_range(
        world.start - 180 * HOUR, world.end, freq="h", inclusive="left", name="timestamp"
    ).as_unit("ns")
    return (
        world,
        _prices(world, grid, "perp_1h"),
        _prices(world, spot_grid, "spot_1h"),
        _observations(world),
    )


def _replay(desired, prices, observations, spot_closes):
    return replay_book(
        desired,
        prices.reindex(index=desired.index, columns=desired.columns),
        ObservedFunding(observations),
        spot_closes=spot_closes,
    )


def test_engines_equal_the_quant_batch(synthetic):
    world, prices, spot_closes, observations = synthetic
    batch = batch_reference.run(
        world.scores, prices, observations, world.start, world.end, spot_closes=spot_closes
    )
    engines = run_engines(
        world.scores, prices, observations, world.start, world.end, spot_closes=spot_closes
    )
    last = batch.blended.timestamp.max()
    mine = engines.blended[engines.blended.timestamp <= last].reset_index(drop=True)
    assert len(mine) == len(batch.blended) > 0
    assert (mine.timestamp == batch.blended.timestamp).all() and (
        mine.symbol == batch.blended.symbol.astype(object)
    ).all()
    for column in ("tcn_weight", "momentum_weight", "weight"):
        assert np.array_equal(mine[column].to_numpy(), batch.blended[column].to_numpy()), column
    for stamp, desired in engines.desired.items():
        expected = batch.desired.loc[stamp]
        assert np.array_equal(
            desired.reindex(expected.index, fill_value=0.0).to_numpy(), expected.to_numpy()
        )
    assert engines.ledger.index.equals(batch.ledger.index)
    for column in batch.ledger.columns:
        np.testing.assert_allclose(
            engines.ledger[column].to_numpy(dtype=float),
            batch.ledger[column].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
            err_msg=column,
        )
    assert batch.ledger.forced_exits.sum() > 0  # missing prices forced exits


def test_book_steps_equal_batch_replay_and_survive_restart(synthetic):
    world, prices, spot_closes, observations = synthetic
    rng = np.random.default_rng(3)
    grid = pd.date_range(world.start, world.end, freq="h", inclusive="left")
    desired = pd.DataFrame(
        rng.normal(0, 0.02, (len(grid), len(world.symbols))), index=grid, columns=world.symbols
    )
    desired.iloc[:3] = 0.0
    ref = _replay(desired, prices, observations, spot_closes)
    events = ObservedFunding(observations)
    book = PaperBook(world.symbols)
    rows = []
    for i, stamp in enumerate(grid):
        if i == 50:  # persist and restore mid-way, as after a process restart
            book = PaperBook.from_state(book.state())
        vol_mult = spot_vol_multipliers(spot_closes, pd.DatetimeIndex([stamp]), world.symbols).iloc[
            0
        ]
        rows.append(
            book.step(
                stamp, desired.loc[stamp], prices.loc[stamp], events, vol_multipliers=vol_mult
            ).row
        )
    mine = pd.DataFrame(rows).set_index("timestamp")
    # The batch sums one row of a 2-D funding matrix; numpy's SIMD row sum can differ in the last bits.
    summed = {"funding", "net_return", "net_return_complete"}
    for column in ref.columns:
        a, b = mine[column].to_numpy(dtype=float), ref[column].to_numpy(dtype=float)
        if column in summed:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-15, equal_nan=True, err_msg=column)
        else:
            assert np.array_equal(a, b, equal_nan=True), column
    assert ref.forced_exits.sum() > 0 and ref.blocked_orders.sum() > 0


def test_book_refuses_incompatible_constants_and_legacy_state():
    with pytest.raises(ValueError, match="quant.execution"):
        PaperBook(budget=24 / 8760)
    with pytest.raises(ValueError, match="quant.execution"):
        PaperBook(band_k=0.0)
    state = PaperBook(["AAAUSDT"]).state()
    state["budget"] = 24 / 8760
    with pytest.raises(ValueError, match="quant.execution"):
        PaperBook.from_state(state)


def test_book_refuses_out_of_order_steps(synthetic):
    world, prices, _, observations = synthetic
    events = ObservedFunding(observations)
    book = PaperBook(world.symbols)
    first = world.start
    book.step(first, pd.Series(dtype=float), prices.loc[first], events)
    with pytest.raises(ValueError):
        book.step(first + 2 * HOUR, pd.Series(dtype=float), prices.loc[first + 2 * HOUR], events)


def test_append_only_registry_matches_within_tolerance(synthetic):
    """Live registers symbols as they appear; only float summation order can differ (<= 1e-12)."""
    world, prices, spot_closes, observations = synthetic
    rng = np.random.default_rng(5)
    grid = pd.date_range(world.start, world.end, freq="h", inclusive="left")
    desired = pd.DataFrame(
        rng.normal(0, 0.02, (len(grid), len(world.symbols))), index=grid, columns=world.symbols
    )
    ref = _replay(desired, prices, observations, spot_closes)
    events = ObservedFunding(observations)
    book = PaperBook()
    rows = []
    for stamp in grid:
        row = desired.loc[stamp][::-1]  # different registration order
        vol_mult = spot_vol_multipliers(spot_closes, pd.DatetimeIndex([stamp]), row.index).iloc[0]
        rows.append(
            book.step(
                stamp,
                row,
                prices.reindex(columns=row.index).loc[stamp],
                events,
                vol_multipliers=vol_mult,
            ).row
        )
    mine = pd.DataFrame(rows).set_index("timestamp")
    np.testing.assert_allclose(mine.net_return, ref.net_return, rtol=0, atol=1e-12)
    assert (mine.filled_orders.to_numpy() == ref.filled_orders.to_numpy()).all()


def test_catch_up_rows_mark_but_do_not_trade(synthetic):
    world, prices, spot_closes, observations = synthetic
    events = ObservedFunding(observations)
    book = PaperBook(world.symbols)
    target = pd.Series(0.01, index=world.symbols)
    vol0 = spot_vol_multipliers(spot_closes, pd.DatetimeIndex([world.start]), world.symbols).iloc[0]
    book.step(world.start, target, prices.loc[world.start], events, vol_multipliers=vol0)
    held = book.quantity.copy()
    stamp = world.start + HOUR
    vol1 = spot_vol_multipliers(spot_closes, pd.DatetimeIndex([stamp]), world.symbols).iloc[0]
    row = book.step(
        stamp, -target, prices.loc[stamp], events, vol_multipliers=vol1, trade=False
    ).row
    assert row["traded"] == 0.0 and row["filled_orders"] == 0 and row["blocked_orders"] > 0
    assert np.array_equal(book.quantity, held)


def test_trend_run_ending_one_month_after_its_start(tmp_path):
    """Regression: the session's first month end (start + MonthBegin == end) must not crash."""
    from pathlib import Path

    from paper_trading.strategy.trend import TrendEngine

    world = make_world(tmp_path, start="2026-03-01", hours=24 * 31 + 2, n=30)
    daily = TrendEngine.load(
        [Path(world.settings.archives.spot_1d[0])], not_nat(pd.Timestamp("2026-04-01", tz="UTC"))
    )
    engine = TrendEngine("2025-01-01")
    start = not_nat(pd.Timestamp("2026-03-01", tz="UTC"))
    month = engine.run(daily, start, not_nat(pd.Timestamp("2026-04-01", tz="UTC")))
    assert len(month.daily) == 31 and month.daily.index[-1] == pd.Timestamp("2026-03-31", tz="UTC")
    shorter = engine.run(
        daily.loc[daily.date < pd.Timestamp("2026-03-20", tz="UTC")],
        start,
        not_nat(pd.Timestamp("2026-03-20", tz="UTC")),
    )
    np.testing.assert_array_equal(
        shorter.daily.net.to_numpy(), month.daily.net.iloc[:19].to_numpy()
    )
