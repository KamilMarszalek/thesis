"""Tests for causal volatility-scaled no-trade band, turnover cap, and batch book replay."""

import numpy as np
import pandas as pd
import pytest

from quant import execution
from quant.execution import HOURLY_TURNOVER_CAP, ONE_WAY_FEE, replay_book, track_hour
from quant.funding import ObservedFunding
from quant.nat import not_nat
from quant.no_trade_band import (
    NO_TRADE_BAND_K,
    VOL_BAND_LAG_HOURS,
    VOL_BAND_MIN_PERIODS,
    VOL_BAND_WINDOW_HOURS,
    band_gap,
    spot_vol_multipliers,
)

HOUR = not_nat(pd.Timedelta(hours=1))
T0 = not_nat(pd.Timestamp("2026-01-01", tz="UTC"))


def _synthetic_spot_closes(
    start: pd.Timestamp,
    hours: int,
    vols: dict[str, float],
    *,
    seed: int = 11,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    grid = pd.date_range(start, periods=hours, freq="h", tz="UTC").as_unit("ns")
    data = {}
    for sym, sigma in vols.items():
        data[sym] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, sigma, hours)))
    return pd.DataFrame(data, index=grid)


def test_production_execution_constants():
    assert HOURLY_TURNOVER_CAP == pytest.approx(12.0 / 8760.0, rel=0.0, abs=0.0)
    assert HOURLY_TURNOVER_CAP == (24.0 / 8760.0) * 0.5
    assert NO_TRADE_BAND_K == 0.5
    assert VOL_BAND_WINDOW_HOURS == 168
    assert VOL_BAND_MIN_PERIODS == 120
    assert VOL_BAND_LAG_HOURS == 2
    assert ONE_WAY_FEE == 0.0015
    assert execution.band_gap is band_gap
    assert execution.spot_vol_multipliers is spot_vol_multipliers


def test_no_trade_band_holds_inside_band_and_trades_to_edge():
    # target = [0.10, -0.10] -> m_abs = 0.10, band_k = 0.5 -> base half-band = 0.05.
    # vol_multiplier = [1.0, 2.0] -> band = [0.05, 0.10].
    # pre = [0.07, 0.05]:
    #   sym 0: |0.07 - 0.10| = 0.03 <= 0.05 -> inside band -> gap = 0.0
    #   sym 1: pre - target = +0.15 > +0.10 -> clips to +0.10 -> edge = 0.00 -> gap = -0.05
    band, gap = band_gap(
        pre=np.array([0.07, 0.05]),
        target=np.array([0.10, -0.10]),
        tradable=np.array([True, True]),
        vol_multiplier=np.array([1.0, 2.0]),
    )
    np.testing.assert_allclose(band, [0.05, 0.10], rtol=0, atol=1e-15)
    np.testing.assert_allclose(gap, [0.0, -0.05], rtol=0, atol=1e-15)


def test_no_trade_band_never_blocks_full_exits():
    # Symbol 1 has desired == 0.0 and huge vol_multiplier == 10.0 -> band MUST be 0.0!
    band, gap = band_gap(
        pre=np.array([0.08, 0.004]),
        target=np.array([0.10, 0.0]),
        tradable=np.array([True, True]),
        vol_multiplier=np.array([1.0, 10.0]),
    )
    assert band[0] == pytest.approx(0.05)
    assert band[1] == 0.0
    assert gap[0] == 0.0  # inside band
    assert gap[1] == pytest.approx(-0.004)  # full exit never blocked


def test_track_hour_forces_exit_at_last_mark_outside_turnover_cap():
    # Step 1: initial build from flat to [0.001, -0.001] with uniform rel_vol=1.0:
    # m_abs=0.001, band=0.0005 -> edge=[0.0005, -0.0005] -> total gap=0.001 <= HOURLY_TURNOVER_CAP.
    first = track_hour(
        np.zeros(2), np.full(2, np.nan), np.array([0.001, -0.001]), np.array([10.0, 20.0])
    )
    assert first.alpha == 1.0
    np.testing.assert_allclose(first.trade, [0.0005, -0.0005], rtol=0, atol=1e-15)
    np.testing.assert_allclose(first.quantity, [0.00005, -0.000025], rtol=0, atol=1e-15)

    # Step 2: symbol 1 loses price -> forced exit at last mark (20), outside turnover cap.
    second = track_hour(first.quantity, first.last, np.array([0.5, -0.5]), np.array([11.0, np.nan]))
    assert second.stranded.tolist() == [False, True]
    assert second.forced.tolist() == pytest.approx([0.0, 0.0005])
    assert second.forced_turnover == pytest.approx(0.0005)
    assert second.quantity[1] == 0.0
    assert second.alpha < 1.0
    assert second.discretionary_turnover == pytest.approx(HOURLY_TURNOVER_CAP)
    assert second.price_pnl == pytest.approx(0.00005)
    assert ONE_WAY_FEE * second.turnover == pytest.approx(
        ONE_WAY_FEE * (0.0005 + HOURLY_TURNOVER_CAP)
    )


def test_unbanded_execution_when_band_k_is_zero():
    legacy_cap = 24 / 8760
    first = track_hour(
        np.zeros(2),
        np.full(2, np.nan),
        np.array([0.001, -0.001]),
        np.array([10.0, 20.0]),
        band_k=0.0,
        hourly_turnover_cap=legacy_cap,
    )
    assert first.alpha == 1.0
    assert first.band.tolist() == [0.0, 0.0]
    assert first.quantity.tolist() == [0.0001, -0.00005]
    second = track_hour(
        first.quantity,
        first.last,
        np.array([0.5, -0.5]),
        np.array([11.0, np.nan]),
        band_k=0.0,
        hourly_turnover_cap=legacy_cap,
    )
    assert second.discretionary_turnover == pytest.approx(legacy_cap)


def test_track_hour_accepts_empty_roster():
    empty = np.zeros(0)
    hour = track_hour(empty, empty, empty, empty)
    assert hour.gross == hour.largest == hour.turnover == 0.0
    assert hour.band.size == 0 and hour.gap.size == 0


def test_spot_vol_multipliers_causality_and_bitwise_slice_invariance():
    spot_start = T0 - 250 * HOUR
    spot = _synthetic_spot_closes(
        spot_start, 350, {"A": 0.005, "B": 0.015, "C": 0.030, "EXTRA": 0.010}
    )
    book_grid = pd.date_range(T0, periods=60, freq="h", tz="UTC").as_unit("ns")
    symbols = ["A", "B", "C", "MISSING"]

    full = spot_vol_multipliers(spot, book_grid, symbols)
    assert list(full.columns) == symbols
    assert full.index.equals(book_grid)
    assert (full["MISSING"] == 1.0).all()
    # Volatility ordering preserved: C > B > A on average.
    assert full["C"].mean() > full["B"].mean() > full["A"].mean()

    # 1. Bitwise invariance: single-hour evaluation == multi-hour batch evaluation (0.0 diff).
    for stamp in (book_grid[0], book_grid[17], book_grid[-1]):
        single = spot_vol_multipliers(spot, pd.DatetimeIndex([stamp]), symbols)
        assert np.array_equal(single.iloc[0].to_numpy(), full.loc[stamp].to_numpy())

    # 2. Strict causality: truncate or violently mutate every bar AFTER (cutoff - 2h)
    #    (including cutoff - 1h and cutoff itself!) -> ZERO change on all rows <= cutoff!
    cutoff = book_grid[25]
    lag_cutoff = cutoff - VOL_BAND_LAG_HOURS * HOUR

    truncated = spot.loc[spot.index <= lag_cutoff]
    mutated = spot.copy()
    mutated.loc[mutated.index > lag_cutoff] *= 100.0

    prefix_grid = book_grid[book_grid <= cutoff]
    from_trunc = spot_vol_multipliers(truncated, prefix_grid, symbols)
    from_mut = spot_vol_multipliers(mutated, prefix_grid, symbols)
    assert np.array_equal(from_trunc.to_numpy(), full.loc[prefix_grid].to_numpy())
    assert np.array_equal(from_mut.to_numpy(), full.loc[prefix_grid].to_numpy())


def test_spot_vol_multipliers_excludes_halted_symbols_from_active_median():
    spot_start = T0 - 200 * HOUR
    spot = _synthetic_spot_closes(
        spot_start, 220, {"LOW": 0.005, "MID": 0.010, "HIGH": 0.020, "HALTED": 0.250}
    )
    stamp = T0 + 5 * HOUR
    lag_stamp = stamp - VOL_BAND_LAG_HOURS * HOUR

    # Halt HALTED at lag_stamp (close = NaN); keep all earlier bars finite.
    spot_halted = spot.copy()
    spot_halted.loc[lag_stamp, "HALTED"] = np.nan

    # Comparing with a universe where HALTED never existed must yield identical multipliers for
    # active symbols (proving HALTED did not pollute the active-market median) and 1.0 for HALTED.
    with_halted = spot_vol_multipliers(
        spot_halted, pd.DatetimeIndex([stamp]), ["LOW", "MID", "HIGH", "HALTED"]
    )
    without_halted = spot_vol_multipliers(
        spot.drop(columns=["HALTED"]), pd.DatetimeIndex([stamp]), ["LOW", "MID", "HIGH"]
    )
    assert with_halted.loc[stamp, "HALTED"] == 1.0
    assert np.array_equal(
        with_halted.loc[stamp, ["LOW", "MID", "HIGH"]].to_numpy(),
        without_halted.loc[stamp, ["LOW", "MID", "HIGH"]].to_numpy(),
    )


def test_spot_vol_multipliers_handles_short_warmup_and_empty_inputs():
    book_grid = pd.date_range(T0, periods=5, freq="h", tz="UTC")
    empty = spot_vol_multipliers(None, book_grid, ["A", "B"])
    assert (empty.to_numpy() == 1.0).all()

    # Fewer than min_periods returns -> clean fallback to 1.0.
    short = _synthetic_spot_closes(T0 - 50 * HOUR, 60, {"A": 0.01, "B": 0.03})
    short_mult = spot_vol_multipliers(short, book_grid, ["A", "B"])
    assert (short_mult.to_numpy() == 1.0).all()

    # Exactly min_periods + 1 closes (= min_periods returns) before lag_stamp -> valid multipliers!
    just_enough = _synthetic_spot_closes(
        T0 - (VOL_BAND_LAG_HOURS + VOL_BAND_MIN_PERIODS) * HOUR,
        VOL_BAND_MIN_PERIODS + 10,
        {"A": 0.005, "B": 0.030},
    )
    enough_mult = spot_vol_multipliers(just_enough, pd.DatetimeIndex([T0]), ["A", "B"])
    assert enough_mult.loc[T0, "B"] > enough_mult.loc[T0, "A"]


def test_replay_book_matches_step_by_step_track_hour_funding_and_is_causal():
    rng = np.random.default_rng(7)
    grid = pd.date_range(T0, periods=40, freq="h", tz="UTC").as_unit("ns")
    symbols = ["A", "B", "C"]
    prices = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (40, 3))), index=grid, columns=symbols)
    prices.iloc[17:19, 1] = np.nan  # trigger forced exit on B
    desired = pd.DataFrame(rng.normal(0, 0.2, (40, 3)), index=grid, columns=symbols)
    desired.iloc[25:30, 0] = 0.0  # exercise unbanded exits
    spot = _synthetic_spot_closes(
        T0 - 200 * HOUR, 260, {"A": 0.004, "B": 0.012, "C": 0.025, "D": 0.010}
    )

    funding_df = pd.DataFrame(
        {"last_funding_rate": [0.0001, 0.0002], "funding_interval_hours": [8.0, 8.0]},
        index=pd.DatetimeIndex(["2026-01-01 08:00", "2026-01-01 16:00"], tz="UTC"),
    )
    funding = ObservedFunding({"A": funding_df})
    ledger = replay_book(desired, prices, funding, spot_closes=spot)

    quantity, last = np.zeros(3), np.full(3, np.nan)
    for k, stamp in enumerate(grid):
        vol_row = spot_vol_multipliers(spot, pd.DatetimeIndex([stamp]), symbols).iloc[0].to_numpy()
        hour = track_hour(
            quantity, last, desired.iloc[k].to_numpy(), prices.iloc[k].to_numpy(), vol_row
        )
        quantity, last = hour.quantity, hour.last
        row = ledger.loc[stamp]
        assert row.price == hour.price_pnl
        assert row.traded == hour.turnover
        assert row.forced_exits == int(hour.stranded.sum())
        assert row.desired_turnover == hour.desired_turnover
        assert row.alpha == hour.alpha
        assert row.net_return == pytest.approx(row.price + row.funding + row.cost)
        assert hour.discretionary_turnover <= HOURLY_TURNOVER_CAP + 1e-15
    assert ledger.forced_exits.sum() > 0

    # Strict end-to-end causality: mutate future spot (> cutoff - 2h) and future perp (> cutoff).
    cutoff = grid[20]
    spot_mut = spot.copy()
    spot_mut.loc[spot_mut.index > cutoff - VOL_BAND_LAG_HOURS * HOUR] *= 50.0
    prices_mut = prices.copy()
    prices_mut.loc[prices_mut.index > cutoff] *= 50.0
    desired_mut = desired.copy()
    desired_mut.loc[desired_mut.index > cutoff] = -desired_mut.loc[desired_mut.index > cutoff]

    ledger_mut = replay_book(desired_mut, prices_mut, funding, spot_closes=spot_mut)
    pd.testing.assert_frame_equal(ledger.loc[:cutoff], ledger_mut.loc[:cutoff], check_exact=True)
