"""Tests for hourly turnover-capped execution and batch book replay."""

import numpy as np
import pandas as pd
import pytest

from quant.execution import HOURLY_TURNOVER_CAP, ONE_WAY_FEE, replay_book, track_hour
from quant.funding import ObservedFunding

HOUR = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2026-01-01", tz="UTC")


def test_track_hour_forces_exit_at_last_mark_outside_turnover_cap():
    first = track_hour(
        np.zeros(2), np.full(2, np.nan), np.array([0.001, -0.001]), np.array([10.0, 20.0])
    )
    assert first.alpha == 1.0 and first.quantity.tolist() == [0.0001, -0.00005]
    second = track_hour(first.quantity, first.last, np.array([0.5, -0.5]), np.array([11.0, np.nan]))
    assert second.stranded.tolist() == [False, True]
    assert second.forced.tolist() == [0.0, 0.001]  # buy back short at last mark (20)
    assert second.forced_turnover == 0.001 and second.quantity[1] == 0.0
    assert second.alpha < 1.0 and np.isclose(second.discretionary_turnover, HOURLY_TURNOVER_CAP)
    assert second.price_pnl == pytest.approx(0.0001)
    assert ONE_WAY_FEE * second.turnover == pytest.approx(
        ONE_WAY_FEE * (0.001 + HOURLY_TURNOVER_CAP)
    )


def test_track_hour_accepts_empty_roster():
    empty = np.zeros(0)
    hour = track_hour(empty, empty, empty, empty)
    assert hour.gross == hour.largest == hour.turnover == 0.0


def test_replay_book_matches_step_by_step_track_hour_and_funding():
    rng = np.random.default_rng(7)
    grid = pd.date_range(T0, periods=40, freq="h", tz="UTC")
    symbols = ["A", "B", "C"]
    prices = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (40, 3))), index=grid, columns=symbols)
    prices.iloc[17:19, 1] = np.nan  # trigger forced exit on B
    desired = pd.DataFrame(rng.normal(0, 0.2, (40, 3)), index=grid, columns=symbols)

    funding_df = pd.DataFrame(
        {"last_funding_rate": [0.0001, 0.0002], "funding_interval_hours": [8.0, 8.0]},
        index=pd.DatetimeIndex(["2026-01-01 08:00", "2026-01-01 16:00"], tz="UTC"),
    )
    funding = ObservedFunding({"A": funding_df})
    ledger = replay_book(desired, prices, funding)

    quantity, last = np.zeros(3), np.full(3, np.nan)
    for k, stamp in enumerate(grid):
        hour = track_hour(quantity, last, desired.iloc[k].to_numpy(), prices.iloc[k].to_numpy())
        quantity, last = hour.quantity, hour.last
        row = ledger.loc[stamp]
        assert row.price == hour.price_pnl
        assert row.traded == hour.turnover
        assert row.forced_exits == int(hour.stranded.sum())
        assert row.net_return == pytest.approx(row.price + row.funding + row.cost)
    assert ledger.forced_exits.sum() > 0
