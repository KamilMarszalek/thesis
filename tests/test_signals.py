"""Tests for persistence, quintile sizing, cross-sectional blending, and 12-tranche desired book."""

import numpy as np
import pandas as pd
import pytest

from quant.nat import not_nat
from quant.no_trade_band import band_gap
from quant.signals.cross_sectional import (
    TargetWeights,
    blend_weights,
    desired_book,
    momentum_weights,
    prepare_futures,
    tcn_weights,
)
from quant.signals.persistence import HOUR, WINDOW_HOURS, HourlySchedule, persistent_signals
from quant.signals.sizing import select_quintiles, size_target

T0 = not_nat(pd.Timestamp("2026-01-01 00:00", tz="UTC"))


def test_select_quintiles_breaks_ties_alphabetically_and_sizes_legs():
    scores = pd.Series([1.0] * 25, index=[f"S{i:02d}" for i in range(25)])
    long, short = select_quintiles(scores)
    assert list(long) == ["S00", "S01", "S02", "S03", "S04"]
    assert list(short) == ["S00", "S01", "S02", "S03", "S04"]
    # Exact tie across every symbol nets to zero.
    assert size_target(scores).empty

    distinct = pd.Series(np.arange(20.0), index=[f"S{i:02d}" for i in range(20)])
    equal = size_target(distinct)
    assert equal[equal > 0].sum() == pytest.approx(0.5)
    assert equal[equal < 0].sum() == pytest.approx(-0.5)
    assert len(equal[equal > 0]) == 4 and len(equal[equal < 0]) == 4


def test_cross_sectional_pipeline_and_twelve_tranche_book():
    rng = np.random.default_rng(42)
    symbols = [f"S{i:02d}USDT" for i in range(25)]
    n_hours = WINDOW_HOURS + 20
    schedule = HourlySchedule(T0, T0 + n_hours * HOUR)
    scores = pd.DataFrame(rng.normal(size=(n_hours, 25)), index=schedule.grid, columns=symbols)
    weekly = pd.DataFrame(rng.random((n_hours, 25)), index=schedule.grid, columns=symbols)
    closes = pd.DataFrame(100.0, index=schedule.grid, columns=symbols)

    ranks, strength = persistent_signals(scores)
    assert ranks.iloc[: WINDOW_HOURS - 1].isna().all().all()
    assert ranks.iloc[WINDOW_HOURS - 1 :].notna().all().all()
    assert strength.iloc[WINDOW_HOURS - 1 :].notna().all().all()

    support = prepare_futures(scores, schedule, closes, schedule.end_exclusive)
    tcn = tcn_weights(support)
    mom = momentum_weights(support, weekly)
    blended = blend_weights(tcn, mom)

    assert tcn.name == "tcn" and mom.name == "momentum" and blended.name == "tcn+momentum"
    assert len(blended.weights) > 0

    # One unit target at T0 must produce weight 1/12 on rows T0+2h .. T0+13h (12 tranches).
    short_sched = HourlySchedule(T0, T0 + 24 * HOUR)
    idx = pd.MultiIndex.from_tuples([(T0, "BTCUSDT")], names=["timestamp", "symbol"])
    one = TargetWeights(short_sched, "tcn+momentum", pd.Series([1.0], index=idx))
    desired = desired_book(one, short_sched.end_exclusive)
    active = np.flatnonzero(desired["BTCUSDT"].to_numpy() != 0)
    assert active.tolist() == list(range(2, 14))
    assert np.allclose(desired["BTCUSDT"].iloc[active], 1.0 / 12.0)


def _targets(schedule, rows):
    table = pd.DataFrame(rows, index=schedule.grid, dtype=float)
    weights = table.rename_axis(index="timestamp", columns="symbol").stack()
    return TargetWeights(schedule, "tcn+momentum", weights[weights != 0])


def test_cancelled_tranches_leave_no_band_and_do_not_narrow_other_bands():
    # TUTUSDT at 23:00 UTC on 24 August: the active origins are 10:00 through 21:00.
    day = not_nat(pd.Timestamp("2026-08-24", tz="UTC"))
    schedule = HourlySchedule(day, day + 24 * HOUR)
    tut = np.zeros(24)
    tut[:14] = 1 / 24
    tut[[15, 16, 20, 21, 22, 23]] = -1 / 24
    targets = _targets(schedule, {"TUTUSDT": tut, "BTCUSDT": 0.125})
    row = desired_book(targets, schedule.end_exclusive).iloc[-1]
    assert row["TUTUSDT"] == 0.0
    band, gap = band_gap(
        np.array([0.0, 0.01]), row[["BTCUSDT", "TUTUSDT"]].to_numpy(), np.ones(2, dtype=bool)
    )
    np.testing.assert_array_equal(band, [0.0625, 0.0])
    np.testing.assert_array_equal(gap, [0.0625, -0.01])


def test_expired_history_cannot_erase_a_small_active_weight():
    schedule = HourlySchedule(T0, T0 + 15 * HOUR)
    tiny = 2.0**-60
    active = [0.25, tiny, -0.25] + [0.0] * 11
    for expired in (0.0, 0.5, -0.5):
        targets = _targets(schedule, {"BTCUSDT": [expired, *active]})
        book = desired_book(targets, schedule.end_exclusive)
        assert book.iloc[-1]["BTCUSDT"] == tiny / 12


def test_tranche_prefix_ignores_later_weights_and_symbols():
    schedule = HourlySchedule(T0, T0 + 18 * HOUR)
    cut = T0 + 15 * HOUR
    early = [0.5, 0.25, 2.0**-60, -0.25] + [0.0] * 9
    prefix = _targets(HourlySchedule(T0, cut), {"BTCUSDT": early + [0.0] * 2})
    extended = _targets(
        schedule, {"BTCUSDT": early + [-0.5] * 5, "LATEUSDT": [0.0] * 13 + [0.25] * 5}
    )
    expected = desired_book(prefix, cut)
    pd.testing.assert_frame_equal(desired_book(extended, cut), expected, check_exact=True)
    full = desired_book(extended, schedule.end_exclusive).loc[expected.index]
    assert (full["LATEUSDT"] == 0).all()
    pd.testing.assert_frame_equal(full[["BTCUSDT"]], expected, check_exact=True)
