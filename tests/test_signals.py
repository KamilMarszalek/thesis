"""Tests for persistence, quintile sizing, cross-sectional blending, and 12-tranche desired book."""

import numpy as np
import pandas as pd
import pytest

from quant.nat import not_nat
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
