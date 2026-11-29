"""Synthetic tests for the authenticated SP550 TCN-to-capital boundary."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from research.serving.tcn_capital import build_xsec_capital_targets
from research.serving.tcn_features import FEATURES
from research.serving.tcn_model import TCNRankNet


def test_h72_persistence_and_twelve_overlapping_sleeves():
    grid = pd.date_range("2033-03-01", periods=91, freq="h", tz="UTC")
    names = [f"S{i:02}" for i in range(20)]
    scores = pd.DataFrame(
        np.broadcast_to(np.arange(20, dtype=float), (91, 20)), index=grid, columns=names
    )
    ids = {
        (stamp, name): f"fixture-{i}-{j}"
        for i, stamp in enumerate(grid)
        for j, name in enumerate(names)
    }
    book = build_xsec_capital_targets(
        scores,
        FoldSchedule(0, grid[0], grid[-1] + pd.Timedelta(hours=1)),
        scores * 0 + 100,
        dict.fromkeys(names, grid[0]),
        prediction_ids=ids,
        strategy_id="fixture",
        clocks=(grid[73], grid[74], grid[85]),
    )
    assert (book.desired.loc[grid[72]] == 0).all()
    assert np.isclose(book.desired.loc[grid[73]].clip(lower=0).sum(), 0.5 / 12)
    assert np.isclose(book.desired.loc[grid[84]].clip(lower=0).sum(), 0.5)
    assert np.isclose(book.desired.loc[grid[84]].clip(upper=0).sum(), -0.5)
    assert len(book.capital_targets) == 60


def test_architecture_matches_archived_documentary_contract():
    net = TCNRankNet(sequence_length=24)
    assert len(FEATURES) == 22
    assert net.receptive_field == 29
    assert len(net.state_dict()) == 18
    assert sum(value.numel() for value in net.state_dict().values()) == 5361


def test_tcn_model_source_is_ast_identical_to_sealed_w8_6b_models():
    import ast
    from hashlib import sha256
    from pathlib import Path

    from research.serving import tcn_model
    from research.serving.tcn_capital import ARCHITECTURE_AST_SHA256

    source = Path(tcn_model.__file__).read_bytes()
    dump = ast.dump(ast.parse(source), include_attributes=False)
    assert sha256(dump.encode()).hexdigest() == ARCHITECTURE_AST_SHA256


def _tracker_case():
    index = pd.date_range("2033-03-01", periods=4, freq="h", tz="UTC")
    desired = pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.5], "B": [0.0, -0.5, -0.5, -0.5]}, index=index)
    prices = pd.DataFrame(
        {"A": [10.0, 10.0, 20.0, 20.0], "B": [5.0, 5.0, np.nan, 5.0]}, index=index
    )
    return desired, prices


def test_sp550_tracker_caps_turnover_and_force_exits_untradable_holdings():
    from research.serving.integrated_verification import _independent_tracker
    from research.serving.tcn_capital import sp550_tracked_weights

    desired, prices = _tracker_case()
    cap = 0.1
    tracked = sp550_tracked_weights(desired, prices, cap)
    # Row 1: wanted 1.0 > cap, alpha = 0.1 splits the cap evenly between the legs.
    assert np.allclose(tracked.iloc[1], [0.05, -0.05])
    # Row 2: A doubles in price; B is untradable and force-exited outside the cap.
    assert tracked.iloc[2]["B"] == 0.0
    assert np.isclose(tracked.iloc[2]["A"], 0.1 + 0.1)
    assert np.allclose(_independent_tracker(desired, prices, cap), tracked, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        sp550_tracked_weights(desired.iloc[[0, 2]], prices, cap)


def test_turnover_policy_is_bound_into_capital_target_identity():
    from research.serving.tcn_capital import SP550_TRACKER, UNCAPPED_DIAGNOSTIC

    grid = pd.date_range("2033-03-01", periods=91, freq="h", tz="UTC")
    names = [f"S{i:02}" for i in range(20)]
    scores = pd.DataFrame(
        np.broadcast_to(np.arange(20, dtype=float), (91, 20)), index=grid, columns=names
    )
    ids = {(stamp, name): f"id-{stamp.value}-{name}" for stamp in grid for name in names}
    common: dict[str, Any] = dict(
        prediction_ids=ids, strategy_id="fixture", clocks=tuple(grid[74:86])
    )
    schedule = FoldSchedule(0, grid[0], grid[-1] + pd.Timedelta(hours=1))
    closes = scores * 0 + 100
    available = dict.fromkeys(names, grid[0])
    plain = build_xsec_capital_targets(
        scores, schedule, closes, available, turnover_policy=UNCAPPED_DIAGNOSTIC, **common
    )
    capped = build_xsec_capital_targets(
        scores, schedule, closes, available, turnover_policy=SP550_TRACKER, **common
    )
    assert capped.tracked is not None and plain.tracked is None
    assert {x.source_target_id for x in plain.capital_targets}.isdisjoint(
        x.source_target_id for x in capped.capital_targets
    )
    for row in capped.capital_targets:
        assert float(row.weight) == float(capped.tracked.loc[row.finalized_at, row.symbol])
    gross = capped.tracked.abs().sum(axis=1)
    assert (gross.diff().dropna() <= 24 / 8760 + 1e-15).all()
    assert gross.max() < plain.desired.abs().sum(axis=1).max()
    with pytest.raises(ValueError):
        build_xsec_capital_targets(
            scores, schedule, closes, available, turnover_policy="INVENTED", **common
        )


def test_loaded_tcn_refuses_module_hooks(tmp_path):
    import torch

    from research.scripts.w9_6b_tcn_demo import write_model
    from research.serving.tcn_capital import load_tcn, require_unhooked
    from research.training.runtime import TrainingRuntime

    path = tmp_path / "model.pt"
    binding = write_model(path, "hook-probe")
    loaded = load_tcn(binding, path, TrainingRuntime(seed=0, device="cpu"))
    require_unhooked(loaded)
    handle = loaded._model.head.register_forward_hook(
        lambda _module, _inputs, output: torch.full_like(output, 9.0)
    )
    with pytest.raises(ValueError, match="hooks"):
        require_unhooked(loaded)
    handle.remove()
    require_unhooked(loaded)


def test_independent_cagr_restatement_matches_engine_domain_and_precision():
    from fractions import Fraction
    from math import isclose

    from crypto_quant.evaluation.account_equity import _cagr
    from research.serving.integrated_verification import independent_cagr

    year_ns = 365 * 86400 * 10**9
    totals = [Fraction(-1), Fraction(-9, 10), Fraction(-2, 5), Fraction(3, 10), Fraction(9, 10)]
    totals += [Fraction(5), Fraction(1000), Fraction(10**300)]
    for exponent in (20, 16, 12, 9, 6, 3):
        totals += [Fraction(1, 10**exponent), -Fraction(1, 10**exponent)]
    # Large exact numerators/denominators, as produced by Fraction equities after many fills.
    totals += [Fraction(10**40 + 7, 10**40) - 1, Fraction(10**40 - 3, 10**40) - 1]
    for total in totals:
        for elapsed_ns in (100 * 10**9, 86400 * 10**9, 16 * 86400 * 10**9, year_ns):
            engine = _cagr(total, elapsed_ns)
            restated = independent_cagr(total, Fraction(elapsed_ns, year_ns))
            assert (engine is None) == (restated is None), (total, elapsed_ns)
            if engine is not None and restated is not None:
                assert isclose(engine, restated, rel_tol=1e-12, abs_tol=0), (total, elapsed_ns)


def test_route_a_features_follow_w92c_for_missing_macro_hour_and_stopped_daily_bars(
    tmp_path, monkeypatch
):
    from research.scripts import w9_6b_tcn_demo as demo
    from research.scripts.w9_5b_capital_demo import at, hours
    from research.serving.tcn_features import MACRO_CHANNELS, prepare_tcn_inputs

    HOUR = pd.Timedelta(hours=1)
    stopped = "Q005"
    missing_btc = at(hours(10))
    original = demo.TCNScenario.period

    def period(self, source, instrument, stamp, length, fields, *, delay=0):
        if source == demo.SOURCES.macro and instrument == demo.SOURCES.macro_btc:
            if stamp == missing_btc:
                return
        if source == demo.SOURCES.daily_spot and instrument == self.spot[stopped].instrument_id:
            if stamp >= at(0) - pd.Timedelta(days=10):
                return
        original(self, source, instrument, stamp, length, fields, delay=delay)

    monkeypatch.setattr(demo.TCNScenario, "period", period)
    fixture = demo.Fixture(tmp_path)
    grid = demo.FOLD.grid
    origins = tuple(grid[(grid + 2 * HOUR <= at(hours(demo.LAST_DECISION))) & (grid < grid[-2])])
    roster = fixture.scenario.instruments
    inputs = prepare_tcn_inputs(
        fixture.scenario.ledger.open_snapshot(fixture.checkpoint),
        demo.SOURCES,
        origins,
        {symbol: account.route.signal.instrument_id for symbol, account in roster.items()},
    )
    expected = tuple(symbol for symbol in sorted(roster) if symbol != stopped)
    # W9.2C: turnover is NaN from the last daily bar + 3 days, so the stopped name drops out;
    # a missing BTC metric hour takes structural values instead of removing every symbol.
    assert len(inputs) == len(origins)
    assert all(batch.symbols == expected for batch in inputs)
    lagged = next(batch for batch in inputs if batch.origin == missing_btc + 48 * HOUR)
    macro = lagged.values[:, len(FEATURES) - len(MACRO_CHANNELS) :, -1]
    assert (macro[:, :5] == 0).all() and (macro[:, -1] == 1).all()
    assert np.isfinite(lagged.values).all()
