"""Orchestrator on a synthetic market: warm-up, hourly cycles, idempotency, restart, catch-up, halt."""

import copy

import numpy as np
import pandas as pd
import pytest
from paper_trading.clock import ReplayClock
from paper_trading.engine.orchestrator import CHAIN_WARMUP_HOURS
from paper_trading.engine.replay import run_replay
from paper_trading.live_check import run as live_check
from paper_trading.model.testing import create_synthetic_package
from paper_trading.runtime import Runtime
from paper_trading.settings import Settings
from paper_trading.strategy.config import StrategyConfig
from paper_trading.strategy.signals import PortfolioEngine

from quant.nat import not_nat
from quant.signals.cross_sectional import TargetWeights, desired_book
from quant.signals.persistence import HOUR, HourlySchedule
from tests.conftest import make_orchestrator, run_hours

LEDGER = "SELECT * FROM ledger ORDER BY stamp"
SIGNALS = "SELECT stamp, symbol, persistent_rank, strength, eligible, selection, tcn_weight, momentum_weight, weight FROM signals ORDER BY stamp, symbol"
TARGETS = "SELECT stamp, symbol, weight FROM targets ORDER BY stamp, symbol"
EQUITY = "SELECT day, sleeve_a, sleeve_b, product, cumulative, peak, drawdown, equity FROM equity_daily ORDER BY day"


def _session(world, path):
    orch, clock = make_orchestrator(world, db_path=path)
    orch.initialise()
    orch.warm_up()
    return orch, clock


def test_hourly_targets_match_batch_after_expiry_and_cancellation():
    start = not_nat(pd.Timestamp("2026-08-24", tz="UTC"))
    schedule = HourlySchedule(start, start + 24 * HOUR)
    portfolio = PortfolioEngine(start)
    portfolio.add(start, pd.Series({"EXPIRED": 0.5}))
    for i, weight in [(10, 0.25), (11, 2.0**-60), (12, -0.25)]:
        portfolio.add(start + i * HOUR, pd.Series({"SMALL": weight}))
    portfolio.add(start + 22 * HOUR, pd.Series({"LATE": 0.5}))

    targets = TargetWeights(schedule, "tcn+momentum", portfolio.targets())
    batch = desired_book(targets, schedule.end_exclusive)
    for stamp in schedule.grid:
        row = portfolio.target_row(stamp)
        assert "LATE" not in row
        pd.testing.assert_series_equal(
            row.reindex(batch.columns, fill_value=0.0),
            batch.loc[stamp],
            check_names=False,
            check_exact=True,
        )
    last = portfolio.target_row(schedule.grid[-1])
    assert last["EXPIRED"] == 0.0
    assert last["SMALL"] == 2.0**-60 / 12


def test_warm_up_then_cycles(world, tmp_path):
    orch, clock = _session(world, tmp_path / "a.sqlite3")
    assert orch.state == "READY"
    sid = orch.session.session_id
    assert orch.session.anchor == world.start - CHAIN_WARMUP_HOURS * pd.Timedelta(hours=1)
    warm = orch.db.one(
        "SELECT COUNT(DISTINCT stamp) AS n FROM predictions WHERE stamp < ?",
        (world.start.isoformat().replace("+00:00", "Z"),),
    )
    assert warm["n"] == CHAIN_WARMUP_HOURS
    results = run_hours(orch, clock, 30)
    assert [r["status"] for r in results] == ["COMPLETED"] * 30
    reasons = {r["reason"] for r in results}
    # the first cycle decides the origin an hour before the session: recorded, never applied
    assert results[0]["reason"] == "BEFORE_SESSION"
    assert {r["reason"] for r in results[1:]} <= {
        "OK",
        "PERSISTENCE_WARMUP",
        "NO_ELIGIBLE_BOOK",
    } and "OK" in reasons
    cycles = orch.db.frame("SELECT * FROM cycles WHERE kind = 'REPLAY' ORDER BY stamp")
    assert len(cycles) == 30 and cycles.cycle_id.is_unique
    assert cycles.cycle_id.iloc[0] == f"{sid}:{world.start.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    assert cycles.reason.tolist() == [r["reason"] for r in results]  # what the UI shows
    # decisions first trade at row u + 2 (sleeves of 12 decisions, mean of u-13 .. u-2)
    ledger = orch.db.frame(LEDGER)
    assert ledger.traded.iloc[:2].abs().sum() == 0 and ledger.traded.iloc[2:].abs().sum() > 0
    # one day closed at 23:00 -> one equity row, TREND starts on the session's first full day
    equity = orch.db.frame(EQUITY)
    assert len(equity) == 1 and equity.sleeve_b.notna().all()
    assert np.isclose(
        equity["product"].iloc[0],
        orch.strategy.w_a * ledger.net_return.iloc[:24].sum()
        + orch.strategy.w_b * equity.sleeve_b.iloc[0],
        rtol=0,
        atol=1e-15,
    )
    trades = orch.db.frame("SELECT * FROM trades")
    assert len(trades) > 0 and set(trades.side) <= {"BUY", "SELL"}
    assert (
        orch.db.frame("SELECT * FROM orders WHERE status = 'PENDING'").row_stamp.unique()
        == [(world.start + pd.Timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M:%SZ")]
    ).all()


def test_cycles_are_idempotent_and_ordered(world, tmp_path):
    orch, clock = _session(world, tmp_path / "a.sqlite3")
    first = run_hours(orch, clock, 3)
    before = orch.db.frame(LEDGER)
    again = orch.run_cycle(world.start + pd.Timedelta(hours=1), kind="REPLAY")
    assert again["status"] == "ALREADY_COMPLETED" and again["cycle_id"] == first[1]["cycle_id"]
    pd.testing.assert_frame_equal(before, orch.db.frame(LEDGER))
    with pytest.raises(RuntimeError, match="out of order"):
        orch.run_cycle(world.start + pd.Timedelta(hours=5), kind="REPLAY")


def test_restart_equals_uninterrupted_run(world, tmp_path):
    full, clock = _session(world, tmp_path / "full.sqlite3")
    run_hours(full, clock, 40)
    part, clock = _session(world, tmp_path / "part.sqlite3")
    run_hours(part, clock, 17)
    # a new process: fresh orchestrator on the same database, engines rebuilt from SQLite
    resumed, clock2 = make_orchestrator(
        world, db_path=tmp_path / "part.sqlite3", clock=ReplayClock(clock.now())
    )
    session = resumed.initialise()
    assert session.session_id == part.session.session_id
    resumed.warm_up()  # no-op: already warmed up
    assert resumed.next_stamp() == world.start + pd.Timedelta(hours=17)
    run_hours(resumed, clock2, 23)
    for sql in (LEDGER, SIGNALS, TARGETS, EQUITY):
        a, b = full.db.frame(sql), resumed.db.frame(sql)
        a = a.drop(columns=[c for c in ("session_id",) if c in a])
        b = b.drop(columns=[c for c in ("session_id",) if c in b])
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_catch_up_cycle_does_not_fill(world, tmp_path):
    orch, clock = _session(world, tmp_path / "a.sqlite3")
    run_hours(orch, clock, 20)
    stamp = orch.next_stamp()
    clock.set(orch.deadline(stamp) + pd.Timedelta(minutes=5))
    result = orch.run_cycle(stamp, kind="CATCH_UP")
    assert result["status"] == "COMPLETED" and result["kind"] == "CATCH_UP"
    row = orch.db.one(
        "SELECT * FROM ledger WHERE stamp = ?", (stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),)
    )
    assert row["filled_orders"] == 0 and row["blocked_orders"] > 0 and row["traded"] == 0
    missed = orch.db.frame(
        "SELECT status FROM orders WHERE row_stamp = ?", (stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),)
    )
    assert set(missed.status) == {
        "MISSED"
    }  # priced, but the data came after the execution deadline
    # the next ordinary cycle trades again
    run_hours(orch, clock, 1)
    nxt = orch.db.one("SELECT filled_orders FROM ledger ORDER BY stamp DESC LIMIT 1")
    assert nxt["filled_orders"] > 0


def test_missing_prices_block_orders(tmp_path):
    from tests.synthetic import make_world

    world = make_world(tmp_path, hours=48, missing_prices=["2026-03-01 20:00"])
    orch, clock = _session(world, tmp_path / "a.sqlite3")
    run_hours(orch, clock, 24)
    row = orch.db.one("SELECT * FROM ledger WHERE stamp = '2026-03-01T20:00:00Z'")
    assert row["prices_missing"] > 0
    assert orch.db.one("SELECT COUNT(*) AS n FROM orders WHERE status = 'BLOCKED'")["n"] > 0
    # held names without a price are force-exited at their last mark, fee-bearing, outside the turnover cap
    exits = orch.db.frame("SELECT * FROM orders WHERE status = 'FORCED_EXIT'")
    assert (
        len(exits) == row["forced_exits"] > 0 and (exits.row_stamp == "2026-03-01T20:00:00Z").all()
    )
    assert row["forced_traded"] > 0 and np.isclose(
        row["traded"] * orch.book.cost_one_way, -row["cost"], rtol=0, atol=1e-15
    )
    assert orch.db.one("SELECT COUNT(*) AS n FROM trades WHERE order_id LIKE '%:FORCED_EXIT'")[
        "n"
    ] == len(exits)


def test_risk_halt_pauses_and_survives_restart(world, tmp_path):
    orch, clock = _session(world, tmp_path / "a.sqlite3")
    raw = copy.deepcopy(orch.strategy.raw)
    raw["product"]["risk_halt_additive_drawdown"] = (
        1e-9  # any drawdown (even 0) is below it: halt at the first day close
    )
    orch.strategy = StrategyConfig(raw)
    run_hours(orch, clock, 24)
    assert orch.state == "PAUSED"
    assert orch.db.one("SELECT halted FROM app_state")["halted"] == 1
    assert orch.db.one("SELECT COUNT(*) AS n FROM events WHERE kind = 'RISK_HALT'")["n"] >= 1
    run_hours(orch, clock, 6)
    paused = orch.db.frame(
        "SELECT reason FROM cycles WHERE kind = 'REPLAY' ORDER BY stamp"
    ).reason.iloc[24:]
    assert (paused == "PAUSED").all()
    resumed, clock2 = make_orchestrator(
        world, db_path=tmp_path / "a.sqlite3", clock=ReplayClock(clock.now())
    )
    resumed.initialise()
    assert resumed.state == "PAUSED"
    for stamp in pd.date_range(world.start, world.start + pd.Timedelta(hours=40), freq="h"):
        pd.testing.assert_series_equal(
            orch.portfolio.target_row(stamp), resumed.portfolio.target_row(stamp)
        )


def test_session_refuses_another_model_package(world, tmp_path):
    db = tmp_path / "a.sqlite3"
    orch, _ = _session(world, db)
    other = create_synthetic_package(
        tmp_path / "pkg",
        architecture="mlp_ranker",
        sequence_length=24,
        config={"hidden": 8},
        seed=1,
        strategy_from=orch.settings.model_package,
        model_id="synthetic-mlp-test",
    )
    settings = world.settings.model_copy(update={"model_package": str(other)})
    second, _ = make_orchestrator(world, db_path=db, settings=settings)
    with pytest.raises(RuntimeError, match="different model package"):
        second.initialise()


@pytest.mark.parametrize("suffix", ["", "_v2"], ids=["v1", "v2"])
def test_default_model_cannot_reuse_previous_session(world, tmp_path, package_path, suffix):
    package_path = package_path.with_name(package_path.name + suffix)
    db = tmp_path / "previous.sqlite3"
    prior_settings = world.settings.model_copy(
        update={"model_package": str(package_path), "db_path": str(db)}
    )
    previous, clock = make_orchestrator(world, db_path=db, settings=prior_settings)
    session = previous.initialise()
    previous.warm_up()
    run_hours(previous, clock, 4)

    default_settings = prior_settings.model_copy(
        update={"model_package": Settings().model_package, "run_scheduler": True}
    )
    current, _ = make_orchestrator(world, db_path=db, settings=default_settings)
    with pytest.raises(RuntimeError, match="different model package"):
        current.initialise()
    assert current.session is None
    assert Runtime(default_settings, clock=clock).session_id() is None
    assert not Runtime(default_settings, clock=clock).allocation_editable()
    with pytest.raises(RuntimeError, match="requires its original model package"):
        live_check(db, tmp_path / "live-check.json", default_settings)

    archived = default_settings.model_copy(
        update={"run_scheduler": False, "session_id": session.session_id}
    )
    assert Runtime(archived, clock=clock).session_id() is None
    original = archived.model_copy(update={"model_package": str(package_path)})
    assert Runtime(original, clock=clock).session_id() == session.session_id


def test_replay_command_runs_the_same_engine(world, tmp_path):
    db = tmp_path / "replay.sqlite3"
    orch = run_replay(
        world.settings,
        world.start,
        world.start + pd.Timedelta(hours=30),
        db_path=db,
        score_override=world.scores,
        block_features=True,
    )
    assert orch.state == "RUNNING"
    direct, clock = _session(world, tmp_path / "direct.sqlite3")
    run_hours(direct, clock, 30)
    a, b = (
        orch.db.frame(LEDGER).drop(columns="session_id"),
        direct.db.frame(LEDGER).drop(columns="session_id"),
    )
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_replay_resumes_an_interrupted_database(world, tmp_path):
    db = tmp_path / "replay.sqlite3"
    run_replay(
        world.settings,
        world.start,
        world.start + pd.Timedelta(hours=20),
        db_path=db,
        score_override=world.scores,
    )
    resumed = run_replay(
        world.settings,
        world.start,
        world.start + pd.Timedelta(hours=30),
        db_path=db,
        score_override=world.scores,
    )
    once = run_replay(
        world.settings,
        world.start,
        world.start + pd.Timedelta(hours=30),
        db_path=tmp_path / "once.sqlite3",
        score_override=world.scores,
    )
    a, b = (
        resumed.db.frame(LEDGER).drop(columns="session_id"),
        once.db.frame(LEDGER).drop(columns="session_id"),
    )
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    event = resumed.db.one("SELECT at FROM events WHERE kind = 'SESSION_RESTORED'")
    assert event is not None
    restored = event["at"]
    assert (
        restored
        == (world.start + pd.Timedelta(hours=20, seconds=90)).strftime("%Y-%m-%dT%H:%M:%S") + "Z"
    )
    with pytest.raises(ValueError, match="starts at"):
        run_replay(
            world.settings,
            world.start + pd.Timedelta(hours=1),
            world.end,
            db_path=db,
            score_override=world.scores,
        )
