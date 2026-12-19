"""A session risk halt must survive scheduler retries and historical replay resumes."""

import json

import pandas as pd
import pytest
from paper_trading.clock import ReplayClock
from paper_trading.engine.orchestrator import DataNotReady
from paper_trading.engine.replay import run_replay
from paper_trading.market.acquisition import DatasetReport
from paper_trading.runtime import Runtime
from paper_trading.storage.db import Database, iso
from paper_trading.strategy.trend import TrendResult

from tests.conftest import make_orchestrator, run_hours

HOUR = pd.Timedelta(hours=1)


@pytest.fixture
def halted_session(world, tmp_path, monkeypatch):
    """Cross the real product threshold on day one, then recover on day two."""
    path = tmp_path / "halt.sqlite3"
    orch, clock = make_orchestrator(world, db_path=path)
    orch.initialise()
    orch.warm_up()

    def trend(daily, start, end):
        days = pd.date_range(start, end, inclusive="left", freq="D")
        returns = [-0.70, 0.20][: len(days)]
        return TrendResult(
            pd.DataFrame({"net": returns, "gross": returns, "turnover": 0.0}, index=days)
        )

    monkeypatch.setattr(orch.trend, "run", trend)
    run_hours(orch, clock, 24)
    assert orch.state == "PAUSED"
    assert orch.db.one("SELECT drawdown FROM equity_daily")["drawdown"] < orch.strategy.halt_level
    return orch, clock, path


@pytest.mark.parametrize(
    "fault",
    ["data", "data_then_catch_up", "rollback", "repeated_rollback", "late", "degraded_report"],
)
def test_scheduler_cannot_reopen_halted_session(world, halted_session, monkeypatch, fault):
    previous, _, path = halted_session
    stamp = previous.next_stamp()
    clock = ReplayClock(previous.due_at(stamp))
    if fault == "late":
        clock.set(previous.deadline(stamp) + pd.Timedelta(minutes=1))
    settings = world.settings.model_copy(update={"db_path": str(path), "run_scheduler": True})
    runtime = Runtime(settings, clock=clock)
    orch, _ = make_orchestrator(world, db_path=path, clock=clock, settings=settings)
    monkeypatch.setattr(runtime, "build_orchestrator", lambda: orch)
    failures = {"rollback": 1, "repeated_rollback": 3}.get(fault, 0)
    save_book = orch.store.save_book
    attempts = 0

    def ensure_data(hour, require):
        nonlocal attempts
        attempts += 1
        if attempts > 5:
            pytest.fail("scheduler did not advance after recovery")
        if hour == stamp + HOUR:
            runtime.stop_event.set()  # finish one more normal cycle after recovery
        if attempts == 1 and fault in ("data", "data_then_catch_up"):
            if fault == "data_then_catch_up":
                clock.set(orch.deadline(hour))
            raise DataNotReady("missing hourly bars")
        if attempts == 1 and fault == "degraded_report":
            return [DatasetReport("perp_1h", "DEGRADED")]
        return []

    def save_then_fail(*args):
        save_book(*args)
        if attempts <= failures:
            raise OSError("interrupted write")

    monkeypatch.setattr(orch, "ensure_data", ensure_data)
    monkeypatch.setattr(orch.store, "save_book", save_then_fail)
    runtime._run()
    assert orch.db.one("SELECT count(*) n FROM cycles WHERE status='FAILED'")["n"] == failures
    cycles = orch.db.query(
        "SELECT kind, reason FROM cycles WHERE status='COMPLETED' AND stamp>=? ORDER BY stamp",
        (iso(stamp),),
    )
    first = "CATCH_UP" if fault in ("late", "data_then_catch_up") else "LIVE"
    assert [row["kind"] for row in cycles] == [first, "LIVE"]
    # Decisions are stamped one hour before the cycle that finalizes them.
    rows = orch.db.query(
        "SELECT DISTINCT stamp, applied FROM signals WHERE stamp>=? AND weight!=0 ORDER BY stamp",
        (iso(stamp - HOUR),),
    )
    assert rows == [{"stamp": iso(hour), "applied": 0} for hour in (stamp - HOUR, stamp)]
    assert all(row["reason"] == "PAUSED" for row in cycles)
    assert orch.db.one("SELECT state, halted FROM app_state") == {"state": "PAUSED", "halted": 1}
    for hour in (stamp + HOUR, stamp + 2 * HOUR):
        pd.testing.assert_series_equal(
            orch.portfolio.target_row(hour), previous.portfolio.target_row(hour)
        )


@pytest.mark.parametrize("state", ["DEGRADED", "ERROR"])
def test_recovered_cycle_without_risk_halt_still_applies_signals(world, tmp_path, state):
    orch, clock = make_orchestrator(world, db_path=tmp_path / "active.sqlite3")
    orch.initialise()
    orch.warm_up()
    run_hours(orch, clock, 1)
    orch.set_state(state, "temporary failure")
    run_hours(orch, clock, 2)
    assert orch.db.one("SELECT 1 FROM signals WHERE applied=1 AND weight!=0")
    assert orch.db.one("SELECT 1 FROM trades")


def test_completed_replay_keeps_halt_and_open_positions(world, halted_session):
    orch, _, path = halted_session
    end = orch.next_stamp()
    before = orch.db.query("SELECT * FROM book_state")
    resumed = run_replay(
        world.settings, world.start, end, db_path=path, score_override=world.scores
    )
    assert resumed.next_stamp() == end
    assert resumed.state == "PAUSED"
    assert resumed.db.one("SELECT state, halted FROM app_state") == {"state": "PAUSED", "halted": 1}
    assert resumed.db.query("SELECT * FROM book_state") == before
    assert not resumed.db.one(
        "SELECT 1 FROM events WHERE kind='STATE' AND message LIKE 'RUNNING:%'"
    )


def test_resumed_replay_matches_uninterrupted_halt(world, halted_session, tmp_path):
    orch, clock, _ = halted_session
    stamp = orch.next_stamp()
    copy = Database(tmp_path / "resume.sqlite3")
    orch.db.connect().backup(copy.connect())
    run_hours(orch, clock, 13)
    resumed = run_replay(
        world.settings,
        world.start,
        stamp + 13 * HOUR,
        db_path=copy.path,
        score_override=world.scores,
    )
    assert resumed.state == "PAUSED"
    assert not resumed.db.one(
        "SELECT 1 FROM events WHERE kind='STATE' AND message LIKE 'RUNNING:%'"
    )
    assert resumed.portfolio.target_row(stamp).abs().sum() > 0
    assert resumed.portfolio.target_row(stamp + 12 * HOUR).abs().sum() == 0
    assert (
        resumed.db.one(
            "SELECT COUNT(*) n FROM signals WHERE stamp>=? AND applied=1", (iso(stamp - HOUR),)
        )["n"]
        == 0
    )
    for sql in ("SELECT * FROM ledger ORDER BY stamp", "SELECT * FROM trades ORDER BY trade_id"):
        pd.testing.assert_frame_equal(orch.db.frame(sql), resumed.db.frame(sql), check_exact=True)


def test_halt_outlives_recovery_and_reports_blocked_decision(halted_session):
    orch, clock, _ = halted_session
    run_hours(orch, clock, 24)
    assert (
        orch.db.one("SELECT drawdown FROM equity_daily ORDER BY day DESC LIMIT 1")["drawdown"]
        > orch.strategy.halt_level
    )
    result = run_hours(orch, clock, 1)[0]
    row = orch.db.one(
        "SELECT reason, details_json FROM cycles WHERE cycle_id=?", (result["cycle_id"],)
    )
    assert result["reason"] == row["reason"] == "PAUSED"
    details = json.loads(row["details_json"])
    assert details["decision_reason"] == "PAUSED"
    assert details["signal_reason"] == "OK"
    assert orch.portfolio.target_row(orch.next_stamp()).abs().sum() == 0


def test_missing_risk_state_rolls_back_cycle(world, tmp_path):
    orch, clock = make_orchestrator(world, db_path=tmp_path / "missing.sqlite3")
    orch.initialise()
    orch.warm_up()
    run_hours(orch, clock, 1)
    stamp = orch.next_stamp()
    with orch.db.transaction() as conn:
        conn.execute("DELETE FROM app_state")
    with pytest.raises(RuntimeError, match="Missing app state"):
        run_hours(orch, clock, 1)
    assert orch.next_stamp() == stamp
    assert not orch.db.one("SELECT 1 FROM ledger WHERE stamp=?", (iso(stamp),))
