"""Clock, SQLite storage, writer lock, cycle atomicity and the scheduler's state machine."""

import sqlite3
import threading
from typing import cast

import pandas as pd
import pytest
from paper_trading.clock import ManualClock, ReplayClock, SystemClock
from paper_trading.engine.orchestrator import DataNotReady, Orchestrator
from paper_trading.runtime import Runtime, WriterLock
from paper_trading.storage.db import MIGRATIONS, Database
from paper_trading.strategy.features import MetricsNotAvailable

from quant.nat import not_nat
from tests.conftest import make_orchestrator, run_hours


# ---------------------------------------------------------------------- clock
def test_clocks_are_utc_and_exchangeable():
    assert str(SystemClock().now().tz) == "UTC"
    clock = ManualClock("2026-11-01 10:00")
    assert clock.now() == pd.Timestamp("2026-11-01 10:00", tz="UTC")
    clock.advance("90s")
    assert clock.now() == pd.Timestamp("2026-11-01 10:01:30", tz="UTC")
    assert clock.sleep_until(not_nat(pd.Timestamp("2026-11-01 11:00", tz="UTC"))) is True
    assert clock.now() == pd.Timestamp("2026-11-01 11:00", tz="UTC")
    clock.sleep_until(not_nat(pd.Timestamp("2026-11-01 09:00", tz="UTC")))  # never moves backwards
    assert clock.now() == pd.Timestamp("2026-11-01 11:00", tz="UTC")
    stop = threading.Event()
    stop.set()
    assert clock.sleep_until(not_nat(pd.Timestamp("2026-11-02", tz="UTC")), stop) is False
    assert ReplayClock("2026-01-01").kind == "replay"


# ---------------------------------------------------------------------- database
def test_migrations_are_idempotent_and_versioned(tmp_path):
    db = Database(tmp_path / "a.sqlite3")
    assert db.version() == 0
    assert db.migrate() == [v for v, _, _ in MIGRATIONS]
    assert db.migrate() == []
    assert db.version() == MIGRATIONS[-1][0]
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {
        "sessions",
        "cycles",
        "predictions",
        "signals",
        "targets",
        "ledger",
        "orders",
        "trades",
        "funding_payments",
        "equity_daily",
        "events",
        "data_quality",
    } <= tables
    journal = db.one("PRAGMA journal_mode")
    assert journal is not None and journal["journal_mode"] == "wal"


def test_newer_schema_is_refused(tmp_path):
    db = Database(tmp_path / "a.sqlite3")
    db.migrate()
    with db.transaction() as conn:
        conn.execute("INSERT INTO schema_migrations VALUES (999, 'future', 'x')")
    with pytest.raises(RuntimeError, match="newer than this application"):
        Database(tmp_path / "a.sqlite3").migrate()


def test_transaction_rolls_back_and_readonly_cannot_write(tmp_path):
    db = Database(tmp_path / "a.sqlite3")
    db.migrate()
    with pytest.raises(ZeroDivisionError):
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO events (session_id, at, level, kind, message) VALUES (NULL, 'x', 'INFO', 'T', 'm')"
            )
            _ = 1 / 0
    assert db.count("SELECT COUNT(*) FROM events") == 0
    ro = Database(tmp_path / "a.sqlite3", readonly=True)
    assert ro.version() == db.version()
    with pytest.raises(sqlite3.OperationalError):
        ro.connect().execute(
            "INSERT INTO events (session_id, at, level, kind, message) VALUES (NULL, 'x', 'INFO', 'T', 'm')"
        )


@pytest.mark.parametrize("name", ["plain", "run#1", "run%201", "żółw 1"])
def test_readonly_opens_exactly_the_named_file(tmp_path, name):
    path = tmp_path / f"{name}.sqlite3"
    Database(path).migrate()
    before = set(tmp_path.iterdir())
    ro = Database(path, readonly=True)
    assert ro.version() > 0
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ro.connect().execute("CREATE TABLE t (x)")
    assert set(tmp_path.iterdir()) == before


def test_writer_lock_is_exclusive(tmp_path):
    first = WriterLock(tmp_path / "a.sqlite3").acquire()
    with pytest.raises(RuntimeError, match="already writing"):
        WriterLock(tmp_path / "a.sqlite3").acquire()
    first.release()
    WriterLock(tmp_path / "a.sqlite3").acquire().release()


# ---------------------------------------------------------------------- cycle atomicity
def test_failed_cycle_leaves_no_trace_and_can_be_retried(world, tmp_path, monkeypatch):
    orch, clock = make_orchestrator(world, db_path=tmp_path / "a.sqlite3")
    orch.initialise()
    orch.warm_up()
    run_hours(orch, clock, 5)
    before = {
        t: orch.db.one(f"SELECT COUNT(*) AS n FROM {t}")["n"]
        for t in ("ledger", "signals", "orders", "predictions")
    }
    stamp = orch.next_stamp()
    original = orch.store.save_pending

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(orch.store, "save_pending", boom)
    clock.set(orch.due_at(stamp))
    with pytest.raises(OSError):
        orch.run_cycle(stamp, kind="REPLAY")
    after = {t: orch.db.one(f"SELECT COUNT(*) AS n FROM {t}")["n"] for t in before}
    assert after == before
    assert orch.next_stamp() == stamp  # engines rebuilt from SQLite, not left one hour ahead
    monkeypatch.setattr(orch.store, "save_pending", original)
    assert orch.run_cycle(stamp, kind="REPLAY")["status"] == "COMPLETED"
    # the retried run equals a run that never failed
    clean, clock2 = make_orchestrator(world, db_path=tmp_path / "b.sqlite3")
    clean.initialise()
    clean.warm_up()
    run_hours(clean, clock2, 6)
    sql = "SELECT * FROM ledger ORDER BY stamp"
    pd.testing.assert_frame_equal(
        orch.db.frame(sql).drop(columns="session_id"),
        clean.db.frame(sql).drop(columns="session_id"),
        check_exact=True,
    )


# ---------------------------------------------------------------------- scheduler state machine
class _Report:
    def __init__(self, status="OK"):
        self.status, self.dataset = status, "perp_1h"


class FakeOrchestrator:
    """Stands in for the Orchestrator to drive Runtime._run through its branches."""

    def __init__(self, clock, start, stop, plan):
        self.clock, self.start, self.stop, self.plan = clock, start, stop, plan
        self.state, self.reason, self.session = "INITIALIZING", None, object()
        self.book = type("B", (), {"last_stamp": None})()
        self.states, self.cycles, self.ensure_calls = [], [], []
        self.failures = 0

    def initialise(self):
        return self.session

    def warm_up(self):
        if self.plan.pop("warm-up", None):
            raise MetricsNotAvailable("BTCUSDT metrics end before the last origin")
        self.set_state("READY", "warm")

    def set_state(self, state, reason=None):
        if self.plan.get("broken database"):
            raise sqlite3.OperationalError("disk I/O error")
        self.state, self.reason = state, reason
        self.states.append((state, reason))

    def heartbeat(self, next_cycle_at=None):
        pass

    def next_stamp(self):
        return (
            self.start
            if self.book.last_stamp is None
            else self.book.last_stamp + pd.Timedelta(hours=1)
        )

    def due_at(self, stamp):
        return stamp + pd.Timedelta(hours=1, seconds=90)

    def deadline(self, stamp):
        return stamp + pd.Timedelta(hours=1, minutes=50)

    def ensure_data(self, stamp, require=True):
        self.ensure_calls.append((stamp, require, self.clock.now()))
        mode = self.plan.get(stamp, "ok")
        if mode == "late" and require:
            raise DataNotReady("perp 1h complete for 3/40 symbols")
        if (
            mode == "slow"
            and require
            and self.clock.now() < stamp + pd.Timedelta(hours=1, minutes=5)
        ):
            raise DataNotReady("not yet")
        if mode == "malformed once":
            self.plan[stamp] = "ok"
            raise ValueError("invalid literal for int() with base 10: 'x'")
        return [_Report("DEGRADED" if mode == "degraded" else "OK")]

    def run_cycle(self, stamp, kind="LIVE", data_reports=None):
        if self.plan.get(stamp) == "fail":
            self.failures += 1
            if self.failures >= 3:
                self.stop.set()
            raise ValueError("boom")
        self.cycles.append((stamp, kind))
        self.book.last_stamp = stamp
        if len(self.cycles) >= 4:
            self.stop.set()
        return {"reason": "OK"}


def _runtime(world, tmp_path, plan):
    start = world.start
    clock = ManualClock(start - pd.Timedelta(minutes=10))
    settings = world.settings.model_copy(
        update={
            "db_path": str(tmp_path / "rt.sqlite3"),
            "run_scheduler": True,
            "data_retry_seconds": 60,
        }
    )
    runtime = Runtime(settings, clock=clock)
    fake = FakeOrchestrator(clock, start, runtime.stop_event, plan)
    # The fake duck-types the parts of Orchestrator that the scheduler loop drives.
    runtime.build_orchestrator = lambda: cast(Orchestrator, fake)
    runtime._record_failure = lambda orch, stamp, kind, error: None
    return runtime, fake, start


def test_scheduler_waits_retries_and_catches_up(world, tmp_path):
    h = pd.Timedelta(hours=1)
    runtime, fake, s = _runtime(
        world,
        tmp_path,
        {
            pd.Timestamp(world.start): "slow",
            pd.Timestamp(world.start) + h: "late",
            pd.Timestamp(world.start) + 2 * h: "degraded",
        },
    )
    runtime._run()
    assert fake.cycles == [
        (s, "LIVE"),
        (s + h, "CATCH_UP"),
        (s + 2 * h, "LIVE"),
        (s + 3 * h, "LIVE"),
    ]
    first = [c for c in fake.ensure_calls if c[0] == s]
    assert first[0][2] >= s + h + pd.Timedelta(seconds=90)  # never before close + grace
    assert len(first) >= 2  # retried while the data was late
    late = [c for c in fake.ensure_calls if c[0] == s + h]
    assert late[-1][1] is False and late[-1][2] > s + h + h + pd.Timedelta(
        minutes=50
    )  # after the deadline
    states = [st for st, _ in fake.states]
    assert "DEGRADED" in states and states[-1] == "RUNNING"
    assert any("CATCH_UP" in (r or "") for st, r in fake.states if st == "DEGRADED")
    assert any("degraded data" in (r or "") for st, r in fake.states if st == "DEGRADED")


def test_scheduler_goes_to_error_after_repeated_failures(world, tmp_path):
    runtime, fake, s = _runtime(world, tmp_path, {pd.Timestamp(world.start): "fail"})
    runtime._run()
    assert fake.cycles == []
    assert [st for st, _ in fake.states][-3:] == ["DEGRADED", "DEGRADED", "ERROR"]
    assert "3 consecutive failed cycles" in fake.states[-1][1]


def test_runtime_reports_error_for_an_incompatible_package(world, tmp_path):
    settings = world.settings.model_copy(
        update={
            "db_path": str(tmp_path / "x.sqlite3"),
            "model_package": str(tmp_path / "missing_package"),
        }
    )
    runtime = Runtime(settings, clock=ManualClock(world.start))
    runtime.build_orchestrator = lambda: make_orchestrator(
        world, db_path=tmp_path / "x.sqlite3", settings=settings
    )[0]
    runtime._run()
    assert runtime.state() == "ERROR" and runtime.reason()


def test_scheduler_survives_an_unexpected_data_error(world, tmp_path):
    runtime, fake, s = _runtime(world, tmp_path, {pd.Timestamp(world.start): "malformed once"})
    runtime._run()
    assert fake.cycles[0] == (s, "LIVE")
    assert any(st == "DEGRADED" and "ValueError" in r for st, r in fake.states)


def test_warm_up_waits_for_metrics_that_are_not_published_yet(world, tmp_path):
    runtime, fake, s = _runtime(world, tmp_path, {"warm-up": "no metrics"})
    runtime._run()
    assert fake.states[0][0] == "WARMING_UP" and "metrics" in fake.states[0][1]
    assert fake.cycles[0] == (s, "LIVE")


def test_scheduler_that_stops_unexpectedly_is_not_ready(world, tmp_path):
    runtime, _, _ = _runtime(world, tmp_path, {"broken database": True})
    runtime._run()
    assert runtime.state() == "ERROR" and "disk I/O error" in (runtime.reason() or "")


def test_writer_lock_is_kept_while_the_scheduler_still_runs(world, tmp_path, monkeypatch):
    runtime, _, _ = _runtime(world, tmp_path, {})
    finish = threading.Event()
    monkeypatch.setattr(runtime, "_run", finish.wait)
    runtime.start()
    try:
        runtime.stop(timeout=0.01)
        with pytest.raises(RuntimeError, match="already writing"):
            WriterLock(runtime.settings.db_path).acquire()
    finally:
        finish.set()
    runtime.stop()
    WriterLock(runtime.settings.db_path).acquire().release()
