"""The requested replay interval is nonempty, but its remaining suffix may be empty."""

import pandas as pd
import pytest
from paper_trading.engine.orchestrator import Orchestrator
from paper_trading.engine.replay import run_replay
from paper_trading.model.testing import create_synthetic_package
from paper_trading.storage.db import iso

HOUR = pd.Timedelta(hours=1)


def _snapshot(db):
    # Restoring a session can log events. Economic rows and pending orders must not change.
    tables = (
        "cycles",
        "predictions",
        "signals",
        "targets",
        "orders",
        "trades",
        "positions",
        "ledger",
        "book_state",
        "trend_days",
        "trend_positions",
        "equity_daily",
    )
    return {table: db.query(f"SELECT * FROM {table} ORDER BY rowid") for table in tables}


@pytest.mark.parametrize(
    ("start_minutes", "end_minutes"),
    [(0, 0), (60, 0), (30, 60), (0, 90), (0, None)],
    ids=["empty", "reversed", "partial-start", "partial-end", "missing-end"],
)
def test_invalid_replay_range_does_not_create_database(world, tmp_path, start_minutes, end_minutes):
    path = tmp_path / "invalid.sqlite3"
    with pytest.raises(ValueError):
        run_replay(
            world.settings,
            world.start + pd.Timedelta(minutes=start_minutes),
            # NaT is deliberate: a missing bound must be refused at run time.
            world.start + pd.Timedelta(minutes=end_minutes) if end_minutes is not None else pd.NaT,  # ty: ignore[invalid-argument-type]
            db_path=path,
            score_override=world.scores,
        )
    assert not path.exists()


def test_replay_normalizes_boundaries_and_preserves_saved_status(world, tmp_path):
    path = tmp_path / "utc.sqlite3"
    end = world.start + HOUR
    initial = run_replay(
        world.settings,
        world.start.tz_localize(None),
        end.tz_convert("Europe/Warsaw"),
        db_path=path,
        score_override=world.scores,
    )
    assert initial.next_stamp() == end
    initial.set_state("DEGRADED", "delayed data")
    resumed = run_replay(world.settings, world.start, end, db_path=path)
    assert (resumed.state, resumed.reason) == ("DEGRADED", "delayed data")


def test_completed_replay_requires_saved_session_state(world, tmp_path):
    path = tmp_path / "missing-state.sqlite3"
    end = world.start + HOUR
    initial = run_replay(
        world.settings, world.start, end, db_path=path, score_override=world.scores
    )
    with initial.db.transaction() as conn:
        conn.execute("DELETE FROM app_state")
    with pytest.raises(RuntimeError, match="Missing app state"):
        run_replay(world.settings, world.start, end, db_path=path)
    assert initial.db.one("SELECT count(*) n FROM ledger") == {"n": 1}


@pytest.mark.parametrize("hours", [23, 24], ids=["before-day-close", "after-day-close"])
def test_completed_replay_is_idempotent(world, tmp_path, hours):
    path = tmp_path / "complete.sqlite3"
    end = world.start + hours * HOUR
    initial = run_replay(
        world.settings, world.start, end, db_path=path, score_override=world.scores
    )
    before = _snapshot(initial.db)
    assert len(before["ledger"]) == hours
    assert len(before["equity_daily"]) == hours // 24
    assert before["trades"]
    assert initial.db.one(
        "SELECT 1 FROM orders WHERE status='PENDING' AND row_stamp=?", (iso(end),)
    )
    for _ in range(2):
        resumed = run_replay(
            world.settings,
            world.start,
            end,
            db_path=path,
            score_override=world.scores,
            progress=lambda *_: pytest.fail("unexpected replay progress"),
        )
        assert resumed.next_stamp() == end
        assert resumed.state == initial.state == "RUNNING"
        assert _snapshot(resumed.db) == before


def test_completed_replay_at_archive_boundary_never_reads_missing_prices(
    world, tmp_path, monkeypatch
):
    path = tmp_path / "boundary.sqlite3"
    end = world.start + 6 * HOUR
    initial = run_replay(
        world.settings, world.start, end, db_path=path, score_override=world.scores
    )
    assert initial.db.one(
        "SELECT 1 FROM positions WHERE stamp=? AND quantity!=0", (iso(end - HOUR),)
    )
    before = _snapshot(initial.db)
    world.settings.archives.perp_1h = []

    def unexpected_work(*args, **kwargs):
        pytest.fail("completed replay must not warm up or process market data")

    monkeypatch.setattr(Orchestrator, "warm_up", unexpected_work)
    monkeypatch.setattr(Orchestrator, "run_cycle", unexpected_work)
    resumed = run_replay(world.settings, world.start, end, db_path=path, block_features=False)
    assert _snapshot(resumed.db) == before


def test_replay_cannot_shorten_session_or_skip_identity_checks(world, tmp_path):
    path = tmp_path / "resume.sqlite3"
    end = world.start + 5 * HOUR
    initial = run_replay(
        world.settings, world.start, end, db_path=path, score_override=world.scores
    )
    before = _snapshot(initial.db)
    with pytest.raises(ValueError, match="starts at"):
        run_replay(world.settings, world.start + HOUR, end, db_path=path)
    other = create_synthetic_package(
        tmp_path / "other",
        architecture="mlp_ranker",
        sequence_length=24,
        config={"hidden": 8},
        seed=1,
        strategy_from=world.settings.model_package,
        model_id="other-model",
    )
    settings = world.settings.model_copy(update={"model_package": str(other)})
    with pytest.raises(RuntimeError, match="different model package"):
        run_replay(settings, world.start, end, db_path=path)
    with pytest.raises(ValueError, match="beyond"):
        run_replay(world.settings, world.start, end - HOUR, db_path=path)
    assert _snapshot(initial.db) == before


def test_extend_completed_replay_one_hour_then_several_hours(world, tmp_path):
    path = tmp_path / "extend.sqlite3"

    def replay(hours, db_path=path):
        return run_replay(
            world.settings,
            world.start,
            world.start + hours * HOUR,
            db_path=db_path,
            score_override=world.scores,
        )

    replay(5)
    replay(5)
    ticks = []
    extended = run_replay(
        world.settings,
        world.start,
        world.start + 6 * HOUR,
        db_path=path,
        score_override=world.scores,
        progress=lambda i, n, _: ticks.append((i, n)),
    )
    assert ticks == [(1, 1)]
    assert extended.next_stamp() == world.start + 6 * HOUR
    resumed = replay(25)
    uninterrupted = replay(25, tmp_path / "once.sqlite3")
    for table in ("ledger", "trades", "targets", "orders", "equity_daily"):
        sql = f"SELECT * FROM {table} ORDER BY rowid"
        assert resumed.db.query(sql) == uninterrupted.db.query(sql)
