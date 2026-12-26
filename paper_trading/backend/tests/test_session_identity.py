"""A session continues only under the rules, mode and score source it was started with."""

import json
import shutil

import pandas as pd
import pytest
from paper_trading.engine.replay import run_replay

from quant.nat import not_nat
from tests.conftest import make_orchestrator

HOUR = not_nat(pd.Timedelta(hours=1))


@pytest.fixture
def session_db(world, tmp_path):
    path = tmp_path / "session.sqlite3"
    make_orchestrator(world, db_path=path)[0].initialise()
    return path


def _resume(world, path, **changes):
    settings = world.settings.model_copy(update=changes)
    orch, _ = make_orchestrator(world, db_path=path, settings=settings)
    orch.initialise()
    return orch


def test_unchanged_session_resumes_without_a_warning(world, session_db):
    # Operational settings may change between runs.
    orch = _resume(world, session_db, port=9000, cycle_grace_seconds=120)
    assert orch.db.query("SELECT * FROM events WHERE level = 'WARNING'") == []


def test_session_refuses_a_changed_strategy(world, session_db, tmp_path):
    package = shutil.copytree(world.settings.model_package, tmp_path / "package")
    strategy = json.loads((package / "strategy.json").read_text(encoding="utf-8"))
    strategy["product"]["risk_halt_additive_drawdown"] = -0.001  # not a constant of `quant`
    (package / "strategy.json").write_text(json.dumps(strategy), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different strategy"):
        _resume(world, session_db, model_package=str(package))


def test_session_refuses_another_mode(world, session_db):
    with pytest.raises(RuntimeError, match="different mode"):
        _resume(world, session_db, mode="live")


def test_changed_strategy_code_is_recorded_when_a_session_resumes(world, session_db):
    orch, _ = make_orchestrator(world, db_path=session_db)
    with orch.db.transaction() as conn:
        conn.execute(
            "UPDATE sessions SET config_json ="
            " json_set(config_json, '$.shared_code.\"quant.execution\"', 'older')"
        )
    orch.initialise()
    event = orch.db.one("SELECT message FROM events WHERE level = 'WARNING'")
    assert event is not None and "quant.execution" in event["message"]


def test_replay_continues_only_with_the_same_score_source(world, tmp_path):
    path = tmp_path / "scores.sqlite3"
    end = world.start + 3 * HOUR
    replay = run_replay(world.settings, world.start, end, db_path=path, score_override=world.scores)
    before = replay.db.query("SELECT * FROM ledger")
    with pytest.raises(RuntimeError, match="score source"):
        run_replay(world.settings, world.start, end + HOUR, db_path=path)
    assert replay.db.query("SELECT * FROM ledger") == before
