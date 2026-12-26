"""The API must describe the last completed cycle of its own session, also when nothing is planned."""

import copy

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from paper_trading.api.app import build_app
from paper_trading.clock import ReplayClock
from paper_trading.runtime import Runtime
from paper_trading.storage.db import iso
from paper_trading.strategy import allocation
from paper_trading.strategy.config import StrategyConfig
from paper_trading.strategy.trend import TrendResult

from quant.nat import not_nat
from tests.conftest import make_orchestrator, run_hours

HOUR = not_nat(pd.Timedelta(hours=1))


@pytest.fixture
def session(world, tmp_path):
    orch, clock = make_orchestrator(world, db_path=tmp_path / "a.sqlite3")
    orch.initialise()
    orch.warm_up()
    return orch, clock


def _get(world, tmp_path, path, now):
    settings = world.settings.model_copy(update={"db_path": str(tmp_path / "a.sqlite3")})
    app = build_app(Runtime(settings, clock=ReplayClock(now)), manage_runtime=False)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        return client.get(f"/api/v1{path}").json()["data"]


def test_expired_targets_show_the_remaining_positions_being_closed(world, tmp_path, session):
    orch, clock = session
    raw = copy.deepcopy(orch.strategy.raw)
    raw["product"]["risk_halt_additive_drawdown"] = 1e-9  # halt at the first day close
    orch.strategy = StrategyConfig(raw)
    run_hours(orch, clock, 24 + 14)  # the last tranche expires 13 hours after the halt
    next_row = orch.next_stamp()
    assert orch.db.query("SELECT * FROM targets WHERE stamp = ?", (iso(next_row),)) == []
    target = _get(world, tmp_path, "/portfolio/target", clock.now())
    assert target["row_stamp"] == iso(next_row)
    assert len(target["rows"]) == len(orch._held_symbols()) > 0
    for row in target["rows"]:
        assert row["target_weight"] == 0 and row["delta"] == -row["current_weight"] != 0


def test_emptied_trend_basket_is_not_shown_as_held(world, tmp_path, session, monkeypatch):
    orch, clock = session

    def trend(daily, start, end):
        days = pd.date_range(start, end, inclusive="left", freq="D")
        frame = pd.DataFrame({"net": 0.0, "gross": 0.0, "turnover": 0.0}, index=days)
        return TrendResult(frame, {"S00USDT": 0.1} if len(days) == 1 else {})

    monkeypatch.setattr(orch.trend, "run", trend)
    run_hours(orch, clock, 24)
    summary = _get(world, tmp_path, "/portfolio", clock.now())
    assert (summary["sleeve_b_gross"], summary["sleeve_b_positions"]) == (0.1, 1)
    run_hours(orch, clock, 24)
    summary = _get(world, tmp_path, "/portfolio", clock.now())
    assert (summary["sleeve_b_gross"], summary["sleeve_b_positions"]) == (0.0, 0)
    positions = _get(world, tmp_path, "/portfolio/positions", clock.now())
    assert positions and all(row["sleeve"] == "A" for row in positions)


def test_unclosed_day_keeps_its_own_split_after_midnight(world, tmp_path, session):
    orch, clock = session
    run_hours(orch, clock, 23)  # the 23:00 cycle, which closes the day, is late
    sid = orch.session.session_id
    earned = orch.db.frame("SELECT net_return FROM ledger").net_return.sum()
    assert earned != 0
    with orch.db.transaction() as conn:
        weights = (orch.strategy.w_a, orch.strategy.w_b)
        allocation.schedule(conn, sid, 0.0, clock.now(), weights)
    after_midnight = world.start + 24 * HOUR + pd.Timedelta(minutes=30)
    summary = _get(world, tmp_path, "/portfolio", after_midnight)
    assert summary["cumulative_return"] == pytest.approx(orch.strategy.w_a * earned, abs=1e-15)


@pytest.mark.parametrize("path", ["/system/data-quality", "/system/data-quality?history=5"])
def test_data_quality_shows_only_the_current_session(world, tmp_path, session, path):
    orch, clock = session
    with orch.db.transaction() as conn:
        for sid, status in ((orch.session.session_id, "OK"), ("ANOTHER", "ERROR")):
            conn.execute(
                "INSERT INTO data_quality (session_id, checked_at, dataset, status)"
                " VALUES (?, ?, 'perp_1h', ?)",
                (sid, iso(clock.now()), status),
            )
    assert [row["status"] for row in _get(world, tmp_path, path, clock.now())] == ["OK"]
