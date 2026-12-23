"""Capital split between the TCN and TREND sleeves: default, scheduled changes, API, migration."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from paper_trading.api.app import build_app
from paper_trading.clock import ReplayClock
from paper_trading.runtime import Runtime
from paper_trading.strategy import allocation

from quant.nat import not_nat
from tests.conftest import make_orchestrator, run_hours
from tests.synthetic import make_world

LOCAL = "http://127.0.0.1"  # an allowed host (settings.allowed_hosts)
EQUITY = "SELECT day, sleeve_a, sleeve_b, product FROM equity_daily ORDER BY day"


@pytest.fixture
def world100(tmp_path):
    return make_world(tmp_path, hours=100)


def _session(world, path):
    orch, clock = make_orchestrator(world, db_path=path)
    orch.initialise()
    orch.warm_up()
    return orch, clock


def _runtime(world, path, clock):
    settings = world.settings.model_copy(update={"db_path": str(path), "run_scheduler": True})
    return Runtime(settings, clock=clock)  # writer process, scheduler not started


def test_split_validation():
    assert allocation.split(0.669608) == (0.669608, 0.330392)
    assert allocation.split(1) == (1.0, 0.0) and allocation.split(0) == (0.0, 1.0)
    for bad in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            allocation.split(bad)
    assert allocation.next_day(
        not_nat(pd.Timestamp("2026-12-06 23:59:59", tz="UTC"))
    ) == pd.Timestamp("2026-12-07", tz="UTC")


def test_change_applies_from_the_next_utc_day(world100, tmp_path):
    db = tmp_path / "a.sqlite3"
    orch, clock = _session(world100, db)
    default = (orch.strategy.w_a, orch.strategy.w_b)
    k0 = orch.session.initial_capital
    run_hours(orch, clock, 30)  # day 1 closed; now 2026-03-02 ~06:00
    runtime = _runtime(world100, db, clock)
    with TestClient(build_app(runtime, manage_runtime=False), base_url=LOCAL) as client:
        body = client.put("/api/v1/config/allocation", json={"tcn_share": 0.25}).json()["data"]
        assert body["editable"] and body["current"]["tcn"] == default[0]
        assert body["pending"] == {
            "tcn": 0.25,
            "trend": 0.75,
            "effective_day": "2026-03-03T00:00:00Z",
        }
        # setting today's split again cancels the pending change; setting it anew schedules it again
        assert (
            client.put("/api/v1/config/allocation", json={"tcn_share": default[0]}).json()["data"][
                "pending"
            ]
            is None
        )
        client.put("/api/v1/config/allocation", json={"tcn_share": 0.25})
        assert client.put("/api/v1/config/allocation", json={"tcn_share": 1.5}).status_code == 422
    run_hours(orch, clock, 20)  # into day 3 (2026-03-03 02:00)
    runtime.set_allocation(1.0)  # TREND off from day 4
    run_hours(orch, clock, 46)  # day 4 closed
    eq = orch.db.frame(EQUITY)
    assert list(eq.day.str[:10]) == ["2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04"]
    expected = [default, default, (0.25, 0.75), (1.0, 0.0)]
    for (w_a, w_b), (_, r) in zip(expected, eq.iterrows(), strict=True):
        assert (
            r["product"] == w_a * r.sleeve_a + w_b * r.sleeve_b
        )  # same arithmetic as the orchestrator
    assert (
        eq["product"].iloc[3] == eq.sleeve_a.iloc[3]
    )  # TREND at 0 % contributes nothing (it still runs)
    assert np.isfinite(eq.sleeve_b.iloc[3])
    # USDT amounts of the TCN sleeve follow the capital of each day; its decisions (weights) do not change
    trades = orch.db.frame("SELECT stamp, notional FROM trades")
    ledger = orch.db.frame("SELECT stamp, traded FROM ledger").set_index("stamp").traded
    for day, w_a in (("2026-03-02", default[0]), ("2026-03-03", 0.25), ("2026-03-04", 1.0)):
        part = trades[trades.stamp.str.startswith(day)]
        traded = part.groupby("stamp").notional.apply(lambda x: x.abs().sum())
        assert np.allclose(
            traded.to_numpy(), ledger.loc[traded.index].to_numpy() * k0 * w_a, rtol=1e-12, atol=1e-9
        )
    history = [
        (r.effective_day[:10], r.w_a, r.source)
        for r in allocation.history(orch.db.connect(), orch.session.session_id)
    ]
    assert history == [
        ("2026-03-01", default[0], "package"),
        ("2026-03-03", 0.25, "user"),
        ("2026-03-04", 1.0, "user"),
    ]
    assert orch.db.one("SELECT COUNT(*) AS n FROM events WHERE kind = 'ALLOCATION'")["n"] == 4


def test_default_split_is_recorded_and_restored(world, tmp_path):
    db = tmp_path / "a.sqlite3"
    orch, clock = _session(world, db)
    sid = orch.session.session_id
    rows = allocation.history(orch.db.connect(), sid)
    assert [(r.w_a, r.w_b, r.source) for r in rows] == [
        (orch.strategy.w_a, orch.strategy.w_b, "package")
    ]
    # a session without recorded allocation rows gets the default package split on resume
    with orch.db.transaction() as conn:
        conn.execute("DELETE FROM allocations WHERE session_id = ?", (sid,))
    resumed, _ = make_orchestrator(world, db_path=db, clock=ReplayClock(clock.now()))
    resumed.initialise()
    assert [(r.w_a, r.source) for r in allocation.history(resumed.db.connect(), sid)] == [
        (orch.strategy.w_a, "package")
    ]


def test_read_only_database_refuses_changes(world, tmp_path):
    db = tmp_path / "a.sqlite3"
    orch, clock = _session(world, db)
    run_hours(orch, clock, 3)
    settings = world.settings.model_copy(update={"db_path": str(db), "run_scheduler": False})
    with TestClient(
        build_app(Runtime(settings, clock=clock), manage_runtime=False), base_url=LOCAL
    ) as client:
        assert client.get("/api/v1/config/allocation").json()["data"]["editable"] is False
        response = client.put("/api/v1/config/allocation", json={"tcn_share": 0.5})
        assert response.status_code == 409 and "read-only" in response.json()["detail"]
