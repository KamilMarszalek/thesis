"""Read-only REST API over a database written by the orchestrator (synthetic market)."""

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from paper_trading.api.app import build_app
from paper_trading.api.schemas import ReferencePerformance
from paper_trading.clock import ReplayClock
from paper_trading.engine.replay import run_replay
from paper_trading.runtime import Runtime
from paper_trading.settings import Settings
from paper_trading.storage.db import iso

from tests.synthetic import make_world

HOURS = 50
LOCAL = "http://127.0.0.1"  # TestClient's default host "testserver" is not an allowed host


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    world = make_world(tmp, hours=HOURS + 2)
    db = tmp / "replay.sqlite3"
    run_replay(
        world.settings,
        world.start,
        world.start + pd.Timedelta(hours=HOURS),
        db_path=db,
        score_override=world.scores,
    )
    settings = world.settings.model_copy(update={"db_path": str(db), "run_scheduler": False})
    clock = ReplayClock(world.start + pd.Timedelta(hours=HOURS, minutes=5))
    app = build_app(Runtime(settings, clock=clock), manage_runtime=False)
    with TestClient(app, base_url=LOCAL) as client:
        yield client, app, world


def _get_routes(app):
    # FastAPI >= 0.16x mounts included routers lazily, so enumerate the OpenAPI document instead of app.routes.
    return sorted(app.openapi()["paths"])


def test_every_endpoint_answers_with_an_envelope(served):
    client, app, _ = served
    paths = _get_routes(app)
    assert len(paths) >= 20
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, (path, response.text[:300])
        body = response.json()
        if path.startswith("/api/v1"):
            meta = body["meta"]
            assert meta["session_id"] and meta["model_id"] == "TCN_L24_REPAIRED_FINAL_PRE2026", path
            assert meta["generated_at"].endswith("Z") and "data" in body


WRITABLE = {"/api/v1/config/allocation": {"get", "put"}}  # the TCN/TREND split (test_allocation.py)


def test_only_get_routes_exist(served):
    client, app, _ = served
    for path, operations in app.openapi()["paths"].items():
        assert set(operations) == WRITABLE.get(path, {"get"}), (path, set(operations))
    for path in _get_routes(app):
        for method in ("post", "put", "patch", "delete"):
            if method in WRITABLE.get(path, ()):
                continue
            assert getattr(client, method)(path).status_code == 405, (method, path)
    # no order endpoint, and the one writable setting is refused on a read-only database
    assert not any(
        "order" in p and ops != {"get"}
        for p, ops in ((p, set(o)) for p, o in app.openapi()["paths"].items())
    )
    assert client.put("/api/v1/config/allocation", json={"tcn_share": 0.5}).status_code == 409


def test_status_and_readiness(served):
    client, _, world = served
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["state"] == "RUNNING"
    status = client.get("/api/v1/system/status").json()["data"]
    assert status["cycles_completed"] == HOURS and status["cycles_failed"] == 0
    assert status["last_cycle"]["stamp"] == (world.start + pd.Timedelta(hours=HOURS - 1)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    assert status["session"]["initial_capital"] == 10_000.0


def test_undefined_metrics_are_null_not_zero(served):
    client, _, _ = served
    perf = client.get("/api/v1/performance").json()["data"]
    product = perf["product"]
    assert product["days"] == 2
    for key in ("sharpe", "sortino", "volatility_annual"):
        assert product[key] is None, key  # < 30 days: undefined, never 0
    assert product["cumulative_return"] is not None
    # Reference comes from the active model package, never from an outdated archive path.
    ref = perf["reference"]
    model = client.get("/api/v1/model").json()["data"]
    assert (
        ref is not None
        and ref["days"] == 304
        and ref["checkpoint_sha256"] == model["checkpoint_sha256"]
        and "variant" not in ref
    )


def test_reference_is_null_when_the_package_has_no_backtest(tmp_path):
    from paper_trading.model.testing import create_synthetic_package

    default_pkg = Settings().model_package
    pkg = create_synthetic_package(
        tmp_path / "pkg",
        architecture="mlp_ranker",
        sequence_length=24,
        config={"hidden": 8},
        seed=1,
        strategy_from=default_pkg,
        model_id="synthetic-no-ref",
    )
    settings = Settings(
        db_path=str(tmp_path / "empty.sqlite3"),
        model_package=str(pkg),
        run_scheduler=False,
    )
    assert Runtime(settings).reference_performance is None
    # `train` writes this stub next to a new checkpoint
    stub = {"available": False, "checkpoint_sha256": "0" * 64}
    (pkg / "reference_performance.json").write_text(json.dumps(stub), encoding="utf-8")
    assert Runtime(settings).reference_performance is None


def test_every_packaged_backtest_matches_the_schema():
    files = sorted(Path(Settings().model_package).parent.glob("*/reference_performance.json"))
    assert files
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.pop("available") is True
        assert ReferencePerformance.model_validate(data).model_dump() == data, path


def test_ranking_and_pagination(served):
    client, _, _ = served
    ranking = client.get("/api/v1/ranking/latest").json()["data"]
    rows = ranking["rows"]
    assert len(rows) == 26
    assert [r["position"] for r in rows] == list(range(1, 27))
    scores = [r["score"] for r in rows]
    assert scores == sorted(scores, reverse=True)  # higher score = better position
    # the latest decision is the origin the last cycle finalized (cycle stamp - 1 h), with its weights
    signals = client.get("/api/v1/signals/latest").json()["data"]
    last = client.get("/api/v1/system/cycles", params={"limit": 1}).json()["data"]["items"][0]
    assert (
        ranking["stamp"]
        == signals["stamp"]
        == iso(pd.Timestamp(last["stamp"]) - pd.Timedelta(hours=1))
    )
    assert (
        any(r["weight"] for r in ranking["rows"]) and signals["longs"] > 0 and signals["shorts"] > 0
    )
    page = client.get("/api/v1/trades", params={"limit": 5, "offset": 0}).json()["data"]
    page2 = client.get("/api/v1/trades", params={"limit": 5, "offset": 5}).json()["data"]
    assert page["total"] == page2["total"] > 10 and len(page["items"]) == 5
    assert {t["trade_id"] for t in page["items"]}.isdisjoint(
        {t["trade_id"] for t in page2["items"]}
    )
    assert client.get("/api/v1/trades", params={"limit": 0}).status_code == 422


def test_status_filters_accept_only_known_values(served):
    client, _, _ = served
    for path, name, field in (
        ("/api/v1/orders", "status", "status"),
        ("/api/v1/system/events", "level", "level"),
    ):
        known = client.get(path).json()["data"]["items"][0][field]
        page = client.get(path, params={name: known}).json()["data"]
        assert page["total"] > 0 and {r[field] for r in page["items"]} == {known}
        assert client.get(path, params={name: "UNKNOWN"}).status_code == 422


def test_portfolio_is_consistent_with_positions(served):
    client, _, _ = served
    summary = client.get("/api/v1/portfolio").json()["data"]
    positions = client.get("/api/v1/portfolio/positions").json()["data"]
    gross = sum(abs(p["weight"]) for p in positions if p["sleeve"] == "A")
    assert abs(gross - summary["sleeve_a_gross"]) < 1e-9
    assert summary["initial_capital"] == 10_000.0


def test_ready_is_503_without_a_session(tmp_path):
    world = make_world(tmp_path, hours=4)
    settings = world.settings.model_copy(
        update={"db_path": str(tmp_path / "empty.sqlite3"), "run_scheduler": False}
    )
    app = build_app(Runtime(settings, clock=ReplayClock(world.start)), manage_runtime=False)
    with TestClient(app, base_url=LOCAL) as client:
        assert client.get("/ready").status_code == 503
        assert client.get("/health").status_code == 200


def test_foreign_host_header_is_refused(served):
    # A page whose name was DNS-rebound to 127.0.0.1 still sends its own Host header.
    client, _, _ = served
    rebound = {"host": "rebind.example:8000"}
    assert client.get("/health", headers=rebound).status_code == 400
    assert (
        client.put(
            "/api/v1/config/allocation", json={"tcn_share": 0.5}, headers=rebound
        ).status_code
        == 400
    )
    assert client.get("/health", headers={"host": "localhost:8000"}).status_code == 200
