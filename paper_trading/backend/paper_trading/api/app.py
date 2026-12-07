"""REST API (FastAPI). Every endpoint is GET except one setting: PUT /api/v1/config/allocation
(the TCN/TREND capital split, effective from the next UTC day). No endpoint places an order,
touches an exchange account or accepts credentials. CORS allows GET only, so the setting can be
changed only from the application's own origin; the server listens on 127.0.0.1.
"""

import json
import math
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from paper_trading.api import schemas as S
from paper_trading.storage.db import iso
from paper_trading.strategy import allocation
from quant import metrics as qmetrics

API = "/api/v1"


def _now(runtime):
    return runtime.clock.now()


def _f(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class Reader:
    """Queries over the application database (read side)."""

    def __init__(self, runtime):
        self.rt = runtime
        self.db = runtime.read_db

    def session(self):
        sid = self.rt.session_id()
        if sid is None:
            return None
        return self.db.one("SELECT * FROM sessions WHERE session_id = ?", (sid,))

    def app_state(self, sid):
        return self.db.one("SELECT * FROM app_state WHERE session_id = ?", (sid,)) if sid else None

    def last_cycle(self, sid):
        return self.db.one(
            "SELECT * FROM cycles WHERE session_id = ? AND kind != 'WARMUP' AND status = 'COMPLETED' ORDER BY stamp DESC LIMIT 1",
            (sid,),
        ) if sid else None

    def meta(self, decision=None):
        session = self.session()
        sid = session["session_id"] if session else None
        cycle = self.last_cycle(sid)
        state = self.app_state(sid)
        now = _now(self.rt)
        data_as_of = None
        freshness = None
        if cycle:
            close = pd.Timestamp(cycle["stamp"]) + pd.Timedelta(hours=1)
            data_as_of = iso(close)
            freshness = (now - close).total_seconds()
        return S.Meta(
            generated_at=iso(now), session_id=sid, snapshot_id=cycle["cycle_id"] if cycle else None,
            decision_id=(decision or {}).get("cycle_id") if decision else (cycle["cycle_id"] if cycle else None),
            decision_stamp=(decision or {}).get("stamp") if decision else (cycle["stamp"] if cycle else None),
            data_as_of=data_as_of, freshness_seconds=freshness,
            model_id=session["model_id"] if session else None, model_version=session["model_version"] if session else None,
            state=self.rt.state() if state is None else state["state"],
        )

    def capital(self, session):
        """Initial capital and the sleeves' capital today."""
        k0 = float(session["initial_capital"]) if session else float(self.rt.settings.initial_capital)
        w_a, w_b = self.rt.weights()
        return k0, k0 * w_a, k0 * w_b

    def daily_capital(self, session, days):
        """Sleeve capital (A, B) on each UTC day: the allocation can change from one day to the next."""
        k0 = float(session["initial_capital"]) if session else float(self.rt.settings.initial_capital)
        rows, default = self.rt.allocations(), self.rt.default_weights()
        weights = [allocation.in_force(rows, d, default) for d in days]
        return (np.array([k0 * w for w, _ in weights], dtype=float), np.array([k0 * w for _, w in weights], dtype=float))


def _cycle(row):
    if not row:
        return None
    duration = None
    timings = (json.loads(row["details_json"]) if row.get("details_json") else {}).get("timings")
    if timings:  # measured compute time (a replay clock does not move during a cycle)
        duration = round(float(sum(timings.values())), 3)
    elif row.get("started_at") and row.get("finished_at"):
        duration = (pd.Timestamp(row["finished_at"]) - pd.Timestamp(row["started_at"])).total_seconds()
    return S.CycleInfo(**{k: row.get(k) for k in S.CycleInfo.model_fields if k != "duration_seconds"}, duration_seconds=duration)


def build_app(runtime, manage_runtime=True):
    @asynccontextmanager
    async def lifespan(_app):
        if manage_runtime:
            runtime.start()
        try:
            yield
        finally:
            if manage_runtime:
                runtime.stop()

    app = FastAPI(
        lifespan=lifespan,
        title="Paper Trading TCN_L24 API",
        version="1.0.0",
        description="Live paper trading of the TCN_L24 cross-sectional strategy. Simulation only: no endpoint "
                    "places, routes or signs an order. All endpoints are read-only (GET) except PUT /api/v1/config/allocation, "
                    "the capital split between the TCN and TREND sleeves (effective from the next UTC day).",
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=runtime.settings.allowed_hosts)
    reader = Reader(runtime)
    router = APIRouter(prefix=API)

    @app.get("/health", tags=["system"])
    def health():
        return {"status": "ok", "time": iso(_now(runtime)), "state": runtime.state()}

    @app.get("/ready", tags=["system"])
    def ready():
        state = runtime.state()
        ok = state in ("READY", "RUNNING", "DEGRADED", "PAUSED")
        return JSONResponse({"ready": ok, "state": state, "reason": runtime.reason()}, status_code=200 if ok else 503)

    # ------------------------------------------------------------------ system
    @router.get("/system/status", response_model=S.Envelope[S.SystemStatus], tags=["system"])
    def system_status():
        session = reader.session()
        sid = session["session_id"] if session else None
        state = reader.app_state(sid)
        cycle = reader.last_cycle(sid)
        counts = reader.db.one(
            "SELECT SUM(status='COMPLETED' AND kind!='WARMUP') AS done, SUM(status='FAILED') AS failed,"
            " SUM(kind='CATCH_UP') AS catch_up FROM cycles WHERE session_id = ?", (sid,)) if sid else {}
        now = _now(runtime)
        heartbeat = state["heartbeat_at"] if state else None
        data = S.SystemStatus(
            state=runtime.state() if not state else (runtime.state() if runtime.live else state["state"]),
            reason=runtime.reason() if runtime.live else (state or {}).get("reason"),
            updated_at=(state or {}).get("updated_at"), heartbeat_at=heartbeat,
            heartbeat_age_seconds=(now - pd.Timestamp(heartbeat)).total_seconds() if heartbeat else None,
            next_cycle_at=(state or {}).get("next_cycle_at"), last_cycle=_cycle(cycle),
            cycles_completed=int((counts or {}).get("done") or 0), cycles_failed=int((counts or {}).get("failed") or 0),
            catch_up_cycles=int((counts or {}).get("catch_up") or 0), halted=bool((state or {}).get("halted")),
            session=S.SessionInfoOut(**{k: session[k] for k in S.SessionInfoOut.model_fields}) if session else None,
            schema_version=runtime.read_db.version(), clock=runtime.clock_kind(), scheduler_running=bool(runtime.live),
            datasets=_datasets(reader, sid),
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get("/system/cycles", response_model=S.Envelope[S.Page[S.CycleInfo]], tags=["system"])
    def cycles(limit: int = Query(48, ge=1, le=1000), offset: int = Query(0, ge=0), include_warmup: bool = False):
        session = reader.session()
        sid = session["session_id"] if session else None
        where = "WHERE session_id = ?" + ("" if include_warmup else " AND kind != 'WARMUP'")
        total = reader.db.one(f"SELECT COUNT(*) AS n FROM cycles {where}", (sid,))["n"] if sid else 0
        rows = reader.db.query(f"SELECT * FROM cycles {where} ORDER BY stamp DESC, started_at DESC LIMIT ? OFFSET ?",
                               (sid, limit, offset)) if sid else []
        return S.Envelope(meta=reader.meta(), data=S.Page(items=[_cycle(r) for r in rows], total=total, limit=limit, offset=offset))

    @router.get("/system/data-quality", response_model=S.Envelope[list[S.DatasetStatus]], tags=["system"])
    def data_quality(history: int = Query(0, ge=0, le=500, description="Also return this many past checks per dataset")):
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = _datasets(reader, sid, history)
        return S.Envelope(meta=reader.meta(), data=rows)

    @router.get("/system/events", response_model=S.Envelope[S.Page[S.EventOut]], tags=["system"])
    def events(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), level: str | None = None):
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = "WHERE (session_id = ? OR session_id IS NULL)", [sid]
        if level:
            where += " AND level = ?"
            params.append(level.upper())
        total = reader.db.one(f"SELECT COUNT(*) AS n FROM events {where}", tuple(params))["n"]
        rows = reader.db.query(f"SELECT * FROM events {where} ORDER BY event_id DESC LIMIT ? OFFSET ?", (*params, limit, offset))
        items = [S.EventOut(event_id=r["event_id"], at=r["at"], level=r["level"], kind=r["kind"], message=r["message"],
                            data=json.loads(r["data_json"]) if r["data_json"] else None) for r in rows]
        return S.Envelope(meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset))

    # ------------------------------------------------------------------ model
    @router.get("/model", response_model=S.Envelope[S.ModelInfo], tags=["model"])
    def model():
        return S.Envelope(meta=reader.meta(), data=runtime.model_info())

    # ------------------------------------------------------------------ ranking
    def latest_decision(sid):
        """The last completed cycle, with `stamp` replaced by the origin it finalized (cycle stamp - 1 h)."""
        cycle = reader.db.one(
            "SELECT * FROM cycles WHERE session_id = ? AND kind != 'WARMUP' AND status = 'COMPLETED' ORDER BY stamp DESC LIMIT 1",
            (sid,))
        if cycle is None:
            return None
        details = json.loads(cycle["details_json"]) if cycle.get("details_json") else {}
        return {**cycle, "stamp": details.get("decision_stamp") or cycle["stamp"]}

    @router.get("/ranking/latest", response_model=S.Envelope[S.Ranking], tags=["ranking"])
    def ranking_latest():
        session = reader.session()
        sid = session["session_id"] if session else None
        cycle = latest_decision(sid) if sid else None
        stamp = cycle["stamp"] if cycle else None  # the decision's origin: scores joined with its signals
        if stamp is None and sid:
            last = reader.db.one("SELECT MAX(stamp) AS s FROM predictions WHERE session_id = ?", (sid,))
            stamp = last["s"]
        rows = []
        if stamp:
            preds = reader.db.query(
                "SELECT p.symbol, p.score, p.rank_pct, p.return_168h_rank, s.persistent_rank, s.strength, s.eligible, s.selection, s.weight"
                " FROM predictions p LEFT JOIN signals s ON s.session_id = p.session_id AND s.stamp = p.stamp AND s.symbol = p.symbol"
                " WHERE p.session_id = ? AND p.stamp = ? ORDER BY p.score DESC, p.symbol", (sid, stamp))
            for i, r in enumerate(preds, start=1):
                w = _f(r["weight"])
                rows.append(S.RankingRow(
                    position=i, symbol=r["symbol"], score=r["score"], rank_pct=_f(r["rank_pct"]),
                    return_168h_rank=_f(r["return_168h_rank"]), persistent_rank=_f(r["persistent_rank"]), strength=_f(r["strength"]),
                    eligible=None if r["eligible"] is None else bool(r["eligible"]), selection=_f(r["selection"]), weight=w,
                    side=None if w is None or w == 0 else ("LONG" if w > 0 else "SHORT")))
        details = json.loads(cycle["details_json"]) if cycle and cycle.get("details_json") else {}
        data = S.Ranking(stamp=stamp, decided_at=cycle["finished_at"] if cycle else None, rows=rows,
                         universe_size=cycle["n_universe"] if cycle else None, ready=cycle["n_ready"] if cycle else None,
                         reason=details.get("decision_reason"))
        return S.Envelope(meta=reader.meta(cycle), data=data)

    @router.get("/ranking/history", response_model=S.Envelope[S.Page[S.RankingPoint]], tags=["ranking"])
    def ranking_history(symbol: str | None = None, start: str | None = Query(None, alias="from"), end: str | None = Query(None, alias="to"),
                        limit: int = Query(500, ge=1, le=5000), offset: int = Query(0, ge=0)):
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = ["p.session_id = ?"], [sid]
        if symbol:
            where.append("p.symbol = ?")
            params.append(symbol.upper())
        if start:
            where.append("p.stamp >= ?")
            params.append(iso(pd.Timestamp(start)))
        if end:
            where.append("p.stamp < ?")
            params.append(iso(pd.Timestamp(end)))
        clause = " AND ".join(where)
        total = reader.db.one(f"SELECT COUNT(*) AS n FROM predictions p WHERE {clause}", tuple(params))["n"]
        rows = reader.db.query(
            f"SELECT p.stamp, p.symbol, p.score, p.rank_pct, s.persistent_rank, s.weight FROM predictions p LEFT JOIN signals s"
            f" ON s.session_id = p.session_id AND s.stamp = p.stamp AND s.symbol = p.symbol WHERE {clause}"
            f" ORDER BY p.stamp DESC, p.score DESC LIMIT ? OFFSET ?", (*params, limit, offset))
        items = [S.RankingPoint(stamp=r["stamp"], symbol=r["symbol"], score=r["score"], rank_pct=_f(r["rank_pct"]),
                                persistent_rank=_f(r["persistent_rank"]), weight=_f(r["weight"])) for r in rows]
        return S.Envelope(meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset))

    @router.get("/universe", response_model=S.Envelope[S.Universe], tags=["ranking"])
    def universe():
        session = reader.session()
        sid = session["session_id"] if session else None
        last = reader.db.one("SELECT MAX(stamp) AS s FROM origins WHERE session_id = ?", (sid,)) if sid else None
        stamp = last["s"] if last else None
        rows = reader.db.query("SELECT symbol, reason, ready FROM origins WHERE session_id = ? AND stamp = ? ORDER BY symbol",
                               (sid, stamp)) if stamp else []
        reasons = {}
        for r in rows:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        data = S.Universe(stamp=stamp, day=stamp[:10] if stamp else None, members=len(rows),
                          ready=sum(1 for r in rows if r["ready"]),
                          rows=[S.UniverseRow(symbol=r["symbol"], reason=r["reason"], ready=bool(r["ready"])) for r in rows],
                          reasons=reasons)
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get("/signals/latest", response_model=S.Envelope[S.Signals], tags=["ranking"])
    def signals_latest():
        session = reader.session()
        sid = session["session_id"] if session else None
        cycle = latest_decision(sid) if sid else None
        stamp = cycle["stamp"] if cycle else None
        rows = reader.db.query("SELECT * FROM signals WHERE session_id = ? AND stamp = ? ORDER BY weight DESC, symbol",
                               (sid, stamp)) if stamp else []
        out = [S.SignalRow(symbol=r["symbol"], persistent_rank=_f(r["persistent_rank"]), strength=_f(r["strength"]),
                           eligible=None if r["eligible"] is None else bool(r["eligible"]), selection=_f(r["selection"]),
                           tcn_weight=_f(r["tcn_weight"]), momentum_weight=_f(r["momentum_weight"]), weight=_f(r["weight"])) for r in rows]
        weights = [r.weight for r in out if r.weight]
        details = json.loads(cycle["details_json"]) if cycle and cycle.get("details_json") else {}
        data = S.Signals(stamp=stamp, reason=details.get("decision_reason"), longs=sum(1 for w in weights if w > 0),
                         shorts=sum(1 for w in weights if w < 0), gross=float(sum(abs(w) for w in weights)), rows=out)
        return S.Envelope(meta=reader.meta(cycle), data=data)

    # ------------------------------------------------------------------ portfolio
    def positions_rows(sid, session):
        _, cap_a, cap_b = reader.capital(session)
        last = reader.db.one("SELECT MAX(stamp) AS s FROM ledger WHERE session_id = ?", (sid,))
        stamp = last["s"] if last else None
        out = []
        if stamp:
            prev = reader.db.one("SELECT MAX(stamp) AS s FROM ledger WHERE session_id = ? AND stamp < ?", (sid, stamp))
            prev_marks = {r["symbol"]: r for r in reader.db.query(
                "SELECT symbol, mark, quantity FROM positions WHERE session_id = ? AND stamp = ?", (sid, prev["s"]))} if prev and prev["s"] else {}
            for r in reader.db.query("SELECT * FROM positions WHERE session_id = ? AND stamp = ? ORDER BY ABS(notional) DESC",
                                     (sid, stamp)):
                if abs(r["notional"] or 0.0) <= 1e-12:
                    continue
                p = prev_marks.get(r["symbol"])
                upnl = None
                if p and p["mark"] and r["mark"]:
                    upnl = (r["mark"] - p["mark"]) * p["quantity"] * cap_a
                out.append(S.PositionRow(sleeve="A", symbol=r["symbol"], weight=r["notional"], notional_usdt=r["notional"] * cap_a,
                                         quantity=r["quantity"] * cap_a, mark=_f(r["mark"]), target_weight=_f(r["desired"]),
                                         tradable=bool(r["tradable"]), unrealized_pnl_usdt=_f(upnl)))
        day = reader.db.one("SELECT MAX(day) AS d FROM trend_positions WHERE session_id = ?", (sid,))
        if day and day["d"]:
            for r in reader.db.query("SELECT * FROM trend_positions WHERE session_id = ? AND day = ? AND weight != 0 ORDER BY weight DESC",
                                     (sid, day["d"])):
                out.append(S.PositionRow(sleeve="B", symbol=r["symbol"], weight=r["weight"], notional_usdt=r["weight"] * cap_b))
        return stamp, out

    @router.get("/portfolio", response_model=S.Envelope[S.PortfolioSummary], tags=["portfolio"])
    def portfolio():
        session = reader.session()
        sid = session["session_id"] if session else None
        k0, cap_a, cap_b = reader.capital(session)
        led = reader.db.one("SELECT * FROM ledger WHERE session_id = ? ORDER BY stamp DESC LIMIT 1", (sid,)) if sid else None
        eq = reader.db.one("SELECT cumulative, day FROM equity_daily WHERE session_id = ? AND final = 1 ORDER BY day DESC LIMIT 1",
                           (sid,)) if sid else None
        days = reader.db.one("SELECT COUNT(*) AS n FROM equity_daily WHERE session_id = ? AND final = 1", (sid,))["n"] if sid else 0
        cumulative = eq["cumulative"] if eq else 0.0
        today = None
        provisional = False
        if led:
            since = (pd.Timestamp(eq["day"]) + pd.Timedelta(days=1)) if eq else pd.Timestamp(session["start_hour"]).floor("D")
            part = reader.db.one("SELECT SUM(net_return) AS r, COUNT(*) AS n FROM ledger WHERE session_id = ? AND stamp >= ?",
                                 (sid, iso(since)))
            if part and part["n"]:
                today = float(part["r"] or 0.0)
                provisional = True
        w_a, _ = runtime.weights()
        equity_cum = cumulative + (w_a * today if today is not None else 0.0)
        trend = reader.db.query("SELECT weight FROM trend_positions WHERE session_id = ? AND day = (SELECT MAX(day) FROM trend_positions WHERE session_id = ?)",
                                (sid, sid)) if sid else []
        state = reader.app_state(sid)
        data = S.PortfolioSummary(
            as_of=iso(pd.Timestamp(led["stamp"]) + pd.Timedelta(hours=1)) if led else None,
            initial_capital=k0, equity_usdt=k0 * (1 + equity_cum), cumulative_return=equity_cum, final_days=days,
            provisional=provisional, sleeve_a_capital=cap_a, sleeve_b_capital=cap_b,
            sleeve_a_gross=_f(led["gross"]) if led else None, sleeve_a_net=_f(led["net"]) if led else None,
            sleeve_a_cash=_f(led["cash"]) if led else None, longs=led["longs"] if led else None, shorts=led["shorts"] if led else None,
            sleeve_b_gross=float(sum(r["weight"] for r in trend)) if trend else None,
            sleeve_b_positions=sum(1 for r in trend if r["weight"]), last_hour_return=_f(led["net_return"]) if led else None,
            today_sleeve_a_return=today, funding_complete_last_hour=bool(led["funding_complete"]) if led else None,
            halted=bool((state or {}).get("halted")),
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get("/portfolio/positions", response_model=S.Envelope[list[S.PositionRow]], tags=["portfolio"])
    def positions():
        session = reader.session()
        sid = session["session_id"] if session else None
        _, rows = positions_rows(sid, session) if sid else (None, [])
        return S.Envelope(meta=reader.meta(), data=rows)

    @router.get("/portfolio/target", response_model=S.Envelope[S.Target], tags=["portfolio"])
    def target():
        session = reader.session()
        sid = session["session_id"] if session else None
        _, cap_a, _ = reader.capital(session)
        last = reader.db.one("SELECT MAX(stamp) AS s FROM targets WHERE session_id = ?", (sid,)) if sid else None
        row_stamp = last["s"] if last else None
        current = {}
        lastled = reader.db.one("SELECT MAX(stamp) AS s FROM ledger WHERE session_id = ?", (sid,)) if sid else None
        if lastled and lastled["s"]:
            current = {r["symbol"]: r["notional"] for r in reader.db.query(
                "SELECT symbol, notional FROM positions WHERE session_id = ? AND stamp = ?", (sid, lastled["s"]))}
        rows = []
        if row_stamp:
            targets = {r["symbol"]: r["weight"] for r in reader.db.query(
                "SELECT symbol, weight FROM targets WHERE session_id = ? AND stamp = ?", (sid, row_stamp))}
            for symbol in sorted(set(targets) | {s for s, v in current.items() if abs(v) > 1e-12}):
                t, c = targets.get(symbol, 0.0), current.get(symbol, 0.0)
                rows.append(S.TargetRow(symbol=symbol, target_weight=t, current_weight=c, delta=t - c, target_usdt=t * cap_a))
            rows.sort(key=lambda r: -abs(r.target_weight))
        return S.Envelope(meta=reader.meta(), data=S.Target(row_stamp=row_stamp, rows=rows))

    @router.get("/portfolio/exposure", response_model=S.Envelope[S.Exposure], tags=["portfolio"])
    def exposure(hours: int = Query(24 * 14, ge=1, le=24 * 400)):
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = reader.db.query(
            "SELECT l.stamp, l.gross, l.net, l.longs, l.shorts, l.cash, l.tracking_error,"
            " (SELECT SUM(notional) FROM positions p WHERE p.session_id = l.session_id AND p.stamp = l.stamp AND p.notional > 0) AS long,"
            " (SELECT SUM(notional) FROM positions p WHERE p.session_id = l.session_id AND p.stamp = l.stamp AND p.notional < 0) AS short"
            " FROM ledger l WHERE l.session_id = ? ORDER BY l.stamp DESC LIMIT ?", (sid, hours)) if sid else []
        series = [S.ExposurePoint(stamp=r["stamp"], gross=r["gross"], net=r["net"], long=_f(r["long"]) or 0.0,
                                  short=_f(r["short"]) or 0.0, longs=r["longs"], shorts=r["shorts"], cash=r["cash"],
                                  tracking_error=_f(r["tracking_error"])) for r in reversed(rows)]
        _, by_symbol = positions_rows(sid, session) if sid else (None, [])
        return S.Envelope(meta=reader.meta(), data=S.Exposure(series=series, by_symbol=by_symbol))

    @router.get("/orders", response_model=S.Envelope[S.Page[S.OrderRow]], tags=["trading"])
    def orders(status: str | None = None, symbol: str | None = None, limit: int = Query(100, ge=1, le=1000),
               offset: int = Query(0, ge=0)):
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = ["session_id = ?"], [sid]
        if status:
            where.append("status = ?")
            params.append(status.upper())
        if symbol:
            where.append("symbol = ?")
            params.append(symbol.upper())
        clause = " AND ".join(where)
        total = reader.db.one(f"SELECT COUNT(*) AS n FROM orders WHERE {clause}", tuple(params))["n"]
        rows = reader.db.query(f"SELECT * FROM orders WHERE {clause} ORDER BY row_stamp DESC, ABS(requested_notional) DESC LIMIT ? OFFSET ?",
                               (*params, limit, offset))
        items = [S.OrderRow(**{k: r.get(k) for k in S.OrderRow.model_fields}) for r in rows]
        return S.Envelope(meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset))

    @router.get("/trades", response_model=S.Envelope[S.Page[S.TradeRow]], tags=["trading"])
    def trades(symbol: str | None = None, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = ["session_id = ?"], [sid]
        if symbol:
            where.append("symbol = ?")
            params.append(symbol.upper())
        clause = " AND ".join(where)
        total = reader.db.one(f"SELECT COUNT(*) AS n FROM trades WHERE {clause}", tuple(params))["n"]
        rows = reader.db.query(f"SELECT * FROM trades WHERE {clause} ORDER BY stamp DESC, ABS(notional) DESC LIMIT ? OFFSET ?",
                               (*params, limit, offset))
        items = [S.TradeRow(**{k: r.get(k) for k in S.TradeRow.model_fields}) for r in rows]
        return S.Envelope(meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset))

    # ------------------------------------------------------------------ performance
    def equity_rows(sid):
        return reader.db.query("SELECT * FROM equity_daily WHERE session_id = ? ORDER BY day", (sid,)) if sid else []

    @router.get("/performance", response_model=S.Envelope[S.Performance], tags=["performance"])
    def performance():
        session = reader.session()
        sid = session["session_id"] if session else None
        k0, cap_a, cap_b = reader.capital(session)
        eq = pd.DataFrame(equity_rows(sid))
        if len(eq):
            product, a = eq["product"].astype(float), eq.sleeve_a.astype(float)
            b = eq.loc[eq.b_available == 1, "sleeve_b"].astype(float)
        else:
            product = a = b = pd.Series(dtype=float)
        totals = reader.db.one(
            "SELECT SUM(cost) AS cost, SUM(funding) AS funding, SUM(traded) AS traded, COUNT(*) AS n,"
            " SUM(funding_complete) AS fc FROM ledger WHERE session_id = ?", (sid,)) if sid else {}
        sleeve_a, sleeve_b = qmetrics.summary_metrics(a, cap_a), qmetrics.summary_metrics(b, cap_b)
        if len(eq):  # P&L in USDT with the sleeve capital of each day (the allocation may have changed)
            ca, cb = reader.daily_capital(session, list(eq.day))
            sleeve_a["pnl"] = float(np.nansum(a.to_numpy() * ca))
            sleeve_b["pnl"] = float(np.nansum(eq.sleeve_b.astype(float).where(eq.b_available == 1).to_numpy() * cb))
            sleeve_a["equity"], sleeve_b["equity"] = cap_a + sleeve_a["pnl"], cap_b + sleeve_b["pnl"]
        by_day = reader.db.query("SELECT substr(stamp, 1, 10) AS day, SUM(cost) AS cost, SUM(funding) AS funding FROM ledger"
                                 " WHERE session_id = ? GROUP BY day ORDER BY day", (sid,)) if sid else []
        ca_cost = reader.daily_capital(session, [r["day"] for r in by_day])[0] if by_day else np.array([])
        data = S.Performance(
            product=S.Metrics(**qmetrics.summary_metrics(product, k0)), sleeve_a=S.Metrics(**sleeve_a),
            sleeve_b=S.Metrics(**sleeve_b),
            costs_usdt=float(sum((r["cost"] or 0.0) * c for r, c in zip(by_day, ca_cost))),
            funding_usdt=float(sum((r["funding"] or 0.0) * c for r, c in zip(by_day, ca_cost))),
            turnover=float((totals or {}).get("traded") or 0.0), hours=int((totals or {}).get("n") or 0),
            funding_complete_hours=int((totals or {}).get("fc") or 0),
            reference=runtime.reference_summary(),
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get("/performance/equity", response_model=S.Envelope[S.EquityCurve], tags=["performance"])
    def performance_equity():
        session = reader.session()
        sid = session["session_id"] if session else None
        k0, cap_a, _ = reader.capital(session)
        daily = [S.EquityPoint(day=r["day"], sleeve_a=r["sleeve_a"], sleeve_b=r["sleeve_b"] if r["b_available"] else None,
                               product=r["product"], cumulative=r["cumulative"], equity=r["equity"], drawdown=r["drawdown"],
                               final=bool(r["final"])) for r in equity_rows(sid)]
        led = reader.db.query("SELECT stamp, net_return FROM ledger WHERE session_id = ? ORDER BY stamp", (sid,)) if sid else []
        caps = reader.daily_capital(session, [r["stamp"] for r in led])[0] if led else []
        cum, pnl, hourly = 0.0, 0.0, []
        for r, c in zip(led, caps):
            cum += r["net_return"] or 0.0
            pnl += (r["net_return"] or 0.0) * c
            hourly.append(S.HourlyPoint(stamp=r["stamp"], net_return=r["net_return"] or 0.0, cumulative=cum,
                                        equity_sleeve_a=float(c + pnl)))
        return S.Envelope(meta=reader.meta(), data=S.EquityCurve(daily=daily, hourly_sleeve_a=hourly))

    @router.get("/performance/drawdown", response_model=S.Envelope[list[S.DrawdownPoint]], tags=["performance"])
    def performance_drawdown():
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = [S.DrawdownPoint(day=r["day"], drawdown=r["drawdown"], peak=r["peak"], cumulative=r["cumulative"])
                for r in equity_rows(sid)]
        return S.Envelope(meta=reader.meta(), data=rows)

    @router.get("/performance/costs", response_model=S.Envelope[S.Costs], tags=["performance"])
    def performance_costs():
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = reader.db.query(
            "SELECT substr(stamp, 1, 10) AS day, SUM(cost) AS cost, SUM(funding) AS funding, SUM(price) AS price, SUM(traded) AS traded,"
            " SUM(1 - funding_complete) AS unknown FROM ledger WHERE session_id = ? GROUP BY day ORDER BY day", (sid,)) if sid else []
        caps = reader.daily_capital(session, [r["day"] for r in rows])[0] if rows else []
        daily = [S.CostPoint(day=r["day"], cost_usdt=r["cost"] * c, funding_usdt=r["funding"] * c,
                             price_usdt=r["price"] * c, traded=r["traded"]) for r, c in zip(rows, caps)]
        return S.Envelope(meta=reader.meta(), data=S.Costs(
            total_cost_usdt=sum(d.cost_usdt for d in daily), total_funding_usdt=sum(d.funding_usdt for d in daily),
            total_price_usdt=sum(d.price_usdt for d in daily), unknown_funding_hours=int(sum(r["unknown"] or 0 for r in rows)),
            daily=daily))

    # ------------------------------------------------------------------ configuration
    def allocation_view():
        rows = runtime.allocations()
        default = runtime.default_weights()
        now = _now(runtime)
        today = now.floor("D")
        nxt = allocation.next_day(now)
        current = allocation.in_force(rows, today, default)
        upcoming = allocation.in_force(rows, nxt, default)
        session = reader.session()
        k0 = float(session["initial_capital"]) if session else float(runtime.settings.initial_capital)
        pending = None
        if any(r.effective_day >= iso(nxt) for r in rows) or upcoming != current:
            pending = S.AllocationSplit(tcn=upcoming[0], trend=upcoming[1], effective_day=iso(nxt))
        since = [r.effective_day for r in rows if r.effective_day <= iso(today)]
        return S.AllocationConfig(
            editable=runtime.allocation_editable(), initial_capital=k0,
            default=S.AllocationSplit(tcn=default[0], trend=default[1]),
            current=S.AllocationSplit(tcn=current[0], trend=current[1], effective_day=since[-1] if since else None),
            pending=pending, next_effective_day=iso(nxt),
            history=[S.AllocationChange(effective_day=r.effective_day, tcn=r.w_a, trend=r.w_b, set_at=r.set_at, source=r.source)
                     for r in rows],
        )

    @router.get("/config/allocation", response_model=S.Envelope[S.AllocationConfig], tags=["configuration"])
    def get_allocation():
        return S.Envelope(meta=reader.meta(), data=allocation_view())

    @router.put("/config/allocation", response_model=S.Envelope[S.AllocationConfig], tags=["configuration"],
                responses={409: {"description": "read-only database (replay, demo, archived session) or no session yet"},
                           422: {"description": "share outside [0, 1]"}})
    def put_allocation(update: S.AllocationUpdate = Body(...)):
        """Set the capital split between the TCN sleeve and the TREND sleeve from the next UTC day.

        `tcn_share` in [0, 1]; TREND gets the rest. Setting the split already in force cancels a
        pending change. Days already started keep their allocation.
        """
        try:
            runtime.set_allocation(update.tcn_share)
        except PermissionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return S.Envelope(meta=reader.meta(), data=allocation_view())

    app.include_router(router)
    return app


def _datasets(reader, sid, history=0):
    rows = reader.db.query(
        "SELECT * FROM data_quality WHERE check_id IN (SELECT MAX(check_id) FROM data_quality GROUP BY dataset) ORDER BY dataset")
    if history:
        rows = reader.db.query(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY dataset ORDER BY check_id DESC) AS rn FROM data_quality)"
            " WHERE rn <= ? ORDER BY dataset, check_id DESC", (history,))
    out = []
    for r in rows:
        d = json.loads(r["details_json"] or "{}")
        out.append(S.DatasetStatus(dataset=r["dataset"], status=r["status"], checked_at=r["checked_at"], symbols=r["symbols"],
                                   complete=d.get("complete"), missing=r["missing"], last_timestamp=r["last_timestamp"],
                                   expected_timestamp=r["expected_timestamp"], lag_seconds=_f(r["lag_seconds"]),
                                   added_rows=d.get("added_rows"), conflicts=d.get("conflicts"), errors=d.get("errors", []),
                                   missing_symbols=d.get("missing", [])))
    return out
