"""Portfolio summary, positions, next-hour target, exposure, orders, and trades routes."""

import pandas as pd
from fastapi import APIRouter, Query

from paper_trading.api import schemas as S
from paper_trading.api.queries import Reader, finite
from paper_trading.runtime import Runtime
from paper_trading.states import OrderStatus
from paper_trading.storage.db import iso


def build_router(runtime: Runtime, reader: Reader) -> APIRouter:
    router = APIRouter()

    @router.get("/portfolio", response_model=S.Envelope[S.PortfolioSummary], tags=["portfolio"])
    def portfolio() -> S.Envelope[S.PortfolioSummary]:
        session = reader.session()
        sid = session["session_id"] if session else None
        k0, cap_a, cap_b = reader.capital(session)
        led = (
            reader.db.one(
                "SELECT * FROM ledger WHERE session_id = ? ORDER BY stamp DESC LIMIT 1", (sid,)
            )
            if sid
            else None
        )
        eq = (
            reader.db.one(
                "SELECT cumulative, day FROM equity_daily WHERE session_id = ? AND final = 1"
                " ORDER BY day DESC LIMIT 1",
                (sid,),
            )
            if sid
            else None
        )
        days = (
            reader.db.count(
                "SELECT COUNT(*) FROM equity_daily WHERE session_id = ? AND final = 1", (sid,)
            )
            if sid
            else 0
        )
        cumulative = eq["cumulative"] if eq else 0.0
        today = None
        provisional = False
        if session and led:
            since = (
                (pd.Timestamp(eq["day"]) + pd.Timedelta(days=1))
                if eq
                else pd.Timestamp(session["start_hour"]).floor("D")
            )
            part = reader.db.one(
                "SELECT SUM(net_return) AS r, COUNT(*) AS n FROM ledger WHERE session_id = ? AND stamp >= ?",
                (sid, iso(since)),
            )
            if part and part["n"]:
                today = float(part["r"] or 0.0)
                provisional = True
        w_a, _ = runtime.weights()
        equity_cum = cumulative + (w_a * today if today is not None else 0.0)
        trend = (
            reader.db.query(
                "SELECT weight FROM trend_positions WHERE session_id = ?"
                " AND day = (SELECT MAX(day) FROM trend_positions WHERE session_id = ?)",
                (sid, sid),
            )
            if sid
            else []
        )
        state = reader.app_state(sid)
        data = S.PortfolioSummary(
            as_of=iso(pd.Timestamp(led["stamp"]) + pd.Timedelta(hours=1)) if led else None,
            initial_capital=k0,
            equity_usdt=k0 * (1 + equity_cum),
            cumulative_return=equity_cum,
            final_days=days,
            provisional=provisional,
            sleeve_a_capital=cap_a,
            sleeve_b_capital=cap_b,
            sleeve_a_gross=finite(led["gross"]) if led else None,
            sleeve_a_net=finite(led["net"]) if led else None,
            sleeve_a_cash=finite(led["cash"]) if led else None,
            longs=led["longs"] if led else None,
            shorts=led["shorts"] if led else None,
            sleeve_b_gross=float(sum(r["weight"] for r in trend)) if trend else None,
            sleeve_b_positions=sum(1 for r in trend if r["weight"]),
            last_hour_return=finite(led["net_return"]) if led else None,
            today_sleeve_a_return=today,
            funding_complete_last_hour=bool(led["funding_complete"]) if led else None,
            halted=bool((state or {}).get("halted")),
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get(
        "/portfolio/positions", response_model=S.Envelope[list[S.PositionRow]], tags=["portfolio"]
    )
    def positions() -> S.Envelope[list[S.PositionRow]]:
        session = reader.session()
        sid = session["session_id"] if session else None
        _, rows = reader.positions_rows(sid, session) if sid else (None, [])
        return S.Envelope(meta=reader.meta(), data=rows)

    @router.get("/portfolio/target", response_model=S.Envelope[S.Target], tags=["portfolio"])
    def target() -> S.Envelope[S.Target]:
        session = reader.session()
        sid = session["session_id"] if session else None
        _, cap_a, _ = reader.capital(session)
        last = (
            reader.db.one("SELECT MAX(stamp) AS s FROM targets WHERE session_id = ?", (sid,))
            if sid
            else None
        )
        row_stamp = last["s"] if last else None
        current = {}
        lastled = (
            reader.db.one("SELECT MAX(stamp) AS s FROM ledger WHERE session_id = ?", (sid,))
            if sid
            else None
        )
        if lastled and lastled["s"]:
            current = {
                r["symbol"]: r["notional"]
                for r in reader.db.query(
                    "SELECT symbol, notional FROM positions WHERE session_id = ? AND stamp = ?",
                    (sid, lastled["s"]),
                )
            }
        rows = []
        if row_stamp:
            targets = {
                r["symbol"]: r["weight"]
                for r in reader.db.query(
                    "SELECT symbol, weight FROM targets WHERE session_id = ? AND stamp = ?",
                    (sid, row_stamp),
                )
            }
            for symbol in sorted(set(targets) | {s for s, v in current.items() if abs(v) > 1e-12}):
                t, c = targets.get(symbol, 0.0), current.get(symbol, 0.0)
                rows.append(
                    S.TargetRow(
                        symbol=symbol,
                        target_weight=t,
                        current_weight=c,
                        delta=t - c,
                        target_usdt=t * cap_a,
                    )
                )
            rows.sort(key=lambda r: -abs(r.target_weight))
        return S.Envelope(meta=reader.meta(), data=S.Target(row_stamp=row_stamp, rows=rows))

    @router.get("/portfolio/exposure", response_model=S.Envelope[S.Exposure], tags=["portfolio"])
    def exposure(hours: int = Query(24 * 14, ge=1, le=24 * 400)) -> S.Envelope[S.Exposure]:
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = (
            reader.db.query(
                "SELECT l.stamp, l.gross, l.net, l.longs, l.shorts, l.cash, l.tracking_error,"
                " (SELECT SUM(notional) FROM positions p WHERE p.session_id = l.session_id"
                "  AND p.stamp = l.stamp AND p.notional > 0) AS long,"
                " (SELECT SUM(notional) FROM positions p WHERE p.session_id = l.session_id"
                "  AND p.stamp = l.stamp AND p.notional < 0) AS short"
                " FROM ledger l WHERE l.session_id = ? ORDER BY l.stamp DESC LIMIT ?",
                (sid, hours),
            )
            if sid
            else []
        )
        series = [
            S.ExposurePoint(
                stamp=r["stamp"],
                gross=r["gross"],
                net=r["net"],
                long=finite(r["long"]) or 0.0,
                short=finite(r["short"]) or 0.0,
                longs=r["longs"],
                shorts=r["shorts"],
                cash=r["cash"],
                tracking_error=finite(r["tracking_error"]),
            )
            for r in reversed(rows)
        ]
        _, by_symbol = reader.positions_rows(sid, session) if sid else (None, [])
        return S.Envelope(meta=reader.meta(), data=S.Exposure(series=series, by_symbol=by_symbol))

    @router.get("/orders", response_model=S.Envelope[S.Page[S.OrderRow]], tags=["trading"])
    def orders(
        status: OrderStatus | None = None,
        symbol: str | None = None,
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> S.Envelope[S.Page[S.OrderRow]]:
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = ["session_id = ?"], [sid]
        if status:
            where.append("status = ?")
            params.append(status)
        if symbol:
            where.append("symbol = ?")
            params.append(symbol.upper())
        clause = " AND ".join(where)
        total = reader.db.count(f"SELECT COUNT(*) FROM orders WHERE {clause}", tuple(params))
        rows = reader.db.query(
            f"SELECT * FROM orders WHERE {clause}"
            f" ORDER BY row_stamp DESC, ABS(requested_notional) DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        items = [
            S.OrderRow.model_validate({k: r.get(k) for k in S.OrderRow.model_fields}) for r in rows
        ]
        return S.Envelope(
            meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset)
        )

    @router.get("/trades", response_model=S.Envelope[S.Page[S.TradeRow]], tags=["trading"])
    def trades(
        symbol: str | None = None,
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> S.Envelope[S.Page[S.TradeRow]]:
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = ["session_id = ?"], [sid]
        if symbol:
            where.append("symbol = ?")
            params.append(symbol.upper())
        clause = " AND ".join(where)
        total = reader.db.count(f"SELECT COUNT(*) FROM trades WHERE {clause}", tuple(params))
        rows = reader.db.query(
            f"SELECT * FROM trades WHERE {clause} ORDER BY stamp DESC, ABS(notional) DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        items = [
            S.TradeRow.model_validate({k: r.get(k) for k in S.TradeRow.model_fields}) for r in rows
        ]
        return S.Envelope(
            meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset)
        )

    return router
