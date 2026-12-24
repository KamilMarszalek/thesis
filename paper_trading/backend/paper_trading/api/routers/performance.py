"""Performance summary, equity curves, drawdown series, and cost breakdown routes."""

import numpy as np
import pandas as pd
from fastapi import APIRouter

from paper_trading.api import schemas as S
from paper_trading.api.queries import Reader
from paper_trading.runtime import Runtime
from quant import metrics as qmetrics


def build_router(runtime: Runtime, reader: Reader) -> APIRouter:
    router = APIRouter()

    @router.get("/performance", response_model=S.Envelope[S.Performance], tags=["performance"])
    def performance() -> S.Envelope[S.Performance]:
        session = reader.session()
        sid = session["session_id"] if session else None
        k0, cap_a, cap_b = reader.capital(session)
        eq = pd.DataFrame(reader.equity_rows(sid))
        if len(eq):
            product, a = eq["product"].astype(float), eq.sleeve_a.astype(float)
            b = eq.loc[eq.b_available == 1, "sleeve_b"].astype(float)
        else:
            product = a = b = pd.Series(dtype=float)
        totals = (
            reader.db.one(
                "SELECT SUM(cost) AS cost, SUM(funding) AS funding, SUM(traded) AS traded, COUNT(*) AS n,"
                " SUM(funding_complete) AS fc FROM ledger WHERE session_id = ?",
                (sid,),
            )
            if sid
            else {}
        )
        sleeve_a = qmetrics.summary_metrics(a, cap_a)
        sleeve_b = qmetrics.summary_metrics(b, cap_b)
        if len(eq):  # P&L in USDT with each day's active sleeve capital
            ca, cb = reader.daily_capital(session, list(eq.day))
            sleeve_a["pnl"] = float(np.nansum(a.to_numpy() * ca))
            sleeve_b["pnl"] = float(
                np.nansum(eq.sleeve_b.astype(float).where(eq.b_available == 1).to_numpy() * cb)
            )
            sleeve_a["equity"] = cap_a + sleeve_a["pnl"]
            sleeve_b["equity"] = cap_b + sleeve_b["pnl"]
        by_day = (
            reader.db.query(
                "SELECT substr(stamp, 1, 10) AS day, SUM(cost) AS cost, SUM(funding) AS funding"
                " FROM ledger WHERE session_id = ? GROUP BY day ORDER BY day",
                (sid,),
            )
            if sid
            else []
        )
        ca_cost = (
            reader.daily_capital(session, [r["day"] for r in by_day])[0] if by_day else np.array([])
        )
        data = S.Performance(
            product=S.Metrics(**qmetrics.summary_metrics(product, k0)),
            sleeve_a=S.Metrics(**sleeve_a),
            sleeve_b=S.Metrics(**sleeve_b),
            costs_usdt=float(
                sum((r["cost"] or 0.0) * c for r, c in zip(by_day, ca_cost, strict=True))
            ),
            funding_usdt=float(
                sum((r["funding"] or 0.0) * c for r, c in zip(by_day, ca_cost, strict=True))
            ),
            turnover=float((totals or {}).get("traded") or 0.0),
            hours=int((totals or {}).get("n") or 0),
            funding_complete_hours=int((totals or {}).get("fc") or 0),
            reference=runtime.reference_performance,
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get(
        "/performance/equity", response_model=S.Envelope[S.EquityCurve], tags=["performance"]
    )
    def performance_equity() -> S.Envelope[S.EquityCurve]:
        session = reader.session()
        sid = session["session_id"] if session else None
        daily = [
            S.EquityPoint(
                day=r["day"],
                sleeve_a=r["sleeve_a"],
                sleeve_b=r["sleeve_b"] if r["b_available"] else None,
                product=r["product"],
                cumulative=r["cumulative"],
                equity=r["equity"],
                drawdown=r["drawdown"],
                final=bool(r["final"]),
            )
            for r in reader.equity_rows(sid)
        ]
        led = (
            reader.db.query(
                "SELECT stamp, net_return FROM ledger WHERE session_id = ? ORDER BY stamp", (sid,)
            )
            if sid
            else []
        )
        caps = reader.daily_capital(session, [r["stamp"] for r in led])[0] if led else []
        cum, pnl, hourly = 0.0, 0.0, []
        for r, c in zip(led, caps, strict=True):
            cum += r["net_return"] or 0.0
            pnl += (r["net_return"] or 0.0) * c
            hourly.append(
                S.HourlyPoint(
                    stamp=r["stamp"],
                    net_return=r["net_return"] or 0.0,
                    cumulative=cum,
                    equity_sleeve_a=float(c + pnl),
                )
            )
        return S.Envelope(
            meta=reader.meta(), data=S.EquityCurve(daily=daily, hourly_sleeve_a=hourly)
        )

    @router.get(
        "/performance/drawdown",
        response_model=S.Envelope[list[S.DrawdownPoint]],
        tags=["performance"],
    )
    def performance_drawdown() -> S.Envelope[list[S.DrawdownPoint]]:
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = [
            S.DrawdownPoint(
                day=r["day"], drawdown=r["drawdown"], peak=r["peak"], cumulative=r["cumulative"]
            )
            for r in reader.equity_rows(sid)
        ]
        return S.Envelope(meta=reader.meta(), data=rows)

    @router.get("/performance/costs", response_model=S.Envelope[S.Costs], tags=["performance"])
    def performance_costs() -> S.Envelope[S.Costs]:
        session = reader.session()
        sid = session["session_id"] if session else None
        rows = (
            reader.db.query(
                "SELECT substr(stamp, 1, 10) AS day, SUM(cost) AS cost, SUM(funding) AS funding,"
                " SUM(price) AS price, SUM(traded) AS traded, SUM(1 - funding_complete) AS unknown"
                " FROM ledger WHERE session_id = ? GROUP BY day ORDER BY day",
                (sid,),
            )
            if sid
            else []
        )
        caps = reader.daily_capital(session, [r["day"] for r in rows])[0] if rows else []
        daily = [
            S.CostPoint(
                day=r["day"],
                cost_usdt=r["cost"] * c,
                funding_usdt=r["funding"] * c,
                price_usdt=r["price"] * c,
                traded=r["traded"],
            )
            for r, c in zip(rows, caps, strict=True)
        ]
        return S.Envelope(
            meta=reader.meta(),
            data=S.Costs(
                total_cost_usdt=sum(d.cost_usdt for d in daily),
                total_funding_usdt=sum(d.funding_usdt for d in daily),
                total_price_usdt=sum(d.price_usdt for d in daily),
                unknown_funding_hours=int(sum(r["unknown"] or 0 for r in rows)),
                daily=daily,
            ),
        )

    return router
