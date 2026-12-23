"""Asset ranking, score history, active universe, and latest signal routes."""

import json

import pandas as pd
from fastapi import APIRouter, Query

from paper_trading.api import schemas as S
from paper_trading.api.queries import Reader, finite
from paper_trading.runtime import Runtime
from paper_trading.storage.db import iso


def build_router(runtime: Runtime, reader: Reader) -> APIRouter:
    router = APIRouter()

    @router.get("/ranking/latest", response_model=S.Envelope[S.Ranking], tags=["ranking"])
    def ranking_latest() -> S.Envelope[S.Ranking]:
        session = reader.session()
        sid = session["session_id"] if session else None
        cycle = reader.latest_decision(sid) if sid else None
        stamp = cycle["stamp"] if cycle else None
        if stamp is None and sid:
            last = reader.db.one(
                "SELECT MAX(stamp) AS s FROM predictions WHERE session_id = ?", (sid,)
            )
            stamp = last["s"] if last else None
        rows = []
        if stamp:
            preds = reader.db.query(
                "SELECT p.symbol, p.score, p.rank_pct, p.return_168h_rank, s.persistent_rank, s.strength,"
                " s.eligible, s.selection, s.weight"
                " FROM predictions p LEFT JOIN signals s"
                " ON s.session_id = p.session_id AND s.stamp = p.stamp AND s.symbol = p.symbol"
                " WHERE p.session_id = ? AND p.stamp = ? ORDER BY p.score DESC, p.symbol",
                (sid, stamp),
            )
            for i, r in enumerate(preds, start=1):
                w = finite(r["weight"])
                rows.append(
                    S.RankingRow(
                        position=i,
                        symbol=r["symbol"],
                        score=r["score"],
                        rank_pct=finite(r["rank_pct"]),
                        return_168h_rank=finite(r["return_168h_rank"]),
                        persistent_rank=finite(r["persistent_rank"]),
                        strength=finite(r["strength"]),
                        eligible=None if r["eligible"] is None else bool(r["eligible"]),
                        selection=finite(r["selection"]),
                        weight=w,
                        side=None if w is None or w == 0 else ("LONG" if w > 0 else "SHORT"),
                    )
                )
        details = json.loads(cycle["details_json"]) if cycle and cycle.get("details_json") else {}
        data = S.Ranking(
            stamp=stamp,
            decided_at=cycle["finished_at"] if cycle else None,
            rows=rows,
            universe_size=cycle["n_universe"] if cycle else None,
            ready=cycle["n_ready"] if cycle else None,
            reason=details.get("decision_reason"),
        )
        return S.Envelope(meta=reader.meta(cycle), data=data)

    @router.get(
        "/ranking/history", response_model=S.Envelope[S.Page[S.RankingPoint]], tags=["ranking"]
    )
    def ranking_history(
        symbol: str | None = None,
        start: str | None = Query(None, alias="from"),
        end: str | None = Query(None, alias="to"),
        limit: int = Query(500, ge=1, le=5000),
        offset: int = Query(0, ge=0),
    ) -> S.Envelope[S.Page[S.RankingPoint]]:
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
        total = reader.db.count(f"SELECT COUNT(*) FROM predictions p WHERE {clause}", tuple(params))
        rows = reader.db.query(
            f"SELECT p.stamp, p.symbol, p.score, p.rank_pct, s.persistent_rank, s.weight"
            f" FROM predictions p LEFT JOIN signals s"
            f" ON s.session_id = p.session_id AND s.stamp = p.stamp AND s.symbol = p.symbol"
            f" WHERE {clause} ORDER BY p.stamp DESC, p.score DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        items = [
            S.RankingPoint(
                stamp=r["stamp"],
                symbol=r["symbol"],
                score=r["score"],
                rank_pct=finite(r["rank_pct"]),
                persistent_rank=finite(r["persistent_rank"]),
                weight=finite(r["weight"]),
            )
            for r in rows
        ]
        return S.Envelope(
            meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset)
        )

    @router.get("/universe", response_model=S.Envelope[S.Universe], tags=["ranking"])
    def universe() -> S.Envelope[S.Universe]:
        session = reader.session()
        sid = session["session_id"] if session else None
        last = (
            reader.db.one("SELECT MAX(stamp) AS s FROM origins WHERE session_id = ?", (sid,))
            if sid
            else None
        )
        stamp = last["s"] if last else None
        rows = (
            reader.db.query(
                "SELECT symbol, reason, ready FROM origins WHERE session_id = ? AND stamp = ? ORDER BY symbol",
                (sid, stamp),
            )
            if stamp
            else []
        )
        reasons = {}
        for r in rows:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        data = S.Universe(
            stamp=stamp,
            day=stamp[:10] if stamp else None,
            members=len(rows),
            ready=sum(1 for r in rows if r["ready"]),
            rows=[
                S.UniverseRow(symbol=r["symbol"], reason=r["reason"], ready=bool(r["ready"]))
                for r in rows
            ],
            reasons=reasons,
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get("/signals/latest", response_model=S.Envelope[S.Signals], tags=["ranking"])
    def signals_latest() -> S.Envelope[S.Signals]:
        session = reader.session()
        sid = session["session_id"] if session else None
        cycle = reader.latest_decision(sid) if sid else None
        stamp = cycle["stamp"] if cycle else None
        rows = (
            reader.db.query(
                "SELECT * FROM signals WHERE session_id = ? AND stamp = ? ORDER BY weight DESC, symbol",
                (sid, stamp),
            )
            if stamp
            else []
        )
        out = [
            S.SignalRow(
                symbol=r["symbol"],
                persistent_rank=finite(r["persistent_rank"]),
                strength=finite(r["strength"]),
                eligible=None if r["eligible"] is None else bool(r["eligible"]),
                selection=finite(r["selection"]),
                tcn_weight=finite(r["tcn_weight"]),
                momentum_weight=finite(r["momentum_weight"]),
                weight=finite(r["weight"]),
            )
            for r in rows
        ]
        weights = [r.weight for r in out if r.weight]
        details = json.loads(cycle["details_json"]) if cycle and cycle.get("details_json") else {}
        data = S.Signals(
            stamp=stamp,
            reason=details.get("decision_reason"),
            longs=sum(1 for w in weights if w > 0),
            shorts=sum(1 for w in weights if w < 0),
            gross=float(sum(abs(w) for w in weights)),
            rows=out,
        )
        return S.Envelope(meta=reader.meta(cycle), data=data)

    return router
