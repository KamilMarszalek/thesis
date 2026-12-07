"""System monitoring, cycle history, data quality, event log, and model metadata routes."""

import json

import pandas as pd
from fastapi import APIRouter, Query

from paper_trading.api import schemas as S
from paper_trading.api.queries import cycle_info


def build_router(runtime, reader):
    router = APIRouter()

    @router.get("/system/status", response_model=S.Envelope[S.SystemStatus], tags=["system"])
    def system_status():
        session = reader.session()
        sid = session["session_id"] if session else None
        state = reader.app_state(sid)
        cycle = reader.last_cycle(sid)
        counts = (
            reader.db.one(
                "SELECT SUM(status='COMPLETED' AND kind!='WARMUP') AS done, SUM(status='FAILED') AS failed,"
                " SUM(kind='CATCH_UP') AS catch_up FROM cycles WHERE session_id = ?",
                (sid,),
            )
            if sid
            else {}
        )
        now = reader.now()
        heartbeat = state["heartbeat_at"] if state else None
        data = S.SystemStatus(
            state=runtime.state()
            if not state
            else (runtime.state() if runtime.live else state["state"]),
            reason=runtime.reason() if runtime.live else (state or {}).get("reason"),
            updated_at=(state or {}).get("updated_at"),
            heartbeat_at=heartbeat,
            heartbeat_age_seconds=(now - pd.Timestamp(heartbeat)).total_seconds()
            if heartbeat
            else None,
            next_cycle_at=(state or {}).get("next_cycle_at"),
            last_cycle=cycle_info(cycle),
            cycles_completed=int((counts or {}).get("done") or 0),
            cycles_failed=int((counts or {}).get("failed") or 0),
            catch_up_cycles=int((counts or {}).get("catch_up") or 0),
            halted=bool((state or {}).get("halted")),
            session=S.SessionInfoOut(**{k: session[k] for k in S.SessionInfoOut.model_fields})
            if session
            else None,
            schema_version=runtime.read_db.version(),
            clock=runtime.clock_kind(),
            scheduler_running=bool(runtime.live),
            datasets=reader.datasets(),
        )
        return S.Envelope(meta=reader.meta(), data=data)

    @router.get("/system/cycles", response_model=S.Envelope[S.Page[S.CycleInfo]], tags=["system"])
    def cycles(
        limit: int = Query(48, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        include_warmup: bool = False,
    ):
        session = reader.session()
        sid = session["session_id"] if session else None
        where = "WHERE session_id = ?" + ("" if include_warmup else " AND kind != 'WARMUP'")
        total = (
            reader.db.one(f"SELECT COUNT(*) AS n FROM cycles {where}", (sid,))["n"] if sid else 0
        )
        rows = (
            reader.db.query(
                f"SELECT * FROM cycles {where} ORDER BY stamp DESC, started_at DESC LIMIT ? OFFSET ?",
                (sid, limit, offset),
            )
            if sid
            else []
        )
        return S.Envelope(
            meta=reader.meta(),
            data=S.Page(
                items=[cycle_info(r) for r in rows], total=total, limit=limit, offset=offset
            ),
        )

    @router.get(
        "/system/data-quality", response_model=S.Envelope[list[S.DatasetStatus]], tags=["system"]
    )
    def data_quality(
        history: int = Query(
            0, ge=0, le=500, description="Also return this many past checks per dataset"
        ),
    ):
        return S.Envelope(meta=reader.meta(), data=reader.datasets(history))

    @router.get("/system/events", response_model=S.Envelope[S.Page[S.EventOut]], tags=["system"])
    def events(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        level: str | None = None,
    ):
        session = reader.session()
        sid = session["session_id"] if session else None
        where, params = "WHERE (session_id = ? OR session_id IS NULL)", [sid]
        if level:
            where += " AND level = ?"
            params.append(level.upper())
        total = reader.db.one(f"SELECT COUNT(*) AS n FROM events {where}", tuple(params))["n"]
        rows = reader.db.query(
            f"SELECT * FROM events {where} ORDER BY event_id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        items = [
            S.EventOut(
                event_id=r["event_id"],
                at=r["at"],
                level=r["level"],
                kind=r["kind"],
                message=r["message"],
                data=json.loads(r["data_json"]) if r["data_json"] else None,
            )
            for r in rows
        ]
        return S.Envelope(
            meta=reader.meta(), data=S.Page(items=items, total=total, limit=limit, offset=offset)
        )

    @router.get("/model", response_model=S.Envelope[S.ModelInfo], tags=["model"])
    def model():
        return S.Envelope(meta=reader.meta(), data=runtime.model_info())

    return router
