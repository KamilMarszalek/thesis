"""Capital allocation split configuration routes (TCN sleeve vs Trend sleeve)."""

from typing import Annotated

from fastapi import APIRouter, Body, HTTPException

from paper_trading.api import schemas as S
from paper_trading.api.queries import Reader
from paper_trading.runtime import Runtime
from paper_trading.storage.db import iso
from paper_trading.strategy import allocation


def build_router(runtime: Runtime, reader: Reader) -> APIRouter:
    router = APIRouter()

    def allocation_view() -> S.AllocationConfig:
        rows = runtime.allocations()
        default = runtime.default_weights()
        now = reader.now()
        today = now.floor("D")
        nxt = allocation.next_day(now)
        current = allocation.in_force(rows, today, default)
        upcoming = allocation.in_force(rows, nxt, default)
        session = reader.session()
        k0 = (
            float(session["initial_capital"])
            if session
            else float(runtime.settings.initial_capital)
        )
        pending = None
        if any(r.effective_day >= iso(nxt) for r in rows) or upcoming != current:
            pending = S.AllocationSplit(tcn=upcoming[0], trend=upcoming[1], effective_day=iso(nxt))
        since = [r.effective_day for r in rows if r.effective_day <= iso(today)]
        return S.AllocationConfig(
            editable=runtime.allocation_editable(),
            initial_capital=k0,
            default=S.AllocationSplit(tcn=default[0], trend=default[1]),
            current=S.AllocationSplit(
                tcn=current[0], trend=current[1], effective_day=since[-1] if since else None
            ),
            pending=pending,
            next_effective_day=iso(nxt),
            history=[
                S.AllocationChange(
                    effective_day=r.effective_day,
                    tcn=r.w_a,
                    trend=r.w_b,
                    set_at=r.set_at,
                    source=r.source,
                )
                for r in rows
            ],
        )

    @router.get(
        "/config/allocation", response_model=S.Envelope[S.AllocationConfig], tags=["configuration"]
    )
    def get_allocation() -> S.Envelope[S.AllocationConfig]:
        return S.Envelope(meta=reader.meta(), data=allocation_view())

    @router.put(
        "/config/allocation",
        response_model=S.Envelope[S.AllocationConfig],
        tags=["configuration"],
        responses={
            409: {
                "description": "read-only database (replay, demo, archived session) or no session yet"
            },
            422: {"description": "share outside [0, 1]"},
        },
    )
    def put_allocation(
        update: Annotated[S.AllocationUpdate, Body()],
    ) -> S.Envelope[S.AllocationConfig]:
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

    return router
