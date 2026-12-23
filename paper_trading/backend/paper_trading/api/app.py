"""FastAPI application factory: middleware, health probes, and domain router wiring.

Every endpoint is read-only (GET) except `PUT /api/v1/config/allocation` (TCN/TREND capital
split, effective from the next UTC day). No endpoint places orders or accepts exchange credentials.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from paper_trading.api.queries import Reader
from paper_trading.api.routers import config, performance, portfolio, ranking, system
from paper_trading.runtime import Runtime
from paper_trading.storage.db import iso

API = "/api/v1"


def build_app(runtime: Runtime, manage_runtime: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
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
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"]
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=runtime.settings.allowed_hosts)
    reader = Reader(runtime)

    @app.get("/health", response_model=None, tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "time": iso(reader.now()), "state": runtime.state()}

    @app.get("/ready", tags=["system"])
    def ready() -> JSONResponse:
        state = runtime.state()
        ok = state in ("READY", "RUNNING", "DEGRADED", "PAUSED")
        return JSONResponse(
            {"ready": ok, "state": state, "reason": runtime.reason()},
            status_code=200 if ok else 503,
        )

    api = APIRouter(prefix=API)
    for module in (system, ranking, portfolio, performance, config):
        api.include_router(module.build_router(runtime, reader))
    app.include_router(api)
    return app
