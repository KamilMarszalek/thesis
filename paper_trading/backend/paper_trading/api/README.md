# `paper_trading/api/` — FastAPI REST Layer

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [backend](../../README.md) / [paper_trading](../README.md) / **api**

HTTP API layer serving session state from SQLite to the React dashboard. All endpoints are read-only except for scheduling next-day capital allocation split updates under `/api/v1/config/allocation`.

## Modules & Subpackages

| Path | Responsibility |
|---|---|
| [`app.py`](app.py) | FastAPI app factory, CORS/middleware setup, runtime lifespan wiring, `/health` probes, and router mounting. |
| [`schemas.py`](schemas.py) | Pydantic response/request models defining the OpenAPI contract exported to [`frontend/openapi.json`](../../../frontend/openapi.json). |
| [`queries.py`](queries.py) | Shared SQLite read helpers and row formatters reused across routers. |
| [`routers/`](routers/) | Five domain routers mounted under `/api/v1`: [`system.py`](routers/system.py) (monitoring, cycles, data quality, model metadata), [`ranking.py`](routers/ranking.py) (asset scores, history, universe), [`portfolio.py`](routers/portfolio.py) (positions, targets, exposure, orders, trades), [`performance.py`](routers/performance.py) (equity, drawdown, costs, summary metrics), and [`config.py`](routers/config.py) (capital allocation split). |

## OpenAPI Contract Sync

After modifying `schemas.py` or router signatures, regenerate the schema and TypeScript client types:

```powershell
cd paper_trading\backend
uv run python -m paper_trading openapi --out ..\frontend\openapi.json
cd ..\frontend
npm run gen:api
```

## See Also

- API tests: [`../../tests/test_api.py`](../../tests/test_api.py)
- Frontend API client: [`../../../frontend/src/api/client.ts`](../../../frontend/src/api/client.ts)
