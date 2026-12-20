# `paper_trading/` — Paper Trading Application

> [Root](../README.md) / **paper_trading**

Live and historical-replay paper trading application for the `TCN_L24` cross-sectional cryptocurrency strategy on public Binance data. All quantitative calculations are delegated to [`quant/`](../quant/README.md). The application submits no exchange orders and accepts no API credentials; it operates on continuous portfolio weights against fixed reference capital and does not enforce exchange minimum order notionals (`minNotional`) or lot-size step rules.

## Components

| Directory / File | Purpose |
|---|---|
| [`backend/`](backend/README.md) | Python FastAPI service, hourly scheduler, SQLite session store, Binance REST client, and CLI (`serve`, `replay`, `verify-model`, `shared-code`, `openapi`, `parity`, `live-check`). |
| [`frontend/`](frontend/README.md) | React + TypeScript + Vite + ECharts web dashboard (7 views, OpenAPI-generated types, Nginx container). |
| [`model_packages/`](model_packages/README.md) | Frozen, SHA-256-verified model packages with the deterministic `v2.1.0` fit as the default. |
| [`docker-compose.yml`](docker-compose.yml) | Two-service local stack (`api` on `:8000`, `web` on `:8080`, read-only archive mount via `PT_DATA_ROOT`). |

## Running

### Docker Compose

```powershell
cd paper_trading
docker compose up --build
```

Dashboard: <http://127.0.0.1:8080>, OpenAPI docs: <http://127.0.0.1:8000/docs> (override host ports with `PT_API_PORT` and `PT_WEB_PORT`).

### Local (without Docker)

Requires Python 3.14 + `uv` and Node.js 22+:

```powershell
cd paper_trading\backend
uv sync --locked --dev
$env:PT_VAR_DIR = "..\var\live-v2-1"
uv run python -m paper_trading serve --port 8000
```

```powershell
cd paper_trading\frontend
npm ci
npm run build
npx vite preview --host 127.0.0.1 --port 4173
```

Historical warm-up reads archives from `<PT_DATA_ROOT>/data/raw` and fills newer candles via public Binance REST endpoints. See [`backend/paper_trading/settings.py`](backend/paper_trading/settings.py) for `PT_*` options and `python -m paper_trading --help` for CLI subcommands.

## Model Package & Session Compatibility

- New sessions use the [deterministic fit](model_packages/tcn_l24_deterministic_pre2026/) of `TCN_L24_REPAIRED_FINAL_PRE2026` (`v2.1.0`) unless overridden by configuration or `PT_MODEL_PACKAGE`.
- Resuming a session requires its original model package and a compatible `trend_version`. For a new session, use a separate `PT_VAR_DIR` or Compose project (`docker compose -p paper-trading-v2-1 up --build`). Check for explicit database and model overrides and use free ports if running in parallel.
- To resume `v2.0.0`, keep its original database and set `PT_MODEL_PACKAGE` to the absolute path of `model_packages/tcn_l24_repaired_final_pre2026_v2` (`/repo/paper_trading/model_packages/tcn_l24_repaired_final_pre2026_v2` inside Docker).
- To select `v1.0.0` explicitly, point `PT_MODEL_PACKAGE` to `model_packages/tcn_l24_repaired_final_pre2026` (`/repo/paper_trading/model_packages/tcn_l24_repaired_final_pre2026` inside Docker). Commands using `--scores archive` and legacy archive parity checks target `v1.0.0`.

## Testing

```powershell
cd paper_trading\backend
uv run ty check paper_trading tests
uv run pytest -q
```

```powershell
cd paper_trading\frontend
npm run format:check
npm run lint
npm run typecheck
npm test
npm run e2e
```
