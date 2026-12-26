# `paper_trading/` — Paper Trading Application

> [Root](../README.md) / **paper_trading**

Live and historical-replay paper trading application for the `TCN_L24` cross-sectional cryptocurrency strategy on public Binance data. All quantitative calculations are delegated to [`quant/`](../quant/README.md). The application submits no exchange orders and accepts no API credentials; it operates on continuous portfolio weights against fixed reference capital and does not enforce exchange minimum order notionals (`minNotional`) or lot-size step rules.

## Components

| Directory / File | Purpose |
|---|---|
| [`backend/`](backend/README.md) | Python FastAPI service, hourly scheduler, SQLite session store, Binance REST client, and CLI (`serve`, `replay`, `verify-model`, `shared-code`, `openapi`, `parity`, `live-check`). |
| [`frontend/`](frontend/README.md) | React + TypeScript + Vite + ECharts web dashboard (7 views, OpenAPI-generated types, Nginx container). |
| [`model_packages/`](model_packages/README.md) | Frozen, SHA-256-verified model packages with the deterministic `v2.1.0` fit as the default. |
| [`docker-compose.yml`](docker-compose.yml) | Two-service local stack (`backend` on `:8000`, `frontend` on `:8080`, read-only archive mount via `PT_DATA_ROOT`). |

## Running

Commands work in both PowerShell and Bash unless labelled for one of them. Each block that starts with `cd` assumes the repository root.

A live session needs price history before it can start. Read [Market history](#market-history) first.

### Docker Compose

```shell
cd paper_trading
docker compose up --build
```

Dashboard: <http://127.0.0.1:8080>, OpenAPI docs: <http://127.0.0.1:8000/docs> (override host ports with `PT_API_PORT` and `PT_WEB_PORT`).

### Local (without Docker)

Requires Python 3.14 + `uv` and Node.js 22+:

```shell
cd paper_trading/backend
uv sync --locked --dev
```

In the same terminal, choose the session directory and start the backend. In PowerShell:

```powershell
$env:PT_VAR_DIR = "../var/live-v2-1"
uv run python -m paper_trading serve --port 8000
```

In Bash:

```bash
export PT_VAR_DIR="../var/live-v2-1"
uv run python -m paper_trading serve --port 8000
```

Build and serve the dashboard in a second terminal:

```shell
cd paper_trading/frontend
npm ci
npm run build
npx vite preview --host 127.0.0.1 --port 4173
```

Dashboard: <http://127.0.0.1:4173>. Run `python -m paper_trading --help` for all CLI subcommands.

### Market history

The universe needs 90 daily bars per pair and the trend sleeve needs 180. The backend reads them from local archives in `<PT_DATA_ROOT>/data/raw` and downloads only candles after `archives.complete_until` (2026-11-01) from Binance.

`ArchiveSources` in [`settings.py`](backend/paper_trading/settings.py) lists the expected directories. The archives are not part of this repository, and `python -m train download` writes a different layout that ends in 2025. Without them the default configuration stops in state `ERROR` during warm-up.

**Without the archives**, let the backend download the history itself. Save this as `paper_trading/var/settings.json`, with a date at least 180 days before the session start:

```json
{"archives": {"complete_until": "2026-05-01T00:00:00Z"}}
```

Then set the path before `serve`, and again whenever you resume the session:

```powershell
$env:PT_CONFIG = "../var/settings.json"   # PowerShell
```

```bash
export PT_CONFIG="../var/settings.json"   # Bash
```

The first start then downloads about eight months of data and took about seven minutes in a test on 2026-12-24. This covers local runs only, because Docker Compose does not pass `PT_CONFIG`.

### Historical replay

Replay runs the live engine on the archives, without network access, and writes a separate database. It always needs the archives.

```powershell
$env:PT_DATA_ROOT = "C:/path/to/checkout-with-data"   # PowerShell
```

```bash
export PT_DATA_ROOT="/path/to/checkout-with-data"   # Bash
```

```shell
cd paper_trading/backend
uv run python -m paper_trading replay --start 2026-10-01 --end 2026-10-02 --db ../var/replay/october.sqlite3
```

The end is exclusive and cannot be after `archives.complete_until`. Add `--resume` to continue an interrupted replay. The first progress line appears after a few minutes, because the warm-up scores 73 hours first.

### Settings

Environment variables override the JSON file named by `PT_CONFIG`, which overrides the defaults in [`settings.py`](backend/paper_trading/settings.py).

| Variable | Default | Meaning |
|---|---|---|
| `PT_DATA_ROOT` | repository root | Directory that contains `data/raw` |
| `PT_VAR_DIR` | `paper_trading/var` | Session database and downloaded market data |
| `PT_MODEL_PACKAGE` | `v2.1.0` package | Model package directory |
| `PT_SESSION_START` | `next_hour` | Start of a new session, or an ISO time on the hour |
| `PT_INITIAL_CAPITAL` | `10000` | Reference capital in USDT |
| `PT_RUN_SCHEDULER` | `true` | `false` serves an existing database without trading |
| `PT_CONFIG` | none | JSON settings file, the only way to change `archives` and `binance` |

Docker Compose passes only `PT_DATA_ROOT`, `PT_MODEL_PACKAGE`, `PT_SESSION_START`, `PT_INITIAL_CAPITAL`, `PT_TORCH_THREADS` and `PT_LOG_LEVEL`, plus the host ports.

## Model Package & Session Compatibility

- New sessions use the [deterministic fit](model_packages/tcn_l24_deterministic_pre2026/) of `TCN_L24_REPAIRED_FINAL_PRE2026` (`v2.1.0`) unless overridden by configuration or `PT_MODEL_PACKAGE`.
- Resuming a session requires its original model package, strategy and mode, and a compatible `trend_version`. For a new session, use a separate `PT_VAR_DIR` or Compose project (`docker compose -p paper-trading-v2-1 up --build`). Check for explicit database and model overrides and use free ports if running in parallel.
- To resume `v2.0.0`, keep its original database and set `PT_MODEL_PACKAGE` to the absolute path of `model_packages/tcn_l24_repaired_final_pre2026_v2` (`/repo/paper_trading/model_packages/tcn_l24_repaired_final_pre2026_v2` inside Docker).
- To select `v1.0.0` explicitly, point `PT_MODEL_PACKAGE` to `model_packages/tcn_l24_repaired_final_pre2026` (`/repo/paper_trading/model_packages/tcn_l24_repaired_final_pre2026` inside Docker). Commands using `--scores archive` and legacy archive parity checks target `v1.0.0`.

## Testing

```shell
cd paper_trading/backend
uv run ty check paper_trading tests
uv run pytest -q
```

```shell
cd paper_trading/frontend
npm run format:check
npm run lint
npm run typecheck
npm test
npm run e2e
```

`npm run e2e` starts the backend from `paper_trading/backend/.venv` and uses the installed Google Chrome, so run `uv sync --locked --dev` in the backend first. Set `PW_CHANNEL` to use another browser channel, for example `msedge`.
