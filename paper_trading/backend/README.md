# `paper_trading/backend/` — Paper Trading Backend

> [Root](../../README.md) / [paper_trading](../README.md) / **backend**

Python backend service powering live hourly paper trading, historical replay, SQLite persistence, and the FastAPI REST API consumed by [`frontend/`](../frontend/README.md).

## Layout

| Path | Responsibility |
|---|---|
| [`paper_trading/`](paper_trading/README.md) | Application package: CLI, scheduler runtime, orchestrator, market acquisition, model loader, strategy adapters, SQLite storage, and REST API. |
| [`tests/`](tests/README.md) | Offline unit/integration tests, synthetic market fixtures, Playwright E2E stub server, and optional real-archive parity tests. |
| [`pyproject.toml`](pyproject.toml) | Backend dependencies and `ty`/`pytest` configuration. `quant` is not a dependency: it is imported in place from the repository root. |
| [`Dockerfile`](Dockerfile) | Container image definition used by [`../docker-compose.yml`](../docker-compose.yml). |

## Common Commands

```powershell
cd paper_trading\backend
uv sync --locked --dev
uv run python -m paper_trading --help
uv run python -m paper_trading shared-code
uv run ty check paper_trading tests
uv run pytest -q
```

## See Also

- Application package internals: [`paper_trading/README.md`](paper_trading/README.md)
- Quantitative core library: [`quant/`](../../quant/README.md)
- Frontend client: [`paper_trading/frontend/`](../frontend/README.md)
