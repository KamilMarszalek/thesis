# `paper_trading` Python Package

> [Root](../../../README.md) / [paper_trading](../../README.md) / [backend](../README.md) / **paper_trading**

Main Python package for the paper trading backend. Domain responsibilities are split into six subpackages plus thin top-level runtime, CLI, and verification entrypoints.

## Subpackages

| Subpackage | Responsibility |
|---|---|
| [`api/`](api/README.md) | FastAPI application factory, Pydantic OpenAPI schemas, shared read queries, and `/api/v1` routers. |
| [`engine/`](engine/README.md) | Hourly decision orchestrator, pure order/trade row builders, cycle persistence, and historical replay. |
| [`market/`](market/README.md) | Public Binance REST client, incremental data acquisition, and Parquet archive/live readers. |
| [`model/`](model/README.md) | Model contract, SHA-256 package verification, architecture registry, and synthetic test models. |
| [`storage/`](storage/README.md) | SQLite schema, migrations, single-writer lock, and read connections. |
| [`strategy/`](strategy/README.md) | Stateful session adapters calling [`quant/`](../../../quant/README.md) for features, inference, signals, trend, execution, and allocation. |

## Top-Level Modules

| File | Responsibility |
|---|---|
| [`__main__.py`](__main__.py) | CLI entrypoint (`serve`, `replay`, `verify-model`, `shared-code`, `openapi`, `parity`, `live-check`). |
| [`runtime.py`](runtime.py) | Owns the orchestrator, background scheduler thread, writer lock lifecycle, and read-side access for the API. |
| [`settings.py`](settings.py) | Operational configuration loaded from `PT_*` environment variables (paths, ports, capital, model package). |
| [`states.py`](states.py) | Closed status types shared by the scheduler, database, and API. |
| [`clock.py`](clock.py) | Exchangeable clock abstractions (`SystemClock`, `ReplayClock`) so domain code never reads wall time directly. |
| [`shared_code.py`](shared_code.py) | Computes SHA-256 fingerprints of imported `quant` modules for session provenance and drift checks. |
| [`parity.py`](parity.py) | Live-vs-batch and archive parity verification runner (stages P1–P7). |
| [`live_check.py`](live_check.py) | Read-only recomputation of a live session's model inputs and scores from its stored market data. |

## See Also

- Backend tests: [`../tests/`](../tests/README.md)
- System dataflow: [`ARCHITECTURE.md`](../../../ARCHITECTURE.md)
