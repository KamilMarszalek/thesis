# `paper_trading/backend/tests/` — Backend Tests & Fixtures

> [Root](../../../README.md) / [paper_trading](../../README.md) / [backend](../README.md) / **tests**

Unit, integration, causality, exchangeability, and parity test suite for the paper trading backend. All default tests run completely offline on synthetic markets; optional reference-parity tests activate automatically when research archives are configured.

## Test Suites

| File | Coverage |
|---|---|
| [`test_infrastructure.py`](test_infrastructure.py) | Clocks, SQLite migrations, writer lock, cycle atomicity, and scheduler state transitions. |
| [`test_market.py`](test_market.py) | Binance client (stubbed HTTP), live Parquet store, incremental acquisition, and `received_at` metadata. |
| [`test_shared_code_and_contract.py`](test_shared_code_and_contract.py) | `quant` SHA-256 fingerprinting, model manifest/strategy contract checks, and OpenAPI consistency. |
| [`test_exchangeability.py`](test_exchangeability.py) | Verifies any registered architecture satisfying the model contract runs cleanly through the pipeline. |
| [`test_engines.py`](test_engines.py) | Hour-by-hour application strategy adapters match `quant` batch calculations on a synthetic market. |
| [`test_orders.py`](test_orders.py) | Fast unit tests for pure order, trade, funding, and pending-row builders (no disk I/O). |
| [`test_orchestrator.py`](test_orchestrator.py) | End-to-end synthetic orchestration: warm-up, hourly cycles, idempotency, restart, catch-up, and risk halt. |
| [`test_allocation.py`](test_allocation.py) | Default capital split, scheduled next-day changes, API updates, and database migrations. |
| [`test_api.py`](test_api.py) | FastAPI endpoints queried over a session database written by the orchestrator. |
| [`test_trend_causality.py`](test_trend_causality.py) | End-to-end causal TREND replay through Parquet loading, `received_at` clocks, and session resume rejection for legacy configs. |
| [`test_reference_parity.py`](test_reference_parity.py) | Live-vs-batch and archive parity on real historical data (skipped unless `PT_DATA_ROOT` and `PT_REFERENCE_WORKTREE` are set). |

## Shared Test Helpers

- [`synthetic.py`](synthetic.py) — deterministic small synthetic market generator.
- [`batch_reference.py`](batch_reference.py) — pure-`quant` batch reference runner for parity assertions.
- [`reference.py`](reference.py) — read-only loader for optional archived research inputs/outputs.
- [`e2e_server.py`](e2e_server.py) — deterministic API fixture server launched by Playwright frontend E2E tests.

## Running

```powershell
cd paper_trading\backend
uv run pytest -v
```

## See Also

- Backend package under test: [`../paper_trading/`](../paper_trading/README.md)
- Core library tests: [`tests/`](../../../tests/README.md)
