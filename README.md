# Automated Cryptocurrency Trading System (Deep Learning)

Engineering thesis repository for a systematic cryptocurrency portfolio prototype combining a causal cross-sectional **TCN-RankNet** deep learning model, weekly cross-sectional momentum on perpetual futures, and a daily long-only spot trend-following sleeve—paired with a live/replay **paper trading** web application (FastAPI + SQLite + React).

> **Simulation only:** the application operates solely on public Binance market data, accepts no API keys, and never places real exchange orders.

## Repository Overview

| Directory / Document | Purpose |
|---|---|
| [`quant/`](quant/README.md) | Stateless quantitative library: point-in-time universe selection, causal feature engineering, PyTorch TCN architecture, signals, rebalancing/execution, funding accounting, and performance metrics. |
| [`train/`](train/README.md) | Rebuild and verify the pre-2026 training set from Binance Vision, fit TCN-RankNet and export a backend package. |
| [`tests/`](tests/README.md) | Unit, invariant, and causality regression tests for `quant/` and `train/`. |
| [`paper_trading/`](paper_trading/README.md) | Live and historical-replay paper trading application: FastAPI backend, SQLite state store, React dashboard, Docker Compose stack, and versioned model packages. |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | End-to-end hourly dataflow diagram, layer boundaries, and extension points. |
| [`AGENTS.md`](AGENTS.md) | Repository conventions, invariants, and verification commands for contributors and coding agents. |

*(Historical W9 / C00–C17 verification scripts are archived in Git history under the `archive/w9-verification` tag.)*

## Quick Start

### Quantitative Core (`quant/` and `tests/`)

Requires Python 3.14 and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --locked --dev
uv run ruff format --check quant train tests paper_trading/backend
uv run ruff check quant train tests paper_trading/backend
uv run ty check quant train tests
uv run pytest -v tests
```

### Paper Trading Application (`paper_trading/`)

Run the full backend + frontend stack with Docker Compose (see [`paper_trading/README.md`](paper_trading/README.md) for local non-Docker setup, replay mode, and model package options):

```powershell
cd paper_trading
docker compose up --build
```

- Dashboard UI: <http://127.0.0.1:8080>
- FastAPI OpenAPI docs: <http://127.0.0.1:8000/docs>

A live session needs local market archives that are not in this repository. [Market history](paper_trading/README.md#market-history) describes them and how to start without them.
