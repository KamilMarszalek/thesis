# System Architecture

> [Root](README.md) / **ARCHITECTURE**

The system is split into two strictly separated layers, plus an offline training package:

1. **[`quant/`](quant/README.md)** — pure, stateless quantitative library. It has zero dependency on FastAPI, SQLite, Binance HTTP clients, or live scheduling, so identical code runs both in batch backtests and inside the live/replay application.
2. **[`paper_trading/`](paper_trading/README.md)** — stateful live and historical-replay paper trading application (FastAPI + SQLite + public Binance REST client + React dashboard) that imports and wraps `quant/`.
3. **[`train/`](train/README.md)** — offline command-line package that rebuilds the pre-2026 training set with `quant/`, fits `TCNRankNet` and exports a model package for `paper_trading/`. The running application never imports it.

*(Historical W9 / C00–C17 verification artifacts are preserved in Git history under tag `archive/w9-verification`.)*

---

## Hourly Dataflow

```mermaid
flowchart LR
    M["Market Data\n(Binance REST + Parquet)"] --> U["quant.universe\nPoint-in-time USDT universe (D-1)"]
    U --> F["quant.features\n13 spot ranks + 9 regime features (24h window)"]
    F --> TCN["quant.models.tcn\nTCNRankNet -> ranking score"]
    TCN --> S["quant.signals\n72h persistence + quintiles\n50% TCN + 50% 168h momentum\n12 hourly tranches"]
    S --> E["quant.no_trade_band + execution\nVolatility band (k=0.5, r-2h),\n12x/yr turnover cap, 15 bps, forced exits"]
    M --> FU["quant.funding\nObserved funding settlements"]
    FU --> E
    M --> TR["quant.signals.trend\nDaily spot trend sleeve (top 10, vol 50%)"]
    E --> MET["quant.metrics\nAdditive equity, drawdown, Sharpe, Sortino"]
    TR --> MET
    MET --> UI["paper_trading\nSQLite -> FastAPI -> React UI"]
```

---

## Module Map

### 1. Quantitative Core — [`quant/`](quant/README.md)

| Module | Responsibility | Key entry points |
|---|---|---|
| [`quant/universe.py`](quant/universe.py) | Point-in-time liquid USDT spot universe selection (history ≥ 90 d, 30 d median volume ≥ 5M USDT, static exclusions + causal leveraged-pair clock) | `membership()`, `leveraged_pair_available_at()` |
| [`quant/features.py`](quant/features.py) | 22 causal features (13 cross-sectional spot ranks + 9 BTC/ETH market-regime channels lagged 48 h) packed into `[N, 22, 24]` `float32` tensors | `feature_span()`, `compute_tcn_features()` |
| [`quant/models/tcn.py`](quant/models/tcn.py) | PyTorch `TCNRankNet` architecture (causal dilated convolutions, 29 h receptive field, 5 361 parameters) | `TCNRankNet`, `TemporalResidualBlock` |
| [`quant/signals/persistence.py`](quant/signals/persistence.py) | 72-hour rolling average of cross-sectional percentile ranks and median-centered signal strength | `HourlySchedule`, `persistent_signals()` |
| [`quant/signals/sizing.py`](quant/signals/sizing.py) | Deterministic long/short quintile selection (top/bottom 20%, alphabetical tie-breaking) and leg sizing (`0.5` gross each) | `select_quintiles()`, `size_target()` |
| [`quant/signals/cross_sectional.py`](quant/signals/cross_sectional.py) | Perpetual futures sleeve (sleeve A): contract eligibility, TCN weights, 168 h momentum weights, 50/50 blend, and 12-tranche desired book | `prepare_futures()`, `tcn_weights()`, `momentum_weights()`, `blend_weights()`, `desired_book()` |
| [`quant/signals/trend.py`](quant/signals/trend.py) | Daily long-only spot trend-following sleeve (sleeve B): monthly top-10 basket with causal leveraged-pair filtering, 20/60/120 d lookbacks, 50% vol scaling, 2% rebalance band | `DailyBars`, `signal_for_day()`, `apply_band()`, `replay()` |
| [`quant/no_trade_band.py`](quant/no_trade_band.py) | Causal volatility-scaled no-trade band (`k = 0.5`, spot vol from `r - 2h`, zero band on exits to 0) | `spot_vol_multipliers()`, `band_gap()` |
| [`quant/execution.py`](quant/execution.py) | Hourly execution step with no-trade band, `12/8760` turnover cap, 15 bps fee, forced exits on missing prices, and batch simulator | `TrackedHour`, `track_hour()`, `replay_book()` |
| [`quant/funding.py`](quant/funding.py) | Observed perpetual funding settlement accounting over `(z_{r-1}, z_r]` and funding completeness flags | `ObservedFunding` |
| [`quant/metrics.py`](quant/metrics.py) | Fixed-capital additive accounting: daily aggregation, combined portfolio equity, drawdown, risk halt, Sharpe, Sortino | `hourly_to_daily()`, `product_daily()`, `equity_path()`, `summary_metrics()` |
| [`quant/nat.py`](quant/nat.py) | Runtime/type narrowing helper rejecting unexpected pandas `NaT` values | `not_nat()` |

### 2. Core Tests — [`tests/`](tests/README.md)

One focused test module per quantitative domain, plus `test_train.py` for `train/` (`test_universe.py`, `test_features.py`, `test_tcn_model.py`, `test_signals.py`, `test_trend.py`, `test_trend_causality.py`, `test_execution.py`, `test_funding.py`, `test_metrics.py`).

### 3. Paper Trading Application — [`paper_trading/`](paper_trading/README.md)

| Path | Responsibility |
|---|---|
| [`backend/paper_trading/engine/`](paper_trading/backend/paper_trading/engine/README.md) | Hourly decision orchestrator, pure order/trade row builders, SQLite cycle persistence, and historical replay runner |
| [`backend/paper_trading/strategy/`](paper_trading/backend/paper_trading/strategy/README.md) | Stateful adapters delegating to `quant` (features, inference, signals, trend, hourly book, capital allocation, config verification) |
| [`backend/paper_trading/market/`](paper_trading/backend/paper_trading/market/README.md) | Unauthenticated Binance REST client, incremental data acquisition, and Parquet archive/live readers |
| [`backend/paper_trading/model/`](paper_trading/backend/paper_trading/model/README.md) | Model contract, versioned package loader/verifier, architecture registry, and synthetic test models |
| [`backend/paper_trading/storage/`](paper_trading/backend/paper_trading/storage/README.md) | SQLite schema, migrations, single-writer locking, and read-only connections |
| [`backend/paper_trading/api/`](paper_trading/backend/paper_trading/api/README.md) | FastAPI application factory, Pydantic OpenAPI schemas, shared queries, and 5 domain routers under `/api/v1` |
| [`backend/paper_trading/`](paper_trading/backend/paper_trading/README.md) | CLI entrypoint, runtime scheduler, operational settings, exchangeable clocks, shared-code hashing, and parity tooling |
| [`model_packages/`](paper_trading/model_packages/README.md) | Frozen, SHA-256-verified model packages with the deterministic `v2.1.0` fit as the default. Older packages support existing sessions and archive parity. |
| [`frontend/`](paper_trading/frontend/README.md) | React + TypeScript + Vite + ECharts dashboard (7 pages, OpenAPI-generated client types, Vitest + Playwright tests) |

### 4. Training — [`train/`](train/README.md)

| Module | Responsibility |
|---|---|
| [`train/archives.py`](train/archives.py) | Binance Vision download, archive inventory, and metrics digest check |
| [`train/dataset.py`](train/dataset.py) | Input windows from `quant.features`, delivery-weighted labels, and winsorization |
| [`train/recipe.py`](train/recipe.py) | Frozen seeds, batch plan, and digests that verify the training sample |
| [`train/fit.py`](train/fit.py) | Deterministic RankNet fit and model package export |
| [`train/__main__.py`](train/__main__.py) | CLI (`download`, `prepare`, `fit`) |

---

## Extension Points

1. **Adding a ranking architecture:** implement the PyTorch module under [`quant/models/`](quant/models/README.md) and register its builder in [`paper_trading/backend/paper_trading/model/architectures.py`](paper_trading/backend/paper_trading/model/architectures.py) via `@register(...)`.
2. **Running batch backtests directly:** `quant.features`, `quant.signals`, `quant.execution.replay_book`, `quant.funding.ObservedFunding`, and `quant.metrics.summary_metrics` are self-contained and runnable from the root `uv` environment.
