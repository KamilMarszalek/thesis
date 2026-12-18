# `paper_trading/strategy/` — Stateful Strategy Adapters

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [backend](../../README.md) / [paper_trading](../README.md) / **strategy**

Thin stateful adapters connecting the backend's market store, model loader, and SQLite persistence to the pure quantitative functions in [`quant/`](../../../../quant/README.md). Business formulas live in `quant/`; this package handles session state, incremental windows, and startup parameter verification.

## Modules

| File | Responsibility |
|---|---|
| [`config.py`](config.py) | Verifies at startup that a model package's `strategy.json` matches the imported `quant` constants and `trend_version`. |
| [`features.py`](features.py) | Bridges Parquet market bars into `quant.universe` and `quant.features` to assemble ready `[N, 22, 24]` tensors per decision hour. |
| [`prediction.py`](prediction.py) | Runs model inference on ready hourly origins and emits validated cross-sectional ranking scores. |
| [`signals.py`](signals.py) | Stateful hourly wrappers over `quant.signals` maintaining the 72 h persistence window and 12-tranche desired book. |
| [`book.py`](book.py) | Stateful hourly perpetuals paper book backed by `quant.execution.track_hour`, `quant.no_trade_band`, and `quant.funding`. |
| [`trend.py`](trend.py) | Daily long-only spot trend sleeve adapter backed by `quant.signals.trend.replay` with causal pre-window history loading. |
| [`allocation.py`](allocation.py) | Capital split management between the cross-sectional sleeve and the trend sleeve, including scheduled next-day allocation changes. |

## See Also

- Underlying pure quantitative math: [`quant/`](../../../../quant/README.md)
- Decision loop orchestrating these adapters: [`../engine/`](../engine/README.md)
- Engine & allocation tests: [`../../tests/test_engines.py`](../../tests/test_engines.py), [`../../tests/test_allocation.py`](../../tests/test_allocation.py)
