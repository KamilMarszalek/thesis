# `paper_trading/market/` — Market Data Acquisition & Storage

> [Root](../../../../README.md) / [paper_trading](../../../README.md) / [backend](../../README.md) / [paper_trading](../README.md) / **market**

Read-only Binance market data integration and unified Parquet data access layer. Combines immutable historical archives (`data/raw/`) with the session's incremental live Parquet store (`var/market/`) while enforcing causal candle-close and receipt timestamps (`received_at`).

## Modules

| File | Responsibility |
|---|---|
| [`binance.py`](binance.py) | Unauthenticated, read-only Binance REST client for Spot klines, USD-M Futures klines, funding rate history, and market metrics. |
| [`acquisition.py`](acquisition.py) | Incremental sync bringing the live Parquet store up to a target decision instant, recording post-response `received_at` timestamps on daily spot bars, and reporting data-coverage quality, with failed requests apart from candles the exchange does not have. |
| [`store.py`](store.py) | Manages per-symbol Parquet files under the application's `var/` directory in the same layout as historical archives. |
| [`sources.py`](sources.py) | Directory discovery and descriptor helpers for Parquet kline folders and daily Binance metrics archives. |
| [`bars.py`](bars.py) | Loads and merges per-symbol OHLCV bars from an ordered list of source directories (archives overlaid with live store) while preserving `received_at` metadata. |
| [`reader.py`](reader.py) | High-level reader returning perpetual closes, lagged spot volatility closes, and observed funding settlements across archive + live sources. |

## See Also

- Market & trend-causality tests: [`../../tests/test_market.py`](../../tests/test_market.py), [`../../tests/test_trend_causality.py`](../../tests/test_trend_causality.py)
- Feature & trend consumers: [`../strategy/`](../strategy/README.md)
