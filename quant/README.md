# `quant/` — Quantitative Core Library

> [Root](../README.md) / **quant**

Stateless computational core of the trading system. Every module in `quant/` is free of web, database, network, and scheduling dependencies so that offline research backtests and the live/replay paper trading application execute identical logic.

## Subpackages

| Subpackage | Responsibility |
|---|---|
| [`models/`](models/README.md) | PyTorch ranking model architectures (`TCNRankNet`). |
| [`signals/`](signals/README.md) | Signal persistence, quintile sizing, cross-sectional perpetuals sleeve, and daily spot trend sleeve. |

## Modules

| File | Responsibility |
|---|---|
| [`universe.py`](universe.py) | Point-in-time USDT spot universe selection (liquidity, listing age, activity filters, static exclusions, and causal leveraged-pair availability clock). |
| [`features.py`](features.py) | Causal 22-channel feature pipeline (13 cross-sectional spot ranks + 9 lagged BTC/ETH regime channels) and `[N, 22, 24]` sequence packing. |
| [`no_trade_band.py`](no_trade_band.py) | Volatility-scaled no-trade band (`k = 0.5`) using lagged 168 h spot volatility multipliers. |
| [`execution.py`](execution.py) | Single-hour mark-to-market execution step (`track_hour`) with no-trade band, turnover cap, fees, forced exits, and batch simulator (`replay_book`). |
| [`funding.py`](funding.py) | Perpetual futures funding settlement lookup per candle interval and data-completeness checks. |
| [`metrics.py`](metrics.py) | Fixed-capital additive portfolio accounting, daily rollups, combined equity curve, drawdown, risk halt, Sharpe, and Sortino. |
| [`nat.py`](nat.py) | Type-narrowing helper (`not_nat`) turning unexpected pandas `NaT` scalars into explicit errors. |

## See Also

- Core unit & causality tests: [`tests/`](../tests/README.md)
- Stateful application wrappers: [`paper_trading/backend/paper_trading/strategy/`](../paper_trading/backend/paper_trading/strategy/README.md)
- End-to-end dataflow: [`ARCHITECTURE.md`](../ARCHITECTURE.md)
