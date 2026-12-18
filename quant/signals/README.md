# `quant/signals/` — Portfolio Signal Construction

> [Root](../../README.md) / [quant](../README.md) / **signals**

Stateless transformations turning raw model scores and market prices into target portfolio weights for both strategy sleeves: the hourly cross-sectional perpetual futures sleeve and the daily long-only spot trend sleeve.

## Modules

| File | Responsibility |
|---|---|
| [`persistence.py`](persistence.py) | 72-hour rolling average of cross-sectional percentile ranks and median-centered signal strength (`HourlySchedule`, `persistent_signals`). |
| [`sizing.py`](sizing.py) | Deterministic top/bottom quintile selection (alphabetical tie-breaking) and leg sizing (`0.5` gross per side). |
| [`cross_sectional.py`](cross_sectional.py) | Full cross-sectional perpetuals sleeve: contract eligibility, TCN weights, 168 h momentum weights, 50/50 blend, and 12-tranche averaging (`desired_book`). |
| [`trend.py`](trend.py) | Daily long-only spot trend sleeve: monthly top-10 liquid basket with causal leveraged-pair filtering, 20/60/120 d trend signals, 50% volatility scaling, and 2% rebalance band (`replay`). |

## See Also

- Execution and no-trade band: [`quant/execution.py`](../execution.py), [`quant/no_trade_band.py`](../no_trade_band.py)
- Signal & trend tests: [`tests/test_signals.py`](../../tests/test_signals.py), [`tests/test_trend.py`](../../tests/test_trend.py), [`tests/test_trend_causality.py`](../../tests/test_trend_causality.py)
- Stateful live/replay adapters: [`paper_trading/backend/paper_trading/strategy/`](../../paper_trading/backend/paper_trading/strategy/README.md)
