# `tests/` — Quantitative Core Tests

> [Root](../README.md) / **tests**

Fast, offline unit, invariant, and causality regression test suite for [`quant/`](../quant/README.md) and [`train/`](../train/README.md). Each file covers a single domain without requiring network access or external market archives.

## Test Modules

| File | Coverage |
|---|---|
| [`test_universe.py`](test_universe.py) | Point-in-time USDT spot universe filters, static exclusions, and causal leveraged-pair availability rules. |
| [`test_features.py`](test_features.py) | Causal 22-channel feature calculation, cross-sectional ranking, 48 h regime lag, and sequence packing. |
| [`test_tcn_model.py`](test_tcn_model.py) | `TCNRankNet` shapes, parameter count, causality of dilated convolutions, and determinism in eval mode. |
| [`test_signals.py`](test_signals.py) | 72 h signal persistence, quintile sizing, TCN + momentum 50/50 blending, and 12-tranche averaging. |
| [`test_trend.py`](test_trend.py) | Daily spot trend sleeve basket selection, 20/60/120 d signals, volatility scaling, and 2% rebalance band. |
| [`test_trend_causality.py`](test_trend_causality.py) | Prefix invariance and synthetic look-ahead tests ensuring future prices or ticker names never alter earlier trend decisions. |
| [`test_execution.py`](test_execution.py) | Volatility-scaled no-trade band, turnover cap scaling, fees, forced exits, and batch `replay_book`. |
| [`test_funding.py`](test_funding.py) | Observed funding settlement intervals and funding completeness states. |
| [`test_metrics.py`](test_metrics.py) | Fixed-capital additive equity curve, drawdown, risk halt, Sharpe, and Sortino calculations. |
| [`test_train.py`](test_train.py) | Training pipeline: archive inventory and parsing, metrics digest check, labels, sample verification, RankNet loss, and package export. |

## Running

```powershell
uv run pytest -v tests
```

## See Also

- Code under test: [`quant/`](../quant/README.md), [`train/`](../train/README.md)
- Backend integration & parity tests: [`paper_trading/backend/tests/`](../paper_trading/backend/tests/README.md)
