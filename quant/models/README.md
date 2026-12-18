# `quant/models/` — Ranking Model Architectures

> [Root](../../README.md) / [quant](../README.md) / **models**

Pure PyTorch model definitions used for cross-sectional cryptocurrency ranking. This package defines network structure and forward passes only; checkpoint loading, manifest validation, and architecture registration live in the paper trading model layer.

## Modules

| File | Responsibility |
|---|---|
| [`tcn.py`](tcn.py) | `TCNRankNet` and `TemporalResidualBlock`: causal dilated 1D convolutions (22 input channels, 16 hidden channels, 3 residual blocks with dilations `1, 2, 4`, 29 h receptive field, 5 361 parameters) mapping `[N, 22, 24]` sequences to scalar ranking scores. |

## See Also

- Model unit tests: [`tests/test_tcn_model.py`](../../tests/test_tcn_model.py)
- Runtime architecture registry & package loader: [`paper_trading/backend/paper_trading/model/`](../../paper_trading/backend/paper_trading/model/README.md)
- Frozen model checkpoints: [`paper_trading/model_packages/`](../../paper_trading/model_packages/README.md)
