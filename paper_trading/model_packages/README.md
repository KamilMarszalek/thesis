# `paper_trading/model_packages/` — Frozen Model Packages

> [Root](../../README.md) / [paper_trading](../README.md) / **model_packages**

Self-contained, versioned model artifacts loaded and cryptographically verified at backend startup by [`paper_trading/model/package.py`](../backend/paper_trading/model/package.py). Each package directory bundles weights, contract metadata, strategy parameters, and a historical backtest reference snapshot.

## Available Packages

| Package | Version | Role |
|---|---|---|
| [`tcn_l24_deterministic_pre2026/`](tcn_l24_deterministic_pre2026/) | `2.1.0` (**default**) | Deterministic [pre-2026 fit](../../train/README.md) of `TCN-RankNet` (22 channels, `L = 24`, 9 epochs, seed `1735`) with the same universe and strategy as `2.0.0`. |
| [`tcn_l24_repaired_final_pre2026_v2/`](tcn_l24_repaired_final_pre2026_v2/) | `2.0.0` | Original final-universe checkpoint retained for existing sessions and the training protocol. |
| [`tcn_l24_repaired_final_pre2026/`](tcn_l24_repaired_final_pre2026/) | `1.0.0` (legacy) | Earlier pre-2026 checkpoint retained strictly for reading archived `v1.0.0` scores and running historical reference-parity tests. |

## Package Contents

Each package contains four JSON/binary files verified against the model contract:

- `checkpoint.pt` — PyTorch `state_dict` verified by SHA-256 hash in `manifest.json`.
- `manifest.json` — model identity, architecture config, ordered 22-feature list, preprocessing contract, and training provenance.
- `strategy.json` — strategy and execution parameters checked against imported `quant` constants at startup.
- `reference_performance.json` — frozen 2026-01..2026-10 backtest summary displayed alongside live metrics in the UI.

## Verification

```powershell
cd paper_trading\backend
uv run python -m paper_trading verify-model ../model_packages/tcn_l24_deterministic_pre2026
```

## See Also

- Model loader & contract: [`paper_trading/backend/paper_trading/model/`](../backend/paper_trading/model/README.md)
- PyTorch architecture definition: [`quant/models/`](../../quant/models/README.md)
