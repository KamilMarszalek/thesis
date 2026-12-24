# Reproduce the backend TCN

Run from the repository root with Python 3.14 and `uv`. This offline training package uses the [original v2.0.0 training manifest](../paper_trading/model_packages/tcn_l24_repaired_final_pre2026_v2/manifest.json) and strategy from this checkout. Training initializes fresh weights. It never loads a checkpoint or switches a running backend.

## From public archives to a model package

**Original metrics files are required.** Since November 2026 Binance has re-published the daily USD-M metrics, mostly with timestamps five minutes later. On 2026-12-22 this affected 1,384 of the 3,440 BTC and ETH files used here, so the public archives alone no longer reproduce the training set. Shifting the timestamps back is not enough because some re-published files from December 2023 have missing rows and different values instead. The originals are not distributed with this repository. Put them in `data/raw/train/metrics/BTCUSDT` and `data/raw/train/metrics/ETHUSDT` before the download. Both `download` and `prepare` compare them with the digests in [archives.py](archives.py) and stop if they differ.

**Without the originals** you can still train your own model with the same method. Add `--allow-changed-metrics` to `download`, `prepare` and `fit`. The flag accepts changed metrics and the resulting input windows. It never replaces cached files, and the row, label and batch checks still apply. Because the window digest also covers spot features, a changed spot archive that leaves the labels intact would go unnoticed. The result is a different model. Its manifest records `original_inputs: false`, the published results do not apply to it, and later downloads can give yet another model.

The following commands work in PowerShell and Bash. They use the original CUDA build of PyTorch for the fit. Use a fresh output directory for each run.

```shell
uv sync --locked
uv run --locked python -m train download
uv run --locked python -m train prepare
uv run --locked --with 'torch==2.13.0+cu130' --index https://download.pytorch.org/whl/cu130 python -m train fit artifacts/models/pre2026-fit
cd paper_trading/backend
uv run --locked python -m paper_trading verify-model ../../artifacts/models/pre2026-fit
```

- **Download** uses public Binance Vision archives without credentials. [spot_archive_inventory.csv](spot_archive_inventory.csv) records the original monthly coverage of 641 USDT pairs, including gaps and delistings. Daily bars determine historical membership through `quant.universe`. Hourly bars start in January 2022 for pairs needed by the reconstruction. Daily USD-M metrics start in September 2020 for BTC and December 2021 for ETH. All inputs end in December 2025.
- The initial download makes tens of thousands of requests. It fetches and checks the metrics first. Rerun after interruption to reuse completed per-symbol Parquet files and daily metrics ZIPs. Missing files and download failures stop the run. Use `--raw PATH` on both commands to choose a different cache than `data/raw/train`.
- **Prepare** uses `quant.features` to build 13 spot ranks and 9 macro features lagged by 48 hours. It writes the verified sample to `data/processed/train.npz` (about 660 MiB). Use `--dataset PATH` on both `prepare` and `fit` to select another file. Preparation refuses to overwrite a dataset.
- **Fit** uses CUDA device 0 by default. For CPU execution use `uv run --locked python -m train fit artifacts/models/pre2026-cpu --device cpu`. The original run used Python 3.14.4, NumPy 2.4.6, pandas 3.0.3, PyTorch 2.13.0+cu130 and cuDNN 92000 on an RTX 5050 Laptop GPU.
- **Verify** checks the manifest, checkpoint digest, strict weight loading and a CPU forward pass. A fresh package contains its own manifest and checkpoint, the approved strategy and a reference performance file. Historical results are available only for an identical checkpoint digest. To select a verified package for a new backend session, set `PT_MODEL_PACKAGE` to its absolute directory before starting that session.

### Repeatable fits

Each fit resets the PyTorch seed before model initialization, uses one CPU thread and requires deterministic algorithms. CUDA fits also set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, disable cuDNN benchmarking and request deterministic convolutions. Unsupported nondeterministic operations raise an error.

To check repeatability, repeat the fit command in a fresh process with a second output directory. Compare the SHA-256 digests of both `checkpoint.pt` files and the `epoch_mean_losses` arrays in their manifests. Keep the dataset, code, device, drivers and numerical libraries fixed. CPU and CUDA runs can produce different weights. The manifest includes the training time, so its digest can differ between runs.

The [default backend package](../paper_trading/model_packages/tcn_l24_deterministic_pre2026/manifest.json) contains the deterministic fit released as `2.1.0`. Compare the resulting checkpoint SHA-256 with `38f6d075dff0e03d855f5dda3d8c91d796bb1af26e41e9641d3b5230024d54d9` to check reproduction in the recorded environment.

The fit command's `identical to reference` message compares against the original `2.0.0` checkpoint trained with nondeterministic CUDA algorithms. Its protocol digest is retained as `provenance.reference_protocol_sha256`. The released `2.1.0` package includes a separate historical replay for its own checkpoint.

### Reuse existing archives

Skip the download when the original per-symbol Parquet and metrics directories are available. For example, from the repository root with `$raw` pointing to an existing raw data directory, run

```shell
uv run --locked python -m train prepare --daily "$raw/xsec0/spot_1d" --hourly "$raw/xsec1/spot_1h" --metrics "$raw/binance_metrics" "$raw/tcn_l24_final_metrics"
```

## Reproduction checks

Training origins run from 2023-01-01 00:00 through 2025-12-28 22:00 UTC. Each input contains 24 consecutive hourly observations of one asset. Only labels use subsequent prices. The original filter requires a complete 72-hour path and the delayed exit at hour 73. The target sums hourly log returns relative to each hour's cross-sectional median. The [delivery weights](dataset.py) follow a linear ramp after the one-hour entry delay. Hour `h` receives weight `(h - 1) / 2556` for hours 1 through 72.

Winsorization uses the 1st and 99th percentiles of supported training labels before filtering for complete input windows. Evaluating the formula directly moves both bounds one float64 step outward compared with the original portfolio simulation. Verification accepts exactly those two pairs of bounds. The dataset and manifest retain the values actually computed. The SHA-256 check on all clipped float32 targets remains exact.

Both preparation and fitting check 2,680,024 rows, winsor bounds, canonical row keys, all input windows, float32 targets and the nine-epoch batch plan. A mismatch stops execution. The window digest covers contiguous little-endian float32 values in row, time, feature order. It and the clipped target digest were computed from the original training artifacts. If an archive changes, keep the old cache and investigate the differing inputs in a fresh directory.

The fit uses `quant.models.tcn.TCNRankNet`, initialization seed 1735, batch seed 1729 and a budget of 16,384 rows per batch. Each of the 26,086 hourly cross-sections stays together. RankNet weights pairs by absolute target difference and triples the weight for pairs touching an extreme quintile. AdamW uses a learning rate of 0.001, weight decay of 0.0001 and gradient norm clipping at 1. The last epoch supplies the checkpoint. No 2026 data or performance estimates enter training or checkpoint selection.
