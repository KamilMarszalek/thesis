"""Label market regimes and report strategy behaviour conditional on them.

Frozen by decisions.md, section "Faza 3 - metodyka ewaluacji": non-overlapping monthly blocks,
threshold equal to the sample standard deviation of block returns.

The labelling is POST-HOC and DESCRIPTIVE - a block knows its own close, so a label is not a
signal and must never become one. It exists to separate "regime effect" from "model edge",
never to pick a strategy, a threshold or a window.

This is the only module where Python computes production numbers. The invariant that keeps it
honest lives in the tests: label every bar as one regime and the result must equal the engine's
own Sharpe and volatility.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BARS_PER_YEAR = 8760.0

BULL = "hossa"
BEAR = "bessa"
SIDEWAYS = "konsolidacja"

# Deliberately absent: max_drawdown, cagr, calmar. A drawdown across bars that are not
# contiguous in time is not a drawdown.
METRIC_COLUMNS = ["n_bars", "annualized_return", "annualized_volatility", "sharpe", "exposure"]


@dataclass(frozen=True)
class RegimeLabels:
    threshold: float
    by_block: pd.Series


def label_regimes(close: pd.Series) -> RegimeLabels:
    blocks = close.resample("MS")
    block_returns = blocks.last() / blocks.first() - 1.0
    threshold = float(block_returns.std(ddof=1))
    labels = pd.Series(SIDEWAYS, index=block_returns.index, dtype=object)
    labels[block_returns > threshold] = BULL
    labels[block_returns < -threshold] = BEAR
    return RegimeLabels(threshold=threshold, by_block=labels)


def read_equity_curve(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    # utc=True explicitly: the engine writes a trailing Z, and a tz-naive index would silently
    # fail to match the regime blocks.
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp")


def regime_metrics(equity_curve: pd.DataFrame, labels: RegimeLabels) -> pd.DataFrame:
    tagged = _tag(equity_curve, labels)
    rows = {
        regime: _summarise(group)
        for regime, group in tagged.groupby("regime", sort=False)
        if len(group) > 1
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=METRIC_COLUMNS)


def regime_edge(
    strategy: pd.DataFrame,
    benchmark: pd.DataFrame,
    labels: RegimeLabels,
) -> pd.DataFrame:
    """Strategy minus benchmark, per regime. The difference is what separates edge from regime."""
    strategy_metrics = regime_metrics(strategy, labels)
    benchmark_metrics = regime_metrics(benchmark, labels)
    shared = strategy_metrics.index.intersection(benchmark_metrics.index)
    edge = strategy_metrics.loc[shared] - benchmark_metrics.loc[shared]
    edge["n_bars"] = strategy_metrics.loc[shared, "n_bars"]
    return edge


def _tag(equity_curve: pd.DataFrame, labels: RegimeLabels) -> pd.DataFrame:
    index = pd.DatetimeIndex(equity_curve.index)
    # to_period() drops the timezone (pandas warns about it), while resample("MS") in
    # label_regimes keeps it. Without localising back, every key would miss its label and the
    # whole frame would drop out as NaN - an empty result rather than an error.
    blocks = index.tz_convert("UTC").to_period("M").to_timestamp().tz_localize("UTC")
    tagged = equity_curve.copy()
    tagged["regime"] = pd.Series(blocks, index=equity_curve.index).map(labels.by_block.to_dict())
    if tagged["regime"].isna().all():
        raise ValueError("No bar matched a regime block - check the block index timezone")
    return tagged.dropna(subset=["regime"])


def _summarise(group: pd.DataFrame) -> list[float]:
    bar_returns = group["bar_return"].to_numpy(dtype=float)
    mean = float(np.mean(bar_returns))
    std = float(np.std(bar_returns, ddof=1))
    return [
        float(len(bar_returns)),
        mean * BARS_PER_YEAR,
        std * np.sqrt(BARS_PER_YEAR),
        float("nan") if std == 0.0 else mean / std * np.sqrt(BARS_PER_YEAR),
        float((group["position"] > 0.0).mean()),
    ]
