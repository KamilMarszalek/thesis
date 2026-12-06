"""Read-only access to the archived TCN_L24_CAUSAL_EXECUTION_V1 inputs and outputs.

These loaders rebuild exactly the inputs `evaluate_causal_execution.main` used (scored rows,
perp closes on the hourly grid, funding observations), reading the same files, without importing
`research/tcn_l24_final_2026/backtest.py` (that module rewrites `sys.path` at import time).
Nothing here writes anywhere.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from research.tcn_l24_final_2026 import causal_execution as causal
from research.xsec import futures

MAIN = Path(__file__).resolve().parents[3]
WT = Path("C:/Users/kamil/.codex/worktrees/50b8/thesis")
F1 = WT / "artifacts/forward1"
MONTHS = ["2026-09", "2026-10"]
PERP = (
    [MAIN / "data/raw/xsec2/klines", MAIN / "data/raw/holdout1/um_klines"]
    + [MAIN / f"data/raw/forward1/{m}/um_klines" for m in MONTHS]
    + [MAIN / "data/raw/forward1/2026-10/um_klines_rest_gapfill"]
)
FUND = [MAIN / "data/raw/xsec2/funding", MAIN / "data/raw/holdout1/funding"] + [
    MAIN / f"data/raw/forward1/{m}/funding" for m in MONTHS
]
START = pd.Timestamp("2026-01-01", tz="UTC")
END = pd.Timestamp("2026-11-01", tz="UTC")
GRID = pd.date_range(START, END, freq="h", inclusive="left", name="timestamp").as_unit("ns")
V1 = MAIN / "artifacts/TCN_L24_CAUSAL_EXECUTION_V1"
EQUITY = MAIN / "artifacts/tcn_l24_final_2026_equity1"
PREDICTIONS = EQUITY / "tcn_2026_predictions.parquet"


def available():
    needed = [PREDICTIONS, V1 / "causal_tcn/ledger.parquet", F1 / "panel_2026-10-01.parquet", *PERP[:2], *FUND[:2]]
    return all(p.exists() for p in needed)


@lru_cache(maxsize=1)
def panel():
    h1w = pd.read_parquet(MAIN / "data/processed/holdout1/warmup_features.parquet")
    h1 = pd.read_parquet(MAIN / "data/processed/holdout1/features.parquet")
    p = pd.read_parquet(F1 / "panel_2026-10-01.parquet")
    sep = p[p.index >= pd.Timestamp("2026-09-01", tz="UTC")]
    oc = pd.read_parquet(
        WT / "artifacts/forward_monthly_score_builder0/scores/2026-10/features.parquet"
    ).set_index("timestamp")
    oc = oc[[c for c in h1.columns if c in oc.columns]]
    return pd.concat([h1w, h1, sep, oc]).sort_index(kind="mergesort")


@lru_cache(maxsize=1)
def scored_tcn():
    """`evaluate_causal_execution.scored_inputs()['tcn']`."""
    tp = pd.read_parquet(PREDICTIONS, columns=["timestamp", "symbol", "score_TCN_L24"])
    return (
        tp.rename(columns={"score_TCN_L24": causal.PRED})
        .merge(
            panel().reset_index()[["timestamp", "symbol", "return_168h_rank"]],
            on=["timestamp", "symbol"],
            how="left",
            validate="one_to_one",
        )
        .set_index("timestamp")
        .sort_index(kind="mergesort")
        .dropna(subset=["return_168h_rank"])
    )


def observations(sources, symbol, columns, start=None):
    parts = [pd.read_parquet(s / f"{symbol}.parquet", columns=columns) for s in sources if (s / f"{symbol}.parquet").is_file()]
    if not parts:
        return None
    frame = pd.concat(parts)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
    frame = frame[frame.index < END]
    return frame if start is None else frame[frame.index >= start]


@lru_cache(maxsize=1)
def market():
    """(prices on GRID, funding observations) as `evaluate_causal_execution.market_inputs`."""
    symbols = sorted(set(scored_tcn().symbol))
    prices, funding = {}, {}
    for symbol in symbols:
        bars = observations(PERP, symbol, ["open", "high", "low", "close"], START)
        if bars is not None and len(bars):
            bars = futures.on_hourly_grid(bars, START, END)
            prices[symbol] = bars.close.reindex(GRID)
        rates = observations(FUND, symbol, ["last_funding_rate", "funding_interval_hours"])
        if rates is not None:
            funding[symbol] = rates
    return pd.DataFrame(prices, index=GRID), funding


def v1(name):
    return pd.read_parquet(V1 / "causal_tcn" / f"{name}.parquet")
