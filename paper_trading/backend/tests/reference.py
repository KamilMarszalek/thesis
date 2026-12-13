"""Read-only access to the archived TCN_L24_CAUSAL_EXECUTION_V1 inputs and outputs.

These loaders rebuild the inputs the V1 evaluation used (scored rows, perp closes on the hourly
grid, funding observations) from the same files under PT_DATA_ROOT. Nothing here writes anywhere.
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from paper_trading.settings import DATA_ROOT

from paper_trading import APP_ROOT
from quant.nat import not_nat
from quant.no_trade_band import VOL_BAND_LAG_HOURS, VOL_BAND_WINDOW_HOURS

MAIN = DATA_ROOT
WT = Path(os.environ.get("PT_REFERENCE_WORKTREE") or MAIN)
F1 = WT / "artifacts/forward1"
MONTHS = ["2026-09", "2026-10"]
SPOT = [MAIN / "data/raw/xsec1/spot_1h", MAIN / "data/raw/holdout1/spot_1h"] + [
    MAIN / f"data/raw/forward1/{m}/spot_1h" for m in MONTHS
]
PERP = (
    [MAIN / "data/raw/xsec2/klines", MAIN / "data/raw/holdout1/um_klines"]
    + [MAIN / f"data/raw/forward1/{m}/um_klines" for m in MONTHS]
    + [MAIN / "data/raw/forward1/2026-10/um_klines_rest_gapfill"]
)
FUND = [MAIN / "data/raw/xsec2/funding", MAIN / "data/raw/holdout1/funding"] + [
    MAIN / f"data/raw/forward1/{m}/funding" for m in MONTHS
]
START = not_nat(pd.Timestamp("2026-01-01", tz="UTC"))
END = not_nat(pd.Timestamp("2026-11-01", tz="UTC"))
GRID = pd.date_range(START, END, freq="h", inclusive="left", name="timestamp").as_unit("ns")
V1 = MAIN / "artifacts/TCN_L24_CAUSAL_EXECUTION_V1"
EQUITY = MAIN / "artifacts/tcn_l24_final_2026_equity1"
PREDICTIONS = EQUITY / "tcn_2026_predictions.parquet"
MODEL_PACKAGE = str(APP_ROOT / "model_packages" / "tcn_l24_repaired_final_pre2026")


def available():
    needed = [
        PREDICTIONS,
        V1 / "causal_tcn/ledger.parquet",
        F1 / "panel_2026-10-01.parquet",
        *PERP[:2],
        *FUND[:2],
    ]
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
        tp.rename(columns={"score_TCN_L24": "score"})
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
    parts = [
        pd.read_parquet(s / f"{symbol}.parquet", columns=columns)
        for s in sources
        if (s / f"{symbol}.parquet").is_file()
    ]
    if not parts:
        return None
    frame = pd.concat(parts)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
    frame = frame[frame.index < END]
    return frame if start is None else frame[frame.index >= start]


@lru_cache(maxsize=2)
def market(start=START):
    """(closes on the hourly grid [start, END), funding observations), as V1's `market_inputs` loaded them."""
    grid = pd.date_range(start, END, freq="h", inclusive="left", name="timestamp").as_unit("ns")
    symbols = sorted(set(scored_tcn().symbol))
    prices, funding = {}, {}
    for symbol in symbols:
        bars = observations(PERP, symbol, ["open", "high", "low", "close"], start)
        if bars is not None and len(bars):
            bars = on_hourly_grid(bars, start, END)
            prices[symbol] = bars.close.reindex(grid)
        rates = observations(FUND, symbol, ["last_funding_rate", "funding_interval_hours"])
        if rates is not None:
            funding[symbol] = rates
    return pd.DataFrame(prices, index=grid), funding


@lru_cache(maxsize=2)
def spot_market(start=START):
    """Hourly spot closes across all archived spot pairs for volatility-scaled no-trade banding."""
    lo = not_nat(pd.Timestamp(start)) - pd.Timedelta(
        hours=VOL_BAND_WINDOW_HOURS + VOL_BAND_LAG_HOURS
    )
    grid = pd.date_range(lo, END, freq="h", inclusive="left", name="timestamp").as_unit("ns")
    symbols = sorted({p.stem for d in SPOT if d.is_dir() for p in d.glob("*.parquet")})
    closes = {}
    for symbol in symbols:
        bars = observations(SPOT, symbol, ["open", "high", "low", "close"], lo)
        if bars is not None and len(bars):
            bars = on_hourly_grid(bars, lo, END)
            if bars is not None:
                closes[symbol] = bars.close.reindex(grid)
    return pd.DataFrame(closes, index=grid)


def on_hourly_grid(bars, start, end):
    """Perp bars on the unbroken hourly clock, with malformed prices removed (as the V1 loader)."""
    bars = bars[(bars.index >= start) & (bars.index < end)]
    if bars.empty:
        return None
    wide = bars.reindex(pd.date_range(bars.index.min(), bars.index.max(), freq="h", tz="UTC"))
    price = wide[["open", "high", "low", "close"]]
    wide.loc[(~np.isfinite(price) | (price <= 0)).any(axis=1), ["open", "high", "low", "close"]] = (
        np.nan
    )
    return wide


def v1(name):
    return pd.read_parquet(V1 / "causal_tcn" / f"{name}.parquet")
