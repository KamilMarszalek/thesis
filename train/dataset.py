"""Rebuild causal feature windows and the separate, forward-looking training labels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant import features as ft
from train.archives import END, GRID_START, METRICS, membership, metrics

START = pd.Timestamp("2023-01-01", tz="UTC")
HORIZON = 72
STOP = END - (HORIZON + 1) * ft.HOUR
MIN_ASSETS = 20


@dataclass
class Dataset:
    values: np.ndarray
    windows: np.ndarray
    targets: np.ndarray
    rows: pd.DataFrame
    bounds: np.ndarray


def spot_panel(members: pd.DataFrame, directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two passes over the same hourly grids preserve the rolling history of each pair."""
    hours = pd.date_range(GRID_START, END, freq="h", inclusive="left")
    totals = np.full((len(hours), len(ft.SPANS)), np.nan)
    counts = np.zeros_like(totals, dtype=np.int32)
    grids = {}
    for symbol, days in members.groupby("symbol", sort=True):
        bars = pd.read_parquet(directory / f"{symbol}.parquet", columns=ft.FIELDS)
        wide = ft.hourly_grid(bars.loc[(bars.index >= GRID_START) & (bars.index < END)])
        if wide.empty:
            continue
        first = hours.get_loc(wide.index[0])
        span = slice(first, first + len(wide))
        turnover = days.set_index("date").median_quote_volume_30d.reindex(
            pd.Series(wide.index).dt.floor("D")
        )
        member = turnover.notna().to_numpy()
        returns = ft.endpoint_returns(wide)
        ft.add_peers(totals[span], counts[span], returns.to_numpy(), member)
        grids[symbol] = wide, span, turnover.to_numpy(), member

    parts = []
    closes = {}
    for symbol, (wide, span, volume, member) in grids.items():
        returns = ft.endpoint_returns(wide)
        factors = pd.DataFrame(
            ft.other_peers(totals[span], counts[span], returns.to_numpy(), member),
            index=wide.index,
            columns=list(ft.SPANS),
        )
        raw = ft.spot_values(wide, returns, factors, volume)
        keep = (
            member & wide.close.notna() & (wide.index >= START - (ft.SEQUENCE_LENGTH - 1) * ft.HOUR)
        )
        if keep.any():
            parts.append(raw.loc[keep].assign(symbol=symbol))
            closes[symbol] = wide.close
    panel = pd.concat(parts).rename_axis("timestamp").reset_index()
    panel["timestamp"] = panel.timestamp.dt.as_unit("ns")
    ranks = ft.rank_features(panel.sort_values(["timestamp", "symbol"], ignore_index=True))
    return ranks, pd.DataFrame(closes, index=hours[hours >= START])


def supported(mask: pd.Series, timestamps: pd.Series) -> pd.Series:
    return mask & (mask.groupby(timestamps, sort=False).transform("sum") >= MIN_ASSETS)


def delivery_weights() -> np.ndarray:
    """Normalize the linear exposure ramp after a one-hour entry delay."""
    exposure = np.arange(HORIZON, dtype=np.float64)
    return exposure / exposure.sum()


def labels(keys: pd.DataFrame, closes: pd.DataFrame) -> pd.Series:
    """Recenter each hourly return over complete paths before applying delivery weights."""
    stamps = keys.timestamp
    hours = closes.index.get_indexer(stamps)
    cols = closes.columns.get_indexer(keys.symbol)
    prices = closes.to_numpy()
    bad = np.zeros((len(prices) + 1, prices.shape[1]), dtype=np.int32)
    np.cumsum(~np.isfinite(prices), axis=0, out=bad[1:])
    # The original label support requires both t+72 and the delayed exit at t+73.
    # This condition must never enter feature ranking or window eligibility.
    candidates = np.flatnonzero((stamps >= START) & (stamps < STOP))
    h, c = hours[candidates], cols[candidates]
    if (h < 0).any() or (c < 0).any() or (h + HORIZON + 1 >= len(prices)).any():
        raise ValueError("Incomplete price grid for training labels")
    complete = bad[h + HORIZON + 1, c] == bad[h, c]
    valid = pd.Series(False, index=keys.index)
    valid.iloc[candidates] = complete & np.isfinite(prices[h + HORIZON + 1, c])
    rows = np.flatnonzero(supported(valid, stamps))
    h, c = hours[rows], cols[rows]
    target = np.zeros(len(rows))
    for step, weight in enumerate(delivery_weights()):
        returns = np.log(prices[h + step + 1, c] / prices[h + step, c])
        median = pd.Series(returns).groupby(h, sort=False).transform("median").to_numpy()
        target += weight * (returns - median)
    return pd.Series(target, index=rows)


def windows(keys: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Indices into the shared feature matrix. Missing hours break a sequence."""
    length = ft.SEQUENCE_LENGTH
    times = pd.DatetimeIndex(keys.timestamp).as_unit("ns").asi8
    finite = np.asarray(np.isfinite(values).all(axis=1))
    result = np.full((len(keys), length), -1, dtype=np.int32)
    for indices in keys.groupby("symbol", sort=False).indices.values():
        if len(indices) < length:
            continue
        blocks = np.lib.stride_tricks.sliding_window_view(indices, length)
        contiguous = times[blocks[:, -1]] - times[blocks[:, 0]] == (length - 1) * ft.HOUR.value
        good = blocks[contiguous & finite[blocks].all(axis=1)]
        result[good[:, -1]] = good
    return result


def prepare(
    daily: Path, hourly: Path, metric_dirs: list[Path], allow_changed_metrics: bool = False
) -> Dataset:
    print("Checking the original metrics archives", flush=True)
    macro = ft.macro_features(
        *(metrics(metric_dirs, symbol, allow_changed_metrics) for symbol in METRICS)
    )
    print("Building the daily universe and hourly spot ranks", flush=True)
    ranks, closes = spot_panel(membership(daily), hourly)
    keys = ranks[["timestamp", "symbol"]]
    print("Aligning lagged macro features and packing windows", flush=True)
    lagged = macro.reindex(pd.DatetimeIndex(keys.timestamp) - ft.MACRO_LAG_HOURS * ft.HOUR)
    values = np.column_stack((ranks[ft.SPOT_CHANNELS], lagged)).astype("<f4")
    indices = windows(keys, values)
    ready = supported(pd.Series(indices[:, 0] >= 0), keys.timestamp)
    print("Computing 72-hour labels", flush=True)
    raw = labels(keys, closes)
    # Winsorization was fitted before requiring a full temporal window.
    bounds = np.percentile(raw, [1, 99])
    selected = supported(ready & keys.index.isin(raw.index), keys.timestamp)
    rows = keys.loc[selected]
    targets = np.clip(raw.loc[rows.index].to_numpy(), *bounds).astype("<f4")
    return Dataset(values, indices[selected], targets, rows.reset_index(drop=True), bounds)
