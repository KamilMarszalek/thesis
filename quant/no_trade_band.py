"""Causal volatility-scaled no-trade band for hourly portfolio rebalancing.

Suppresses low-value churn around non-zero target weights while leaving full exits unbanded:
    band[i] = 0                                               if target[i] == 0
            = band_k * mean(|target != 0|) * rel_vol[r, i]    otherwise

where `rel_vol[r, i] = sigma_168h(r - 2h, i) / median_168h(r - 2h)` is the symbol's trailing
hourly log-return volatility divided by the active cross-sectional median, computed strictly
from prior spot closes up to `r - 2h` (falling back to `1.0` when unavailable).
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant.nat import not_nat

NO_TRADE_BAND_K = 0.5
VOL_BAND_WINDOW_HOURS = 168
VOL_BAND_MIN_PERIODS = 120
VOL_BAND_LAG_HOURS = 2
BAND_GAP_EPSILON = 1e-15

_HOUR = not_nat(pd.Timedelta(hours=1))
_VOL_CHUNK_ROWS = 64


def _mean_abs_nonzero(values: np.ndarray) -> float:
    nonzero = np.abs(values[values != 0.0])
    return float(nonzero.mean()) if nonzero.size > 0 else 0.0


def _utc_ns_index(values: pd.Index) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(values)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    return index.as_unit("ns")


def _chunk_relative_vol(
    finite_block: np.ndarray,
    safe_block: np.ndarray,
    active_block: np.ndarray,
    present_cols: np.ndarray,
    min_periods: int,
) -> np.ndarray:
    """Evaluate per-window sample std (`ddof=1`) relative to the active cross-sectional median."""
    count = finite_block.sum(axis=2)
    ok = active_block & (count >= min_periods)
    vol = np.full(ok.shape, np.nan, dtype=np.float64)
    if np.any(ok):
        denom = np.where(ok, count, 1)
        mean = safe_block.sum(axis=2) / denom
        diff = (safe_block - mean[:, :, None]) * finite_block
        ss = np.einsum("ijk,ijk->ij", diff, diff)
        var = np.where(ok, ss / np.where(ok, count - 1, 1), np.nan)
        vol = np.where(ok, np.sqrt(np.maximum(var, 0.0)), np.nan)

    has_any = np.isfinite(vol).any(axis=1)
    median = np.full(len(active_block), np.nan, dtype=np.float64)
    if np.any(has_any):
        median[has_any] = np.nanmedian(vol[has_any], axis=1)

    sig = vol[:, present_cols]
    median_col = median[:, None]
    ok_rel = np.isfinite(sig) & (sig > 0.0) & np.isfinite(median_col) & (median_col > 0.0)
    return np.where(ok_rel, sig / np.where(ok_rel, median_col, 1.0), 1.0)


def band_gap(
    pre: np.ndarray,
    target: np.ndarray,
    tradable: np.ndarray,
    vol_multiplier: np.ndarray | None = None,
    *,
    band_k: float = NO_TRADE_BAND_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(band, gap)` for the volatility-scaled no-trade band.

    When `band_k == 0.0`, `band` is all zeros and `gap = where(tradable, target - pre, 0.0)`.
    When `target[i] == 0.0`, `band[i] = 0.0` so full exits are never blocked by the band.
    """
    pre_arr = np.asarray(pre, dtype=np.float64)
    target_arr = np.asarray(target, dtype=np.float64)
    tradable_arr = np.asarray(tradable, dtype=bool)
    if not pre_arr.shape == target_arr.shape == tradable_arr.shape:
        raise ValueError("Band inputs must share the same shape")
    if not np.isfinite(band_k) or band_k < 0.0:
        raise ValueError("band_k must be finite and non-negative")

    if band_k == 0.0:
        band = np.zeros_like(target_arr)
        gap = np.where(tradable_arr, target_arr - pre_arr, 0.0)
        return band, gap

    if vol_multiplier is None:
        rel_vol = np.ones_like(target_arr)
    else:
        raw = np.asarray(vol_multiplier, dtype=np.float64)
        if raw.shape != target_arr.shape:
            raise ValueError("vol_multiplier must share the same shape as target")
        rel_vol = np.where(np.isfinite(raw) & (raw > 0.0), raw, 1.0)

    mean_abs = _mean_abs_nonzero(target_arr)
    band = np.where(target_arr == 0.0, 0.0, band_k * mean_abs * rel_vol)
    edge = target_arr + np.clip(pre_arr - target_arr, -band, band)
    gap = np.where(tradable_arr, edge - pre_arr, 0.0)
    gap = np.where(np.abs(gap) > BAND_GAP_EPSILON, gap, 0.0)
    return band, gap


def spot_vol_multipliers(
    spot_closes: pd.DataFrame | None,
    grid: pd.DatetimeIndex,
    symbols: Sequence[str],
    *,
    window_hours: int = VOL_BAND_WINDOW_HOURS,
    min_periods: int = VOL_BAND_MIN_PERIODS,
    lag_hours: int = VOL_BAND_LAG_HOURS,
) -> pd.DataFrame:
    """Compute causal relative spot volatility multipliers `sigma(r - lag) / median(r - lag)`.

    Causality & invariance guarantees:
      1. Multiplier for book bar `r` uses ONLY spot closes in `[r - lag - window, r - lag]`.
         Bars after `max(grid) - lag` are physically excluded before any arithmetic runs.
      2. A symbol must have a finite positive spot close AT `r - lag` (active bar) AND at least
         `min_periods` finite hourly log returns in the `window_hours` window to enter its own
         volatility or the cross-sectional active-market median.
      3. Sample standard deviation (`ddof=1`) is evaluated directly per window (no incremental
         running accumulator), guaranteeing bitwise identical results between 1-hour live slices
         and multi-month batch grids.
      4. Missing or non-positive symbol/median volatilities fall back cleanly to `1.0`.
    """
    if window_hours < 2:
        raise ValueError("window_hours must be at least 2")
    if min_periods < 2 or min_periods > window_hours:
        raise ValueError("min_periods must be in [2, window_hours]")
    if lag_hours < 1:
        raise ValueError("lag_hours must be at least 1")

    book_grid = _utc_ns_index(grid)
    target_symbols = list(symbols)

    if len(book_grid) == 0 or len(target_symbols) == 0:
        return pd.DataFrame(index=book_grid, columns=target_symbols, dtype=np.float64)
    if spot_closes is None or spot_closes.empty or len(spot_closes.columns) == 0:
        return pd.DataFrame(1.0, index=book_grid, columns=target_symbols, dtype=np.float64)

    idx = _utc_ns_index(spot_closes.index)
    if not idx.is_unique or not idx.is_monotonic_increasing:
        closes = spot_closes.copy()
        closes.index = idx
        closes = closes.loc[~closes.index.duplicated(keep="first")].sort_index(kind="stable")
    else:
        closes = spot_closes.set_axis(idx, axis="index")

    col_pos = closes.columns.get_indexer(target_symbols)
    present_mask = col_pos >= 0
    present_cols = col_pos[present_mask]
    if present_cols.size == 0:
        return pd.DataFrame(1.0, index=book_grid, columns=target_symbols, dtype=np.float64)

    lag_grid = book_grid - lag_hours * _HOUR
    min_needed = lag_grid.min() - window_hours * _HOUR
    max_lag = lag_grid.max()
    full_grid = pd.date_range(min_needed, max_lag, freq="h", tz="UTC").as_unit("ns")

    # Physically slice/reindex to [min_needed, max_lag] on an unbroken hourly UTC grid.
    aligned = closes.reindex(index=full_grid)
    arr = aligned.to_numpy(dtype=np.float64, copy=False)
    valid_px = np.isfinite(arr) & (arr > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_px = np.log(np.where(valid_px, arr, np.nan))
    log_ret = log_px[1:] - log_px[:-1]  # length = len(full_grid) - 1; row k ends at full_grid[k+1]
    finite_lr = np.isfinite(log_ret)
    safe_lr = np.where(finite_lr, log_ret, 0.0)

    # Zero-copy sliding views: view[k] covers log_ret[k : k + window_hours]
    # ending at full_grid[k + window_hours].
    f_view = np.lib.stride_tricks.sliding_window_view(finite_lr, window_hours, axis=0)
    s_view = np.lib.stride_tricks.sliding_window_view(safe_lr, window_hours, axis=0)

    lag_pos = full_grid.get_indexer(lag_grid)
    present_out_cols = np.flatnonzero(present_mask)
    out = np.ones((len(book_grid), len(target_symbols)), dtype=np.float64)
    n_rows = len(book_grid)
    for start in range(0, n_rows, _VOL_CHUNK_ROWS):
        end = min(n_rows, start + _VOL_CHUNK_ROWS)
        pos_chunk = lag_pos[start:end]
        on_grid = pos_chunk >= window_hours
        if not np.any(on_grid):
            continue

        valid_rows = np.flatnonzero(on_grid)
        k_idx = pos_chunk[valid_rows] - window_hours
        out[np.ix_(start + valid_rows, present_out_cols)] = _chunk_relative_vol(
            f_view[k_idx],
            s_view[k_idx],
            valid_px[pos_chunk[valid_rows]],
            present_cols,
            min_periods,
        )

    return pd.DataFrame(out, index=book_grid, columns=target_symbols, dtype=np.float64)
