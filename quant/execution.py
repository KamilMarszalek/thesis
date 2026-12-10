"""Hourly mark-to-market execution with causal volatility-scaled no-trade band and turnover cap.

Implements the audited `C2_BAND_B05` execution layer on unit reference capital (1.0 = full sleeve):
  1. Carried positions are marked to the current bar close and earn price P&L.
  2. Any held asset missing a valid current price is force-exited at its last known mark
     (outside the turnover budget, paying the one-way fee).
  3. A causal `R3_VOL_CM` volatility-scaled no-trade band (`k = 0.5`) centered on `desired`
     suppresses low-value churn while leaving full exits (`desired == 0`) unbanded:
         band[i] = 0                                               if desired[i] == 0
                 = band_k * mean(|desired != 0|) * rel_vol[r, i]   otherwise
     where `rel_vol[r, i] = sigma_168h(r - 2h, i) / median_168h(r - 2h)` uses strictly prior
     hourly spot closes up to `r - 2h` across active spot symbols (falling back to `1.0`).
  4. Remaining tradable gaps to the band edge are scaled uniformly by `alpha <= 1` so discretionary
     turnover stays within `HOURLY_TURNOVER_CAP` (12 one-way turns/year).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.funding import COMPLETE, ObservedFunding

HOURLY_TURNOVER_CAP = 12 / 8760
NO_TRADE_BAND_K = 0.5
VOL_BAND_WINDOW_HOURS = 168
VOL_BAND_MIN_PERIODS = 120
VOL_BAND_LAG_HOURS = 2
BAND_GAP_EPSILON = 1e-15
ONE_WAY_FEE = 0.0015
EPSILON = 1e-12

_HOUR = pd.Timedelta(hours=1)
_VOL_CHUNK_ROWS = 64


@dataclass(frozen=True, slots=True)
class TrackedHour:
    """Arrays and aggregate diagnostics for a single hourly rebalance step."""

    previous_mark: np.ndarray
    last: np.ndarray
    tradable: np.ndarray
    stranded: np.ndarray
    forced: np.ndarray
    band: np.ndarray
    gap: np.ndarray
    trade: np.ndarray
    quantity: np.ndarray
    post: np.ndarray
    price_pnl: float
    forced_turnover: float
    discretionary_turnover: float
    desired_turnover: float
    alpha: float
    pre_gross: float
    gross: float
    net: float
    largest: float
    tracking_error: float

    @property
    def turnover(self) -> float:
        return self.discretionary_turnover + self.forced_turnover


def _mean_abs_nonzero(values: np.ndarray) -> float:
    nonzero = np.abs(values[values != 0.0])
    return float(nonzero.mean()) if nonzero.size > 0 else 0.0


def band_gap(
    pre: np.ndarray,
    target: np.ndarray,
    tradable: np.ndarray,
    vol_multiplier: np.ndarray | None = None,
    *,
    band_k: float = NO_TRADE_BAND_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(band, gap)` for the causal `R3_VOL_CM` volatility-scaled no-trade band.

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

    book_grid = pd.DatetimeIndex(grid)
    if book_grid.tz is None:
        book_grid = book_grid.tz_localize("UTC")
    else:
        book_grid = book_grid.tz_convert("UTC")
    book_grid = book_grid.as_unit("ns")
    target_symbols = list(symbols)

    if len(book_grid) == 0 or len(target_symbols) == 0:
        return pd.DataFrame(index=book_grid, columns=target_symbols, dtype=np.float64)
    if spot_closes is None or spot_closes.empty or len(spot_closes.columns) == 0:
        return pd.DataFrame(1.0, index=book_grid, columns=target_symbols, dtype=np.float64)

    closes = spot_closes
    idx = pd.DatetimeIndex(closes.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    idx = idx.as_unit("ns")
    if not idx.is_unique or not idx.is_monotonic_increasing:
        closes = closes.copy()
        closes.index = idx
        closes = closes.loc[~closes.index.duplicated(keep="first")].sort_index(kind="stable")
    else:
        closes = closes.set_axis(idx, axis="index")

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
    col_pos = aligned.columns.get_indexer(target_symbols)
    present_mask = col_pos >= 0
    present_cols = col_pos[present_mask]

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
        f_blk = f_view[k_idx]  # [m, n_all_syms, window_hours]
        s_blk = s_view[k_idx]
        active_blk = valid_px[pos_chunk[valid_rows]]  # [m, n_all_syms]

        cnt = f_blk.sum(axis=2)
        ok = active_blk & (cnt >= min_periods)
        vol = np.full(ok.shape, np.nan, dtype=np.float64)
        if np.any(ok):
            denom = np.where(ok, cnt, 1)
            mean = s_blk.sum(axis=2) / denom
            diff = (s_blk - mean[:, :, None]) * f_blk
            ss = np.einsum("ijk,ijk->ij", diff, diff)
            var = np.where(ok, ss / np.where(ok, cnt - 1, 1), np.nan)
            vol = np.where(ok, np.sqrt(np.maximum(var, 0.0)), np.nan)

        has_any = np.isfinite(vol).any(axis=1)
        med = np.full(len(valid_rows), np.nan, dtype=np.float64)
        if np.any(has_any):
            med[has_any] = np.nanmedian(vol[has_any], axis=1)

        if present_cols.size > 0:
            sig = vol[:, present_cols]
            med_col = med[:, None]
            ok_rel = np.isfinite(sig) & (sig > 0.0) & np.isfinite(med_col) & (med_col > 0.0)
            rel = np.where(ok_rel, sig / np.where(ok_rel, med_col, 1.0), 1.0)
            out[np.ix_(start + valid_rows, np.flatnonzero(present_mask))] = rel

    return pd.DataFrame(out, index=book_grid, columns=target_symbols, dtype=np.float64)


def track_hour(
    quantity: np.ndarray,
    last: np.ndarray,
    desired: np.ndarray,
    current: np.ndarray,
    vol_multiplier: np.ndarray | None = None,
    *,
    band_k: float = NO_TRADE_BAND_K,
    hourly_turnover_cap: float = HOURLY_TURNOVER_CAP,
) -> TrackedHour:
    """Advance portfolio quantities across one hourly bar close on unit reference capital.

    Args:
        quantity: Position sizes carried into the bar (in asset units per 1.0 capital).
        last: Last valid mark price per symbol (NaN if never marked).
        desired: Target signed portfolio weights for this bar.
        current: Current bar close prices (NaN or <= 0 where unavailable).
        vol_multiplier: Optional causal relative spot volatility multipliers at `r - 2h`
            (defaults to `1.0` per symbol when omitted or non-positive/NaN).
        band_k: Half-band width multiplier for `R3_VOL_CM` (default `NO_TRADE_BAND_K = 0.5`;
            pass `0.0` for unbanded legacy execution).
        hourly_turnover_cap: Discretionary hourly one-way turnover cap
            (default `HOURLY_TURNOVER_CAP = 12 / 8760`).
    """
    current = np.asarray(current, dtype=np.float64)
    target = np.asarray(desired, dtype=np.float64)
    previous_quantity = np.asarray(quantity, dtype=np.float64)
    previous_mark = np.asarray(last, dtype=np.float64)
    if not current.shape == target.shape == previous_quantity.shape == previous_mark.shape:
        raise ValueError("Execution input arrays must share the same shape")
    if not np.isfinite(hourly_turnover_cap) or hourly_turnover_cap < 0.0:
        raise ValueError("hourly_turnover_cap must be finite and non-negative")

    tradable = np.isfinite(current) & (current > 0.0)
    last = np.where(tradable, current, previous_mark)
    mark = np.where(np.isfinite(last), last, 0.0)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            moved = np.zeros_like(mark)
            np.subtract(mark, previous_mark, out=moved, where=np.isfinite(previous_mark))
            price_pnl = float(previous_quantity @ moved)

            notional = previous_quantity * mark
            stranded = (~tradable) & (previous_quantity != 0.0)
            forced = np.where(stranded, -notional, 0.0)
            forced_turnover = float(np.abs(notional[stranded]).sum())
            quantity = np.where(stranded, 0.0, previous_quantity)
            notional = quantity * mark
            pre_gross = float(np.abs(notional).sum())

            band, gap = band_gap(notional, target, tradable, vol_multiplier, band_k=band_k)
            wanted = float(np.abs(gap).sum())
            if hourly_turnover_cap <= 0.0 or wanted <= 0.0:
                alpha = 0.0 if hourly_turnover_cap <= 0.0 else 1.0
                trade = np.zeros_like(gap)
            else:
                alpha = 1.0 if wanted <= hourly_turnover_cap else hourly_turnover_cap / wanted
                trade = alpha * gap
            traded = float(np.abs(trade).sum())
            if traded > hourly_turnover_cap and hourly_turnover_cap > 0.0:
                trade = trade * (hourly_turnover_cap / traded)
                traded = float(np.abs(trade).sum())

            change = np.zeros_like(trade)
            np.divide(trade, mark, out=change, where=tradable)
            quantity = quantity + change
            post = quantity * mark
            gross = float(np.abs(post).sum())
            net = float(post.sum())
            largest = float(np.abs(post).max(initial=0.0))
            tracking_error = float(np.abs(target - post).sum())
    except FloatingPointError as exc:
        raise ValueError("Non-finite execution state encountered during hourly rebalance") from exc

    if (
        np.any(stranded & (forced == 0.0))
        or np.any((trade != 0.0) & (change == 0.0))
        or np.any((quantity != 0.0) & (post == 0.0))
    ):
        raise ValueError("Floating-point underflow erased a non-zero quantity or notional")

    return TrackedHour(
        previous_mark=previous_mark,
        last=last,
        tradable=tradable,
        stranded=stranded,
        forced=forced,
        band=band,
        gap=gap,
        trade=trade,
        quantity=quantity,
        post=post,
        price_pnl=price_pnl,
        forced_turnover=forced_turnover,
        discretionary_turnover=traded,
        desired_turnover=wanted,
        alpha=alpha,
        pre_gross=pre_gross,
        gross=gross,
        net=net,
        largest=largest,
        tracking_error=tracking_error,
    )


def replay_book(
    desired: pd.DataFrame,
    prices: pd.DataFrame,
    funding: ObservedFunding | None = None,
    *,
    spot_closes: pd.DataFrame | None = None,
    vol_multipliers: pd.DataFrame | None = None,
    one_way_fee: float = ONE_WAY_FEE,
    band_k: float = NO_TRADE_BAND_K,
    hourly_turnover_cap: float = HOURLY_TURNOVER_CAP,
) -> pd.DataFrame:
    """Batch-simulate the hourly tracked book from a flat start across `desired.index`.

    Args:
        desired: Wide DataFrame `[hours x symbols]` of target weights.
        prices: Wide DataFrame of bar closes aligned to `desired` (NaN where unobservable).
        funding: Optional `ObservedFunding` for perpetual funding settlements.
        spot_closes: Optional wide DataFrame `[hours x all_spot_symbols]` of hourly spot closes
            used to compute causal `r - 2h` relative volatility multipliers for `R3_VOL_CM`.
        vol_multipliers: Optional precomputed `[hours x symbols]` relative volatility multipliers
            (mutually exclusive with `spot_closes`).
        one_way_fee: Fee applied per unit of turnover (default `ONE_WAY_FEE`).
        band_k: Half-band width multiplier (default `NO_TRADE_BAND_K = 0.5`; `0.0` disables band).
        hourly_turnover_cap: Discretionary hourly turnover cap (default `HOURLY_TURNOVER_CAP`).

    Returns:
        Hourly ledger DataFrame indexed by `timestamp` with P&L, costs, funding, and exposure.
    """
    if spot_closes is not None and vol_multipliers is not None:
        raise ValueError("Pass at most one of spot_closes or vol_multipliers")

    symbols = list(desired.columns)
    grid = pd.DatetimeIndex(desired.index).as_unit("ns")
    aligned_prices = prices.reindex(index=grid, columns=symbols).to_numpy(dtype=np.float64)
    aligned_desired = desired.to_numpy(dtype=np.float64)

    aligned_vol: np.ndarray | None = None
    if band_k > 0.0:
        if vol_multipliers is not None:
            raw_vol = vol_multipliers.reindex(index=grid, columns=symbols).to_numpy(
                dtype=np.float64
            )
            aligned_vol = np.where(np.isfinite(raw_vol) & (raw_vol > 0.0), raw_vol, 1.0)
        elif spot_closes is not None:
            aligned_vol = spot_vol_multipliers(spot_closes, grid, symbols).to_numpy(
                dtype=np.float64
            )

    quantity = np.zeros(len(symbols), dtype=np.float64)
    last = np.full(len(symbols), np.nan, dtype=np.float64)

    steps: list[TrackedHour] = []
    carried_rows = np.zeros((len(grid), len(symbols)), dtype=np.float64)
    for i in range(len(grid)):
        carried_rows[i] = np.where(np.isfinite(last), quantity * last, 0.0)
        vol_row = None if aligned_vol is None else aligned_vol[i]
        hour = track_hour(
            quantity,
            last,
            aligned_desired[i],
            aligned_prices[i],
            vol_row,
            band_k=band_k,
            hourly_turnover_cap=hourly_turnover_cap,
        )
        steps.append(hour)
        quantity, last = hour.quantity, hour.last

    if funding is not None and len(grid):
        funding_matrix = funding.funding(carried_rows, grid, symbols)
        known_matrix = funding.coverage(symbols, grid) == COMPLETE
    else:
        funding_matrix = np.zeros_like(carried_rows)
        known_matrix = np.ones((len(grid), len(symbols)), dtype=bool)

    rows = []
    for i, (stamp, hour) in enumerate(zip(grid, steps, strict=True)):
        cost = -one_way_fee * hour.turnover
        funding_cash = float(funding_matrix[i].sum())
        unknown_gross = float(np.where(known_matrix[i], 0.0, np.abs(carried_rows[i])).sum())
        complete = not bool(((~known_matrix[i]) & (np.abs(carried_rows[i]) > EPSILON)).any())
        net_return = hour.price_pnl + funding_cash + cost
        target = aligned_desired[i]
        rows.append(
            {
                "timestamp": stamp,
                "price": hour.price_pnl,
                "funding": funding_cash,
                "cost": cost,
                "traded": hour.turnover,
                "forced_traded": hour.forced_turnover,
                "forced_exits": int(hour.stranded.sum()),
                "alpha": hour.alpha,
                "pre_gross": hour.pre_gross,
                "desired_turnover": hour.desired_turnover,
                "gross": hour.gross,
                "net": hour.net,
                "longs": int((hour.post > 0.0).sum()),
                "shorts": int((hour.post < 0.0).sum()),
                "largest": hour.largest,
                "tracking_error": hour.tracking_error,
                "stale_gross": float(np.abs(hour.post[~hour.tradable]).sum()),
                "filled_orders": int((np.abs(hour.trade) > EPSILON).sum()),
                "blocked_orders": int(((~hour.tradable) & (np.abs(target) > EPSILON)).sum()),
                "funding_unknown_gross": unknown_gross,
                "funding_complete": complete,
                "net_return": net_return,
                "net_return_complete": net_return if complete else np.nan,
                "cash": 1.0 - hour.gross,
            }
        )
    return pd.DataFrame(rows).set_index("timestamp")
