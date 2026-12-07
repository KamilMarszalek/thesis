"""Hourly mark-to-market execution and turnover-capped book rebalancing.

Operates on unit reference capital (1.0 = full sleeve capital):
  1. Carried positions are marked to the current bar close and earn price P&L.
  2. Any held asset missing a valid current price is force-exited at its last known mark
     (outside the turnover budget, paying the one-way fee).
  3. Remaining tradable gaps toward `desired` target weights are scaled uniformly by `alpha <= 1`
     so discretionary turnover stays within `HOURLY_TURNOVER_CAP` (24 one-way turns/year).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.funding import COMPLETE, ObservedFunding

HOURLY_TURNOVER_CAP = 24 / 8760
ONE_WAY_FEE = 0.0015
EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class TrackedHour:
    """Arrays and aggregate diagnostics for a single hourly rebalance step."""

    previous_mark: np.ndarray
    last: np.ndarray
    tradable: np.ndarray
    stranded: np.ndarray
    forced: np.ndarray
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


def track_hour(
    quantity: np.ndarray, last: np.ndarray, desired: np.ndarray, current: np.ndarray
) -> TrackedHour:
    """Advance portfolio quantities across one hourly bar close on unit reference capital.

    Args:
        quantity: Position sizes carried into the bar (in asset units per 1.0 capital).
        last: Last valid mark price per symbol (NaN if never marked).
        desired: Target signed portfolio weights for this bar.
        current: Current bar close prices (NaN or <= 0 where unavailable).
    """
    current = np.asarray(current, dtype=np.float64)
    target = np.asarray(desired, dtype=np.float64)
    previous_quantity = np.asarray(quantity, dtype=np.float64)
    previous_mark = np.asarray(last, dtype=np.float64)
    if not current.shape == target.shape == previous_quantity.shape == previous_mark.shape:
        raise ValueError("Execution input arrays must share the same shape")

    tradable = np.isfinite(current) & (current > 0)
    last = np.where(tradable, current, previous_mark)
    mark = np.where(np.isfinite(last), last, 0.0)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            moved = np.zeros_like(mark)
            np.subtract(mark, previous_mark, out=moved, where=np.isfinite(previous_mark))
            price_pnl = float(previous_quantity @ moved)

            notional = previous_quantity * mark
            stranded = (~tradable) & (previous_quantity != 0)
            forced = np.where(stranded, -notional, 0.0)
            forced_turnover = float(np.abs(notional[stranded]).sum())
            quantity = np.where(stranded, 0.0, previous_quantity)
            notional = quantity * mark
            pre_gross = float(np.abs(notional).sum())

            gap = np.where(tradable, target - notional, 0.0)
            wanted = float(np.abs(gap).sum())
            alpha = 1.0 if wanted <= HOURLY_TURNOVER_CAP else HOURLY_TURNOVER_CAP / wanted
            trade = alpha * gap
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
        np.any(stranded & (forced == 0))
        or np.any((trade != 0) & (change == 0))
        or np.any((quantity != 0) & (post == 0))
    ):
        raise ValueError("Floating-point underflow erased a non-zero quantity or notional")

    return TrackedHour(
        previous_mark=previous_mark,
        last=last,
        tradable=tradable,
        stranded=stranded,
        forced=forced,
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
    one_way_fee: float = ONE_WAY_FEE,
) -> pd.DataFrame:
    """Batch-simulate the hourly tracked book from a flat start across `desired.index`.

    Args:
        desired: Wide DataFrame `[hours x symbols]` of target weights.
        prices: Wide DataFrame of bar closes aligned to `desired` (NaN where unobservable).
        funding: Optional `ObservedFunding` for perpetual funding settlements.
        one_way_fee: Fee applied per unit of turnover (default `ONE_WAY_FEE`).

    Returns:
        Hourly ledger DataFrame indexed by `timestamp` with P&L, costs, funding, and exposure.
    """
    symbols = list(desired.columns)
    grid = pd.DatetimeIndex(desired.index).as_unit("ns")
    aligned_prices = prices.reindex(index=grid, columns=symbols).to_numpy(dtype=np.float64)
    aligned_desired = desired.to_numpy(dtype=np.float64)

    quantity = np.zeros(len(symbols), dtype=np.float64)
    last = np.full(len(symbols), np.nan, dtype=np.float64)

    steps: list[TrackedHour] = []
    carried_rows = np.zeros((len(grid), len(symbols)), dtype=np.float64)
    for i in range(len(grid)):
        carried_rows[i] = np.where(np.isfinite(last), quantity * last, 0.0)
        hour = track_hour(quantity, last, aligned_desired[i], aligned_prices[i])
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
                "longs": int((hour.post > 0).sum()),
                "shorts": int((hour.post < 0).sum()),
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
