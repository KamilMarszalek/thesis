"""Stateful hourly paper-trading book backed by `quant.execution.track_hour` and `quant.funding`.

Maintains an append-only symbol roster and serializable position state across restarts.
Every step delegates mark-to-market P&L, forced exits of unpriced holdings, causal volatility-scaled
no-trade banding, and turnover-capped rebalancing to `quant.execution.track_hour`, and books
funding settlements in `(C_{u-1}, C_u]` via `ObservedFunding`.

Units: all quantities and notionals are fractions of the sleeve's unit reference capital (1.0).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd

from quant.execution import (
    HOURLY_TURNOVER_CAP,
    ONE_WAY_FEE,
    track_hour,
)
from quant.funding import COMPLETE, ObservedFunding
from quant.nat import not_nat
from quant.no_trade_band import NO_TRADE_BAND_K, band_gap

EPSILON = 1e-12
BUDGET = HOURLY_TURNOVER_CAP


@dataclass
class StepResult:
    stamp: pd.Timestamp
    row: dict[str, Any]  # ledger row
    symbols: list
    desired: np.ndarray
    pre: np.ndarray  # carried quantity at this step's mark, before forced exits and trades
    forced: np.ndarray  # forced-exit notional (signed)
    gap: np.ndarray  # band-adjusted discretionary trade gap (signed; 0 inside band or untradable)
    fills: np.ndarray  # discretionary traded notional (signed)
    blocked: np.ndarray  # desired/banded gap that could not trade (no valid price or catch-up)
    post: np.ndarray  # notional after trading
    quantity: np.ndarray
    mark: np.ndarray
    tradable: np.ndarray
    carried: np.ndarray  # notional carried into this step at the previous mark (funding base)
    funding_by_symbol: np.ndarray
    funding_known: np.ndarray


class PaperBook:
    """Persistent quantities and last valid marks per symbol (append-only roster)."""

    def __init__(
        self,
        symbols: Iterable[str] = (),
        budget: float = BUDGET,
        cost_one_way: float = ONE_WAY_FEE,
        band_k: float = NO_TRADE_BAND_K,
    ) -> None:
        if (
            budget != HOURLY_TURNOVER_CAP
            or cost_one_way != ONE_WAY_FEE
            or band_k != NO_TRADE_BAND_K
        ):
            raise ValueError(
                "PaperBook must match quant.execution turnover cap, band_k, and fee constants"
            )
        self.symbols = list(symbols)
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.quantity = np.zeros(len(self.symbols))
        self.last = np.full(len(self.symbols), np.nan)
        self.budget = float(budget)
        self.cost_one_way = float(cost_one_way)
        self.band_k = float(band_k)
        self.steps = 0
        self.last_stamp = None

    # ---------------------------------------------------------------- state
    def register(self, symbols: Iterable[str]) -> None:
        new = [s for s in symbols if s not in self.index]
        for s in new:
            self.index[s] = len(self.symbols)
            self.symbols.append(s)
        if new:
            self.quantity = np.concatenate([self.quantity, np.zeros(len(new))])
            self.last = np.concatenate([self.last, np.full(len(new), np.nan)])

    def state(self) -> dict[str, Any]:
        return {
            "symbols": list(self.symbols),
            "quantity": self.quantity.tolist(),
            "last": [None if not np.isfinite(v) else float(v) for v in self.last],
            "steps": self.steps,
            "last_stamp": None if self.last_stamp is None else self.last_stamp.isoformat(),
            "budget": self.budget,
            "cost_one_way": self.cost_one_way,
            "band_k": self.band_k,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        book = cls(
            state["symbols"],
            state["budget"],
            state["cost_one_way"],
            state.get("band_k", NO_TRADE_BAND_K),
        )
        book.quantity = np.asarray(state["quantity"], dtype=float)
        book.last = np.asarray([np.nan if v is None else v for v in state["last"]], dtype=float)
        book.steps = int(state["steps"])
        book.last_stamp = (
            None if state["last_stamp"] is None else not_nat(pd.Timestamp(state["last_stamp"]))
        )
        return book

    # ---------------------------------------------------------------- one hour
    def step(
        self,
        stamp: pd.Timestamp,
        desired: pd.Series,
        prices: pd.Series,
        events: ObservedFunding,
        *,
        vol_multipliers: pd.Series | None = None,
        trade: bool = True,
    ) -> StepResult:
        """Advance the book across candle `stamp` (executes at candle close).

        When `trade=False` (catch-up cycle after deadline), priced positions are marked and held
        while unpriced holdings are still force-exited.
        """
        stamp = not_nat(pd.Timestamp(stamp))
        if self.last_stamp is not None and stamp != self.last_stamp + pd.Timedelta(hours=1):
            raise ValueError(f"Book step {stamp} does not follow {self.last_stamp}")
        self.register([s for s in desired.index if s not in self.index])
        symbols = self.symbols
        target = desired.reindex(symbols, fill_value=0.0).to_numpy(dtype=float)
        current = prices.reindex(symbols).to_numpy(dtype=float)
        rel_vol = (
            None
            if vol_multipliers is None
            else vol_multipliers.reindex(symbols, fill_value=1.0).to_numpy(dtype=float)
        )
        tradable = np.isfinite(current) & (current > 0)
        carried = np.where(np.isfinite(self.last), self.quantity * self.last, 0.0)
        pre = self.quantity * np.where(
            tradable, current, np.where(np.isfinite(self.last), self.last, 0.0)
        )
        held = np.where(tradable, self.quantity * current, 0.0)
        hour = track_hour(
            self.quantity,
            self.last,
            target if trade else held,
            current,
            rel_vol,
            band_k=self.band_k,
            hourly_turnover_cap=self.budget,
        )
        post = hour.post
        if trade:
            gap = hour.gap
            blocked = np.where(tradable, 0.0, target)
            desired_turnover = hour.desired_turnover
        else:
            _, gap = band_gap(held, target, tradable, rel_vol, band_k=self.band_k)
            blocked = np.where(tradable, gap, target)
            desired_turnover = float(np.abs(gap).sum())
        traded = hour.turnover
        row: dict[str, Any] = dict(
            timestamp=stamp,
            price=hour.price_pnl,
            funding=0.0,
            cost=-self.cost_one_way * traded,
            traded=traded,
            forced_traded=hour.forced_turnover,
            forced_exits=int(hour.stranded.sum()),
            alpha=hour.alpha if trade else 0.0,
            pre_gross=hour.pre_gross,
            desired_turnover=desired_turnover,
            gross=hour.gross,
            net=hour.net,
            longs=int((post > 0).sum()),
            shorts=int((post < 0).sum()),
            largest=hour.largest,
            tracking_error=float(np.abs(target - post).sum()),
            stale_gross=float(np.abs(post[~tradable]).sum()),
            filled_orders=int((np.abs(hour.trade) > EPSILON).sum()),
            blocked_orders=int((np.abs(blocked) > EPSILON).sum()),
        )
        grid = pd.DatetimeIndex([stamp]).as_unit("ns")
        known = events.coverage(symbols, grid)[0] == COMPLETE
        by_symbol = events.funding(carried[None, :], grid, symbols)[0]
        row["funding"] = by_symbol[None, :].sum(axis=1)[0]
        row["funding_unknown_gross"] = np.where(known, 0.0, np.abs(carried)).sum()
        row["funding_complete"] = not bool(((~known) & (np.abs(carried) > EPSILON)).any())
        row["net_return"] = row["price"] + row["funding"] + row["cost"]
        row["net_return_complete"] = row["net_return"] if row["funding_complete"] else np.nan
        row["cash"] = 1.0 - row["gross"]

        mark = np.where(np.isfinite(hour.last), hour.last, 0.0)
        result = StepResult(
            stamp,
            row,
            list(symbols),
            target,
            pre,
            hour.forced,
            gap,
            hour.trade,
            blocked,
            post,
            hour.quantity.copy(),
            mark,
            tradable,
            carried,
            by_symbol,
            known,
        )
        self.quantity = hour.quantity
        self.last = hour.last
        self.steps += 1
        self.last_stamp = stamp
        return result
