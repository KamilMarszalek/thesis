"""Paper Execution Engine: one hourly step of the SP550 tracked book, with persistent state.

The arithmetic is `crypto_quant.execution.book_tracking.track_hour`, the C13 step: P&L of the
carried quantity from the previous mark, a forced exit (at the last mark, fee-bearing, outside
the cap) of every held name without a valid close, then trades towards the desired weights
limited to 24 one-way turnovers a year. Funding is `ObservedFunding` on a one-row grid: the
settlements in (C_{u-1}, C_u], owned by the notional carried into the step.

Live, the roster grows append-only and the state survives restarts. A CATCH_UP row (data that
arrived after the execution deadline) marks the book and exits names without a price, but trades
nothing else.

Units: every quantity is a fraction of the sleeve's fixed reference capital (capital = 1.0).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_quant.accounting.funding.observed import COMPLETE
from crypto_quant.execution.book_tracking import HOURLY_TURNOVER_CAP, ONE_WAY_FEE, track_hour

EPSILON = 1e-12
BUDGET = HOURLY_TURNOVER_CAP


@dataclass
class StepResult:
    stamp: pd.Timestamp
    row: dict  # ledger row
    symbols: list
    desired: np.ndarray
    pre: np.ndarray  # carried quantity at this step's mark, before forced exits and trades
    forced: np.ndarray  # forced-exit notional (signed)
    fills: np.ndarray  # discretionary traded notional (signed)
    blocked: np.ndarray  # desired gap that could not trade (no valid price)
    post: np.ndarray  # notional after trading
    quantity: np.ndarray
    mark: np.ndarray
    tradable: np.ndarray
    carried: np.ndarray  # notional carried into this step at the previous mark (owner of funding events)
    funding_by_symbol: np.ndarray
    funding_known: np.ndarray


class PaperBook:
    """Quantities and last marks per symbol; symbols registered append-only."""

    def __init__(self, symbols=(), budget=BUDGET, cost_one_way=ONE_WAY_FEE):
        if budget != HOURLY_TURNOVER_CAP or cost_one_way != ONE_WAY_FEE:
            raise ValueError("The tracked book runs the C13 turnover cap and fee only")
        self.symbols = list(symbols)
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.quantity = np.zeros(len(self.symbols))
        self.last = np.full(len(self.symbols), np.nan)
        self.budget = float(budget)
        self.cost_one_way = float(cost_one_way)
        self.steps = 0
        self.last_stamp = None

    # ---------------------------------------------------------------- state
    def register(self, symbols):
        new = [s for s in symbols if s not in self.index]
        for s in new:
            self.index[s] = len(self.symbols)
            self.symbols.append(s)
        if new:
            self.quantity = np.concatenate([self.quantity, np.zeros(len(new))])
            self.last = np.concatenate([self.last, np.full(len(new), np.nan)])

    def state(self):
        return {
            "symbols": list(self.symbols),
            "quantity": self.quantity.tolist(),
            "last": [None if not np.isfinite(v) else float(v) for v in self.last],
            "steps": self.steps,
            "last_stamp": None if self.last_stamp is None else self.last_stamp.isoformat(),
            "budget": self.budget,
            "cost_one_way": self.cost_one_way,
        }

    @classmethod
    def from_state(cls, state):
        book = cls(state["symbols"], state["budget"], state["cost_one_way"])
        book.quantity = np.asarray(state["quantity"], dtype=float)
        book.last = np.asarray([np.nan if v is None else v for v in state["last"]], dtype=float)
        book.steps = int(state["steps"])
        book.last_stamp = None if state["last_stamp"] is None else pd.Timestamp(state["last_stamp"])
        return book

    # ---------------------------------------------------------------- one hour
    def step(self, stamp, desired, prices, events, *, trade=True):
        """Advance the book through row `stamp` (open time; executes at the candle's close).

        desired: Series symbol -> target weight; prices: Series symbol -> close of candle `stamp`
        (NaN when not observable); events: ObservedFunding with settlements known by now.
        trade=False holds every name that still has a price (the desired gap is reported, not traded).
        """
        stamp = pd.Timestamp(stamp)
        if self.last_stamp is not None and stamp != self.last_stamp + pd.Timedelta(hours=1):
            raise ValueError(f"Book step {stamp} does not follow {self.last_stamp}")
        self.register([s for s in desired.index if s not in self.index])
        symbols = self.symbols
        desired = desired.reindex(symbols, fill_value=0.0).to_numpy(dtype=float)
        current = prices.reindex(symbols).to_numpy(dtype=float)
        tradable = np.isfinite(current) & (current > 0)
        carried = np.where(np.isfinite(self.last), self.quantity * self.last, 0.0)
        pre = self.quantity * np.where(tradable, current, np.where(np.isfinite(self.last), self.last, 0.0))
        held = np.where(tradable, self.quantity * current, 0.0)
        hour = track_hour(self.quantity, self.last, desired if trade else held, current)
        post = hour.post
        gap = np.where(tradable, desired - pre, 0.0)
        blocked = np.where(tradable, 0.0 if trade else gap, desired)
        traded = hour.turnover
        row = dict(
            timestamp=stamp,
            price=hour.price_pnl,
            funding=0.0,
            cost=-self.cost_one_way * traded,
            traded=traded,
            forced_traded=hour.forced_turnover,
            forced_exits=int(hour.stranded.sum()),
            alpha=hour.alpha if trade else 0.0,
            pre_gross=hour.pre_gross,
            desired_turnover=float(np.abs(gap).sum()) if not trade else hour.desired_turnover,
            gross=hour.gross,
            net=hour.net,
            longs=int((post > 0).sum()),
            shorts=int((post < 0).sum()),
            largest=hour.largest,
            tracking_error=float(np.abs(desired - post).sum()),
            stale_gross=float(np.abs(post[~tradable]).sum()),
            filled_orders=int((np.abs(hour.trade) > EPSILON).sum()),
            blocked_orders=int((np.abs(blocked) > EPSILON).sum()),
        )
        # ---- funding of the position carried into this step (notional at the previous mark)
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
            stamp, row, list(symbols), desired, pre, hour.forced, hour.trade, blocked, post,
            hour.quantity.copy(), mark, tradable, carried, by_symbol, known,
        )
        self.quantity = hour.quantity
        self.last = hour.last
        self.steps += 1
        self.last_stamp = stamp
        return result
