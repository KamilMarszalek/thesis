"""Paper Execution Engine: one hourly step of the causal book, with persistent state.

`causal_execution.replay` walks a whole period from an empty book. Live, the book advances one
row at a time and must survive restarts, so the loop body is expressed as `PaperBook.step`.
The arithmetic is the loop body of `replay`, statement for statement (same operations, same
order); funding and its coverage are computed by `CausalFundingEvents` itself on a one-row grid.
`tests/test_book_equivalence.py` proves bit-identical ledgers against `replay` on the full
2026 reference inputs when the column registry is the same.

Units: every quantity is a fraction of the sleeve's fixed reference capital (capital = 1.0),
exactly as in the research book. USDT values are derived by the accounting layer.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.tcn_l24_final_2026 import causal_execution as causal
from research.xsec import funding_events, tracking

EPSILON = causal.EPSILON
BUDGET = causal.BOOK_BUDGET


@dataclass
class StepResult:
    stamp: pd.Timestamp
    row: dict  # ledger row (same fields as causal.replay's ledger)
    symbols: list
    desired: np.ndarray
    pre: np.ndarray  # notional before trading, at this step's mark
    fills: np.ndarray  # traded notional (signed)
    blocked: np.ndarray  # gap that could not trade (no valid price)
    post: np.ndarray  # notional after trading
    quantity: np.ndarray
    mark: np.ndarray
    tradable: np.ndarray
    carried: np.ndarray  # notional carried into this step (owner of funding events)
    funding_by_symbol: np.ndarray
    funding_known: np.ndarray


class PaperBook:
    """Quantities and last marks per symbol; symbols registered append-only."""

    def __init__(self, symbols=(), budget=BUDGET, cost_one_way=tracking.COST_ONE_WAY):
        self.symbols = list(symbols)
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.quantity = np.zeros(len(self.symbols))
        self.last = np.full(len(self.symbols), np.nan)
        self.previous_post = np.zeros(len(self.symbols))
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
            self.previous_post = np.concatenate([self.previous_post, np.zeros(len(new))])

    def state(self):
        return {
            "symbols": list(self.symbols),
            "quantity": self.quantity.tolist(),
            "last": [None if not np.isfinite(v) else float(v) for v in self.last],
            "previous_post": self.previous_post.tolist(),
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
        book.previous_post = np.asarray(state["previous_post"], dtype=float)
        book.steps = int(state["steps"])
        book.last_stamp = None if state["last_stamp"] is None else pd.Timestamp(state["last_stamp"])
        return book

    # ---------------------------------------------------------------- one hour
    def step(self, stamp, desired, prices, events):
        """Advance the book through row `stamp` (open time; executes at the candle's close).

        desired: Series symbol -> target weight; prices: Series symbol -> close of candle `stamp`
        (NaN when not observable); events: CausalFundingEvents with observations known by now.
        """
        stamp = pd.Timestamp(stamp)
        if self.last_stamp is not None and stamp != self.last_stamp + pd.Timedelta(hours=1):
            raise ValueError(f"Book step {stamp} does not follow {self.last_stamp}")
        self.register([s for s in desired.index if s not in self.index])
        symbols = self.symbols
        desired = desired.reindex(symbols, fill_value=0.0).to_numpy(dtype=float)
        current = prices.reindex(symbols).to_numpy(dtype=float)

        # ---- causal_execution.replay loop body (same statements, same order)
        quantity = self.quantity
        tradable = causal.valid_price(current)
        previous_mark = self.last
        last = np.where(tradable, current, self.last)
        mark = np.where(np.isfinite(last), last, 0.0)
        moved = np.where(np.isfinite(previous_mark), mark - previous_mark, 0.0)
        price_pnl = float(quantity @ moved)

        pre = quantity * mark
        gap = desired - pre
        blocked = np.where(tradable, 0.0, gap)
        gap = np.where(tradable, gap, 0.0)
        wanted = float(np.abs(gap).sum())
        alpha = 1.0 if wanted <= self.budget else self.budget / wanted
        trade = alpha * gap
        fills = trade
        traded = float(np.abs(trade).sum())
        quantity = quantity + np.where(tradable, trade / np.where(mark > 0, mark, 1.0), 0.0)
        post = quantity * mark
        row = dict(
            timestamp=stamp,
            price=price_pnl,
            funding=0.0,
            cost=-self.cost_one_way * traded,
            traded=traded,
            discretionary_traded=traded,
            forced_traded=0.0,
            alpha=alpha,
            pre_gross=float(np.abs(pre).sum()),
            desired_turnover=wanted,
            gross=float(np.abs(post).sum()),
            net=float(post.sum()),
            longs=int((post > 0).sum()),
            shorts=int((post < 0).sum()),
            largest=float(np.abs(post).max(initial=0.0)),
            tracking_error=float(np.abs(desired - post).sum()),
            stale_gross=float(np.abs(post[~tradable]).sum()),
            filled_orders=int((np.abs(trade) > EPSILON).sum()),
            blocked_orders=int((np.abs(blocked) > EPSILON).sum()),
        )
        # ---- funding of the position carried into this step (replay: carried = path[u-1])
        carried = self.previous_post
        grid = pd.DatetimeIndex([stamp]).as_unit("ns")
        known = events.coverage(symbols, grid)[0] == funding_events.COMPLETE
        by_symbol = events.observed_funding(carried[None, :], grid, symbols)[0]
        row["funding"] = by_symbol[None, :].sum(axis=1)[0]
        row["funding_unknown_gross"] = np.where(known, 0.0, np.abs(carried)).sum()
        row["funding_complete"] = not bool(((~known) & (np.abs(carried) > EPSILON)).any())
        row["net_return"] = row["price"] + row["funding"] + row["cost"]
        row["net_return_complete"] = row["net_return"] if row["funding_complete"] else np.nan
        row["cash"] = 1.0 - row["gross"]

        result = StepResult(
            stamp, row, list(symbols), desired, pre, fills, blocked, post, quantity.copy(), mark,
            tradable, carried.copy(), by_symbol, known,
        )
        self.quantity = quantity
        self.last = last
        self.previous_post = post
        self.steps += 1
        self.last_stamp = stamp
        return result
