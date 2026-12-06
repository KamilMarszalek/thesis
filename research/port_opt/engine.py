"""PORT-OPT common economic engine: the frozen TrackedBook, one step at a time, with canonical funding.

Both future arms (causal benchmark, PORT-OPT) and the historical engine-validation replay run through this
class and nothing else. It is a line-by-line transcription of tracking.TrackedBook.run (as replayed by
bookprobe.replay) with the funding column replaced exactly as funding_events.CanonicalFundingTrackedBook
replaces it: every settlement in (C_{u-1}, C_u] is charged on the notional carried into step u, valued at the
previous mark, accumulated symbol by symbol in column order (method A); an interval whose archive coverage is
not COMPLETE contributes no observed funding and is reported as unknown exposure.

The engine is stepwise because PORT-OPT decides the signal vector of hour t from its OWN executed state after
step t (the causal pretrade proxy). The desired row of step u is supplied by the caller; the engine never looks
ahead. `state()` returns (quantity, last) after the latest executed step.
"""

# ruff: noqa: E501
import numpy as np
import pandas as pd

from research.alloc.target_contract import funding_schedule
from research.xsec.tracking import COST_ONE_WAY


class CommonEngine:
    def __init__(self, grid, symbols, price, events, budget, cost_one_way=COST_ONE_WAY, capital=1.0):
        self.grid = pd.DatetimeIndex(grid)
        self.symbols = list(symbols)
        self.price = np.asarray(price, dtype=float)
        self.budget, self.cost_one_way, self.capital = float(budget), float(cost_one_way), float(capital)
        self.schedule, self.known = funding_schedule(events, self.symbols, self.grid)
        hours, assets = self.price.shape
        self.quantity = np.zeros(assets)
        self.last = np.full(assets, np.nan)
        self.path = np.zeros((hours, assets))
        self.unknown_carried = np.zeros(hours)
        self.rows = []
        self.forced_exits = 0
        self.next_step = 0

    def state(self):
        return self.quantity.copy(), self.last.copy()

    def step(self, desired_row):
        """Execute step u = next_step against the desired weights of row u (length = number of symbols)."""
        step = self.next_step
        desired = np.asarray(desired_row, dtype=float)
        quantity, last, capital = self.quantity, self.last, self.capital
        current = self.price[step]
        tradable = np.isfinite(current) & (current > 0)
        previous_mark = last.copy()
        carried = quantity * np.where(np.isfinite(previous_mark), previous_mark, 0.0)
        last = np.where(tradable, current, last)
        mark = np.where(np.isfinite(last), last, 0.0)

        moved = np.where(np.isfinite(previous_mark), mark - previous_mark, 0.0)
        price_pnl = float(quantity @ moved)

        notional = quantity * mark
        stranded = (~tradable) & (quantity != 0)
        forced_notional = float(np.abs(notional[stranded]).sum())
        if forced_notional > 0:
            self.forced_exits += int(stranded.sum())
            quantity = np.where(stranded, 0.0, quantity)
            notional = quantity * mark

        pre_gross = float(np.abs(notional).sum()) / capital
        weights = notional / capital
        gap = np.where(tradable, desired - weights, 0.0)
        wanted = float(np.abs(gap).sum())
        alpha = 1.0 if wanted <= self.budget else self.budget / wanted
        trade = alpha * gap * capital
        traded = float(np.abs(trade).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            quantity = quantity + np.where(tradable, trade / np.where(mark > 0, mark, 1.0), 0.0)

        notional = quantity * mark
        cost = self.cost_one_way * (traded + forced_notional) / capital
        self.path[step] = notional / capital

        funding = 0.0
        cols, rates = self.schedule[step]
        for c, r in zip(cols, rates, strict=True):
            if self.known[step, c]:
                funding -= carried[c] * r
        self.unknown_carried[step] = float(np.abs(np.where(~self.known[step] & (carried != 0), carried, 0.0)).sum())

        self.rows.append(dict(
            timestamp=self.grid[step], price=price_pnl / capital, funding=funding / capital, cost=-cost,
            traded=(traded + forced_notional) / capital, discretionary_traded=traded / capital, forced_traded=forced_notional / capital,
            alpha=alpha, pre_gross=pre_gross, desired_turnover=wanted, gross=float(np.abs(notional).sum()) / capital,
            net=float(notional.sum()) / capital, longs=int((notional > 0).sum()), shorts=int((notional < 0).sum()),
            largest=float(np.abs(notional).max()) / capital, tracking_error=float(np.abs(desired - notional / capital).sum()),
        ))
        self.quantity, self.last = quantity, last
        self.next_step += 1

    def run(self, desired):
        for row in np.asarray(desired, dtype=float):
            self.step(row)
        return self.frame()

    def frame(self):
        frame = pd.DataFrame(self.rows).set_index("timestamp")
        frame["net_return"] = frame.price + frame.funding + frame.cost
        frame["cash"] = 1.0 - frame.gross
        return frame
