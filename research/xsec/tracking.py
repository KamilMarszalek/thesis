"""Turnover-constrained portfolio tracking for XSEC-3. No signal is changed, only its speed.

The desired portfolio is the XSEC-2 aggregate: the twelve staggered sleeves, summed, at one
twelfth of capital each. XSEC-3 never alters it. What changes is that the book may only move
towards it at a bounded rate, and the whole trade vector is scaled by one common factor
rather than choosing which names to trade -- so the ranking is never touched and no asset is
selected on cost grounds.

The book is a genuine state machine, not a weight series. Quantities persist between hours,
prices drift, actual weights drift with them, funding accrues on real notional, and the cost
is charged on the notional actually traded. Because the cap can leave the book short of its
target, gross exposure is an outcome rather than an assumption, and the shortfall is held in
cash rather than levered away.
"""

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365
SLEEVES = 12
ENTRY_OFFSET_HOURS = 1
EXIT_OFFSET_HOURS = 13
PRIMARY_ANNUAL_TURNOVER = 24.0
SENSITIVITY_ANNUAL_TURNOVER = 12.0
COST_ONE_WAY = 0.0015


def hourly_budget(annual_turnover):
    return annual_turnover / HOURS_PER_YEAR


def desired_portfolio(weights, grid):
    """Aggregate of the twelve sleeves XSEC-2 wanted to hold at each hour.

    A sleeve entered at t is held over hours t+2 .. t+13 in XSEC-2's accounting, so the
    aggregate target at hour u is the mean of the twelve signal vectors stamped u-13 .. u-2.
    """
    wide = weights.pivot_table(
        index="timestamp", columns="symbol", values="weight", aggfunc="sum"
    )
    wide = wide.reindex(grid).fillna(0.0)
    cumulative = wide.cumsum()
    target = cumulative.shift(ENTRY_OFFSET_HOURS + 1) - cumulative.shift(
        EXIT_OFFSET_HOURS + 1
    ).fillna(0.0)
    return (target / SLEEVES).fillna(0.0)


class TrackedBook:
    """A single portfolio that walks towards the desired book at a capped speed."""

    def __init__(
        self,
        desired,
        price,
        funding,
        budget,
        cost_one_way=COST_ONE_WAY,
        capital=1.0,
    ):
        self.symbols = list(desired.columns)
        self.grid = desired.index
        self.desired = desired.to_numpy(dtype=float)
        self.price = price.reindex(index=self.grid, columns=self.symbols).to_numpy(dtype=float)
        self.funding = (
            funding.reindex(index=self.grid, columns=self.symbols).fillna(0.0).to_numpy(float)
        )
        self.budget = float(budget)
        self.cost_one_way = float(cost_one_way)
        self.capital = float(capital)

    def run(self):
        hours, assets = self.price.shape
        quantity = np.zeros(assets)
        # Marking price: the last price that actually printed, so a halted name is carried
        # flat rather than vanishing. Trading is only allowed where the tape printed.
        last = np.full(assets, np.nan)
        rows = []
        forced_exits = 0
        for step in range(hours):
            current = self.price[step]
            tradable = np.isfinite(current) & (current > 0)
            previous_mark = last.copy()
            last = np.where(tradable, current, last)
            mark = np.where(np.isfinite(last), last, 0.0)

            moved = np.where(np.isfinite(previous_mark), mark - previous_mark, 0.0)
            price_pnl = float(quantity @ moved)

            notional = quantity * mark
            # Frozen forced-exit rule, inherited from XSEC-2 and extended to a book that may
            # hold a name for longer than one period: a position whose instrument stops
            # printing is closed at the last price that did, and that trade is not optional,
            # so it does not consume the discretionary budget.
            stranded = (~tradable) & (quantity != 0)
            forced_notional = float(np.abs(notional[stranded]).sum())
            if forced_notional > 0:
                forced_exits += int(stranded.sum())
                quantity = np.where(stranded, 0.0, quantity)
                notional = quantity * mark

            pre_gross = float(np.abs(notional).sum()) / self.capital
            weights = notional / self.capital
            gap = np.where(tradable, self.desired[step] - weights, 0.0)
            wanted = float(np.abs(gap).sum())
            alpha = 1.0 if wanted <= self.budget else self.budget / wanted
            trade = alpha * gap * self.capital
            traded = float(np.abs(trade).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                quantity = quantity + np.where(tradable, trade / np.where(mark > 0, mark, 1.0), 0.0)

            notional = quantity * mark
            cost = self.cost_one_way * (traded + forced_notional) / self.capital
            funding_pnl = -float((notional * self.funding[step]).sum()) / self.capital
            rows.append(
                dict(
                    timestamp=self.grid[step],
                    price=price_pnl / self.capital,
                    funding=funding_pnl,
                    cost=-cost,
                    traded=(traded + forced_notional) / self.capital,
                    discretionary_traded=traded / self.capital,
                    forced_traded=forced_notional / self.capital,
                    alpha=alpha,
                    pre_gross=pre_gross,
                    desired_turnover=wanted,
                    gross=float(np.abs(notional).sum()) / self.capital,
                    net=float(notional.sum()) / self.capital,
                    longs=int((notional > 0).sum()),
                    shorts=int((notional < 0).sum()),
                    largest=float(np.abs(notional).max()) / self.capital,
                    tracking_error=float(
                        np.abs(self.desired[step] - notional / self.capital).sum()
                    ),
                )
            )
        frame = pd.DataFrame(rows).set_index("timestamp")
        frame["net_return"] = frame.price + frame.funding + frame.cost
        frame["cash"] = 1.0 - frame.gross
        self.forced_exits = forced_exits
        return frame


def recost(frame, cost_one_way):
    """Same trades, a different price for them. Used only for the frozen cost grid."""
    return frame.price + frame.funding - frame.traded * cost_one_way


def break_even_cost(frame):
    traded = float(frame.traded.mean())
    pre_cost = float((frame.price + frame.funding).mean())
    return pre_cost / traded if traded > 0 else np.nan
