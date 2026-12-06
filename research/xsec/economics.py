"""Portfolio construction and P&L for XSEC-2. Nothing here fits, selects or tunes anything.

Timing follows XSEC-1R's secondary, conservative alignment. A prediction stamped t is
complete only at t+1h, so the book enters at the close of the bar stamped t+1h and exits at
the close of the bar stamped t+13h -- twelve clock hours later, and a full hour away from the
close(t) the features use.

The book is run at constant notional: gross exposure is 1.0, P&L accrues to cash and is not
reinvested. That keeps the arithmetic identical to the frozen definition of a period return,
    R_period = sum_i w_i * (P_exit_i / P_entry_i - 1),
while still producing an hourly mark-to-market curve, because each position is held in fixed
*size* rather than fixed weight. Size is w_i / P_entry_i, so the hourly profit of a sleeve is
sum_i size_i * (P_i(u) - P_i(u-1)), and compounding those twelve increments reproduces the
period return exactly rather than approximately.

Twelve sleeves run in parallel, one per clock phase, each holding for twelve hours and each
carrying one twelfth of the capital. Every hour exactly one sleeve rebalances, so every hour
of prediction is used and no two sleeves share capital.
"""

import numpy as np
import pandas as pd

ENTRY_OFFSET_HOURS = 1
HOLDING_HOURS = 12
EXIT_OFFSET_HOURS = ENTRY_OFFSET_HOURS + HOLDING_HOURS
SLEEVES = HOLDING_HOURS
QUANTILE = 0.2
GROSS = 1.0
LEG_GROSS = GROSS / 2
MIN_EXECUTABLE = 20
PRIMARY_COST_ONE_WAY = 0.0015
COST_GRID = (0.0, 0.0005, 0.0010, 0.0015, 0.0025, 0.0050)


def legs(scores):
    """Top and bottom quantile of one cross-section, equal weight, dollar neutral."""
    count = int(QUANTILE * len(scores))
    if count < 1 or len(scores) < MIN_EXECUTABLE:
        return None
    order = scores.sort_values(ascending=False)
    weights = pd.Series(0.0, index=scores.index)
    weights[order.index[:count]] = LEG_GROSS / count
    weights[order.index[-count:]] = -LEG_GROSS / count
    return weights[weights != 0]


def build_weights(executable, score_column):
    """One weight vector per signal timestamp, from the frozen prediction alone."""
    rows = []
    for stamp, part in executable.groupby(level=0, sort=True):
        weights = legs(part.set_index("symbol")[score_column])
        if weights is None:
            continue
        rows.append(
            pd.DataFrame(
                dict(timestamp=stamp, symbol=weights.index, weight=weights.to_numpy())
            )
        )
    if not rows:
        return pd.DataFrame(columns=["timestamp", "symbol", "weight"])
    return pd.concat(rows, ignore_index=True)


def sleeve_of(stamps, origin):
    return ((stamps - origin) // pd.Timedelta(hours=1)) % SLEEVES


def turnover(weights, origin):
    """Traded notional per rebalance, measured against the same sleeve's previous book."""
    wide = weights.pivot_table(
        index="timestamp", columns="symbol", values="weight", aggfunc="sum"
    ).fillna(0.0)
    grid = pd.date_range(wide.index.min(), wide.index.max(), freq="h", tz="UTC")
    wide = wide.reindex(grid).fillna(0.0)
    previous = wide.shift(SLEEVES).fillna(0.0)
    traded = (wide - previous).abs().sum(axis=1)
    # A timestamp with no book is not a rebalance; it neither trades nor closes anything.
    active = (wide.abs().sum(axis=1) > 0).astype(bool)
    previously = active.shift(SLEEVES).fillna(False).astype(bool)
    traded[~(active | previously)] = 0.0
    return traded.rename("turnover"), wide


class Book:
    """The hourly mark-to-market of the twelve-sleeve system on one window."""

    def __init__(self, weights, prices, funding, origin, cost_one_way=PRIMARY_COST_ONE_WAY):
        self.origin = origin
        self.cost_one_way = cost_one_way
        traded, wide = turnover(weights, origin)
        self.turnover = traded
        self.weights = wide
        self.symbols = list(wide.columns)
        start = wide.index.min()
        end = wide.index.max() + pd.Timedelta(hours=EXIT_OFFSET_HOURS)
        self.grid = pd.date_range(start, end, freq="h", tz="UTC")
        raw = prices.reindex(index=self.grid, columns=self.symbols)
        # Frozen forced-exit rule, decided before any P&L: inside a position, a hole in the
        # tape means the price did not move for you, and a missing exit means you leave at
        # the last price that actually printed. Both are a forward fill bounded by the
        # holding period; neither can invent an entry, because an entry price is required
        # for an asset to be executable in the first place.
        self.price = raw.ffill(limit=EXIT_OFFSET_HOURS)
        self.filled_cells = int((raw.isna() & self.price.notna()).to_numpy().sum())
        self.funding = funding.reindex(index=self.grid, columns=self.symbols).fillna(0.0)
        self._size()

    def _size(self):
        """Position size per signal timestamp, then the twelve-hour rolling book of sizes."""
        entry = self.price.shift(-ENTRY_OFFSET_HOURS)
        size = self.weights.reindex(self.grid).fillna(0.0) / entry.replace(0.0, np.nan)
        size = size.replace([np.inf, -np.inf], np.nan).fillna(0.0) / SLEEVES
        cumulative = size.cumsum()
        shifted = cumulative.shift(ENTRY_OFFSET_HOURS + 1)
        older = cumulative.shift(EXIT_OFFSET_HOURS + 1)
        self.size = (shifted - older.fillna(0.0)).fillna(0.0)

    def hourly(self):
        """Price, funding and cost P&L per hour, on a book whose capital stays at one."""
        change = self.price.diff()
        price_pnl = (self.size * change).sum(axis=1, skipna=True)
        notional = self.size * self.price
        funding_pnl = -(notional * self.funding).sum(axis=1, skipna=True)
        cost = (self.turnover * self.cost_one_way / SLEEVES).reindex(self.grid).fillna(0.0)
        cost = cost.shift(ENTRY_OFFSET_HOURS).fillna(0.0)
        frame = pd.DataFrame(
            dict(
                price=price_pnl,
                funding=funding_pnl,
                cost=-cost,
                gross=notional.abs().sum(axis=1, skipna=True),
                net=notional.sum(axis=1, skipna=True),
                longs=(notional > 0).sum(axis=1),
                shorts=(notional < 0).sum(axis=1),
                largest=notional.abs().max(axis=1),
            ),
            index=self.grid,
        )
        frame["net_return"] = frame.price + frame.funding + frame.cost
        return frame

    def per_sleeve(self):
        phase = sleeve_of(self.grid, self.origin)
        hourly = self.hourly()
        hourly["phase"] = phase
        return hourly

    def period_returns(self, weights):
        """The frozen definition: simple return per rebalance, for reconciliation."""
        entry = self.price.shift(-ENTRY_OFFSET_HOURS)
        exit_price = self.price.shift(-EXIT_OFFSET_HOURS)
        simple = (exit_price / entry - 1.0).stack(future_stack=True).rename("simple")
        joined = weights.join(simple, on=["timestamp", "symbol"])
        joined["contribution"] = joined.weight * joined.simple
        return joined.groupby("timestamp").contribution.sum().rename("period_return")


def break_even_cost(hourly, turnover_series):
    """One-way cost at which the mean net return is exactly zero."""
    gross = float((hourly.price + hourly.funding).mean())
    traded = float((turnover_series.reindex(hourly.index).fillna(0.0) / SLEEVES).mean())
    return gross / traded if traded > 0 else np.nan
