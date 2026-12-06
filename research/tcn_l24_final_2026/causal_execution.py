"""Execution replay for TCN_L24_CAUSAL_EXECUTION_V1 on frozen score rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.xsec import blend, funding_events, magnitude, persistence, sizing, slow, tracking
from research.xsec.economics import MIN_EXECUTABLE, build_weights

VARIANT = "TCN_L24_CAUSAL_EXECUTION_V1"
HOUR = pd.Timedelta(hours=1)
CLOSE_OFFSET = pd.Timedelta(funding_events.CLOSE_OFFSET_NS, unit="ns")
PRED = magnitude.PREDICTION
# Used only when counting events or measuring coverage on non-negligible exposure.
EPSILON = 1e-12
BOOK_BUDGET = tracking.hourly_budget(tracking.PRIMARY_ANNUAL_TURNOVER)


def valid_price(values):
    return np.isfinite(values) & (values > 0)


def decision_inputs(scored, start, *, tie_order=True):
    sizes = scored.groupby(level=0, sort=False).symbol.transform("size")
    if not ((sizes >= persistence.MIN_CROSS_SECTION) & np.isfinite(scored[PRED])).any():
        empty = scored.iloc[:0][["symbol", "return_168h_rank"]].assign(p_mag=pd.Series(dtype=float))
        return empty[["symbol", "p_mag", "return_168h_rank"]], pd.DataFrame(index=empty.index)
    strength = sizing.persistent_strength(scored, PRED)
    wide = persistence.wide_ranks(scored, PRED)
    scores = persistence.long_form(persistence.persistent_score(wide), "p_mag")
    left = scores[scores.timestamp >= start].set_index("timestamp").sort_index()
    joined = left.merge(
        scored.reset_index()[["timestamp", "symbol", "return_168h_rank"]],
        on=["timestamp", "symbol"],
        how="inner",
    )
    if tie_order:
        # Frozen quintile logic uses its input order for tied values. Fix that order within
        # each hour so that equal timestamps cannot be permuted by a full-series quicksort.
        return joined.sort_values(["timestamp", "symbol"]).set_index("timestamp"), strength
    return joined.set_index("timestamp").sort_index(), strength


def qualify(persistent, prices):
    """At t+1h, the candle stamped t has closed. Funding is an accounting input."""
    keep = np.zeros(len(persistent), dtype=bool)
    for symbol, positions in persistent.groupby("symbol", sort=False).indices.items():
        if symbol in prices:
            close = prices[symbol].reindex(persistent.index[positions]).to_numpy(dtype=float)
            keep[positions] = valid_price(close)
    live = persistent.iloc[keep]
    count = live.groupby(level=0)["symbol"].transform("size")
    return live[count >= MIN_EXECUTABLE]


@dataclass
class Decisions:
    persistent: pd.DataFrame
    strength: pd.DataFrame
    eligible: pd.DataFrame
    selection: pd.DataFrame
    sized: pd.DataFrame
    b3: pd.DataFrame
    blended: pd.DataFrame


def portfolios(persistent, strength, eligible):
    selection = build_weights(eligible, "p_mag")
    if selection.empty:
        weights = pd.DataFrame(
            {
                "timestamp": pd.DatetimeIndex([], tz="UTC"),
                "symbol": pd.Series(dtype=str),
                "weight": pd.Series(dtype=float),
            }
        )
        return Decisions(
            persistent,
            strength,
            eligible,
            weights,
            weights,
            weights,
            blend.blend_signal_weights(weights, weights),
        )
    sized, _ = sizing.size_legs(selection, strength)
    b3_scores = eligible.assign(B3_WEEKLY=eligible.return_168h_rank * slow.ANCHORS["B3_WEEKLY"][1])
    b3 = build_weights(b3_scores, "B3_WEEKLY")
    return Decisions(
        persistent, strength, eligible, selection, sized, b3, blend.blend_signal_weights(sized, b3)
    )


class CausalFundingEvents(funding_events.FundingEvents):
    """Observed settlements and coverage known at each close, using archive event time."""

    def __init__(self, observations):
        self._cache = {}
        for symbol, frame in observations.items():
            if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
                raise ValueError(f"Funding observations must be unique and ordered for {symbol}")
            self._cache[symbol] = (
                frame.index.as_unit("ns").asi8,
                frame.last_funding_rate.to_numpy(dtype=float),
                frame.funding_interval_hours.to_numpy(dtype=float),
            )

    def load(self, symbol):
        return self._cache.get(symbol)

    def coverage(self, symbols, grid):
        edges = funding_events.step_instants(grid)
        status = np.full((len(edges), len(symbols)), funding_events.UNKNOWN_START, dtype=object)
        for j, symbol in enumerate(symbols):
            data = self.load(symbol)
            if data is None or len(data[0]) == 0:
                continue
            times, rates, hours = data
            latest = np.searchsorted(times, edges, side="right") - 1
            seen = latest >= 0
            i = latest[seen]
            cadence_known = np.isfinite(hours[i]) & (hours[i] > 0)
            rate_known = np.isfinite(rates[i])
            elapsed = edges[seen] - funding_events.HOUR_NS - times[i]
            stale = elapsed >= hours[i] * funding_events.GAP_TOLERANCE * funding_events.HOUR_NS
            status[seen, j] = np.where(
                ~rate_known,
                "UNKNOWN_RATE",
                np.where(
                    ~cadence_known,
                    "UNKNOWN_INTERVAL",
                    np.where(stale, "OVERDUE", funding_events.COMPLETE),
                ),
            )
            # An invalid observed rate also makes the cell incomplete when a later valid
            # settlement in that same cell supplies the latest cadence.
            invalid = times[~np.isfinite(rates)]
            rows = np.searchsorted(edges, invalid, side="left")
            inside = (invalid > edges[0] - funding_events.HOUR_NS) & (rows < len(edges))
            status[rows[inside], j] = "UNKNOWN_RATE"
        return status

    def observed_funding(self, carried, grid, symbols):
        """Same calc_time intervals, ownership and previous marks as the canonical book."""
        edges = funding_events.step_instants(grid)
        out = np.zeros_like(carried)
        start, end = (
            pd.Timestamp(ns, unit="ns", tz="UTC")
            for ns in (edges[0] - funding_events.HOUR_NS, edges[-1])
        )
        for j, symbol in enumerate(symbols):
            times, rates = self.events_between(symbol, start, end)
            valid = np.isfinite(rates)
            rows = np.searchsorted(edges, times[valid], side="left")
            np.add.at(out[:, j], rows, -carried[rows, j] * rates[valid])
        return out


@dataclass
class Replay:
    ledger: pd.DataFrame
    target: pd.DataFrame
    weights: pd.DataFrame
    fills: pd.DataFrame
    blocked: pd.DataFrame


def replay(target, prices, events, *, budget=BOOK_BUDGET):
    """Follow bookprobe's tracker. An absent close cannot execute any change in quantity."""
    grid, symbols = target.index, target.columns
    prices = prices.reindex(index=grid, columns=symbols).to_numpy(dtype=float)
    desired = target.to_numpy(dtype=float)
    hours, assets = desired.shape
    quantity = np.zeros(assets)
    last = np.full(assets, np.nan)
    path, fills, blocked = (np.zeros_like(desired) for _ in range(3))
    rows = []
    for step, stamp in enumerate(grid):
        current = prices[step]
        tradable = valid_price(current)
        previous_mark = last
        last = np.where(tradable, current, last)
        mark = np.where(np.isfinite(last), last, 0.0)
        moved = np.where(np.isfinite(previous_mark), mark - previous_mark, 0.0)
        price_pnl = float(quantity @ moved)

        pre = quantity * mark
        gap = desired[step] - pre
        blocked[step] = np.where(tradable, 0.0, gap)
        gap = np.where(tradable, gap, 0.0)
        wanted = float(np.abs(gap).sum())
        alpha = 1.0 if wanted <= budget else budget / wanted
        trade = alpha * gap
        fills[step] = trade
        traded = float(np.abs(trade).sum())
        quantity += np.where(tradable, trade / np.where(mark > 0, mark, 1.0), 0.0)
        post = quantity * mark
        path[step] = post
        rows.append(
            dict(
                timestamp=stamp,
                price=price_pnl,
                funding=0.0,
                cost=-tracking.COST_ONE_WAY * traded,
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
                tracking_error=float(np.abs(desired[step] - post).sum()),
                stale_gross=float(np.abs(post[~tradable]).sum()),
                filled_orders=int((np.abs(trade) > EPSILON).sum()),
                blocked_orders=int((np.abs(blocked[step]) > EPSILON).sum()),
            )
        )
    frame = pd.DataFrame(rows).set_index("timestamp")
    carried = np.vstack([np.zeros((1, assets)), path[:-1]])
    known = events.coverage(symbols, grid) == funding_events.COMPLETE
    frame["funding"] = events.observed_funding(carried, grid, symbols).sum(axis=1)
    frame["funding_unknown_gross"] = np.where(known, 0.0, np.abs(carried)).sum(axis=1)
    frame["funding_complete"] = ~((~known) & (np.abs(carried) > EPSILON)).any(axis=1)
    frame["net_return"] = frame.price + frame.funding + frame.cost
    frame["net_return_complete"] = frame.net_return.where(frame.funding_complete)
    frame["cash"] = 1.0 - frame.gross
    return Replay(
        frame,
        target,
        *(pd.DataFrame(v, index=grid, columns=symbols) for v in (path, fills, blocked)),
    )


@dataclass
class Simulation:
    decisions: Decisions
    book: Replay


def run_targets(decisions, prices, events, grid):
    weights = decisions.blended
    symbols = sorted(weights.symbol.unique())
    part = weights[weights.weight != 0]
    target = tracking.desired_portfolio(part, grid).reindex(columns=symbols, fill_value=0.0)
    return replay(target, prices, events)


def simulate(scored, prices, events, start, end, *, as_of=None):
    """Run scheduled closes within [start, end) and optionally stop observing at as_of."""
    grid = pd.date_range(start, end, freq="h", inclusive="left", name="timestamp")
    scored = scored[scored.index + HOUR < end]
    if as_of is not None:
        grid = grid[grid + CLOSE_OFFSET <= as_of]
        scored = scored[scored.index + HOUR <= as_of]
    if grid.empty:
        raise ValueError("Replay window must include at least one completed close")
    persistent, strength = decision_inputs(scored, start)
    decisions = portfolios(persistent, strength, qualify(persistent, prices))
    return Simulation(decisions, run_targets(decisions, prices, events, grid))
