"""Signal Engine and Portfolio Engine: incremental use of the TCN_L24_CAUSAL_EXECUTION_V1 chain.

`causal_execution.decision_inputs` ranks every score inside its hour, averages 72 consecutive
ranks (persistence) and 72 consecutive centred scores (sizing strength), and keeps decisions
from the session start on. It is written for a whole period at once. Live, decisions arrive one
hour at a time, so this module keeps the per-hour pieces (computed with the very same functions
`persistence.cross_sectional_rank` and `sizing.centred`) in an hourly table anchored at the
first warm-up hour and recomputes the trailing means over that whole table with
`persistence.persistent_score` – the same function on the same table the batch builds, hence the
same floating-point result. The per-stamp steps that follow (`causal_execution.qualify`,
`causal_execution.portfolios`) are called unchanged.

`PortfolioEngine` accumulates the blended vectors exactly like `tracking.desired_portfolio`
(column cumulative sum from the session start, rows u-2 and u-14, divided by 12).

Both equivalences are tests (tests/test_reference_parity.py), not assumptions.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.tcn_l24_final_2026 import causal_execution as causal
from research.xsec import persistence, sizing, tracking

PRED = causal.PRED
HOUR = pd.Timedelta(hours=1)


class HourTable:
    """Hourly timestamp x symbol table grown one row at a time (batch `pivot_table` + reindex semantics)."""

    def __init__(self):
        self.first = None
        self.columns = {}
        self.data = np.full((0, 0), np.nan)
        self.rows = 0
        self._frame = None

    def _ensure(self, rows, cols):
        r, c = self.data.shape
        if rows > r or cols > c:
            grown = np.full((max(rows, 2 * r, 64), max(cols, c + 32)), np.nan)
            grown[:r, :c] = self.data
            self.data = grown

    def put(self, stamp, values):
        stamp = pd.Timestamp(stamp)
        if self.first is None:
            self.first = stamp
        row = int((stamp - self.first) / HOUR)
        if row < 0:
            raise ValueError("HourTable rows must be added in time order")
        for symbol in values.index:
            if symbol not in self.columns:
                self.columns[symbol] = len(self.columns)
        self._ensure(row + 1, len(self.columns))
        self.data[row, [self.columns[s] for s in values.index]] = values.to_numpy(dtype=float)
        self.rows = max(self.rows, row + 1)
        self._frame = None

    def frame(self):
        if self._frame is None:
            if self.rows == 0:
                self._frame = pd.DataFrame()
            else:
                names = list(self.columns)
                grid = pd.date_range(self.first, periods=self.rows, freq="h", tz="UTC")
                self._frame = pd.DataFrame(
                    self.data[: self.rows, : len(names)].copy(), index=grid, columns=pd.Index(names, name="symbol")
                )
        return self._frame


@dataclass
class StampDecision:
    stamp: pd.Timestamp
    decisions: object  # causal.Decisions | None
    blended: pd.DataFrame
    persistent: pd.DataFrame
    eligible: pd.DataFrame
    reason: str


def _empty_rows():
    return pd.DataFrame(
        {"symbol": pd.Series(dtype=str), "p_mag": pd.Series(dtype=float), "return_168h_rank": pd.Series(dtype=float)},
        index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
    )


def _empty_blend():
    return pd.DataFrame(
        {"timestamp": pd.DatetimeIndex([], tz="UTC"), "symbol": pd.Series(dtype=str),
         "w_x7": pd.Series(dtype=float), "w_b3": pd.Series(dtype=float), "weight": pd.Series(dtype=float)}
    )


class SignalEngine:
    def __init__(self, start):
        self.start = pd.Timestamp(start)
        self.scored = {}  # stamp -> DataFrame[symbol, PRED, return_168h_rank] indexed by timestamp
        self.ranks = HourTable()
        self.centred = HourTable()
        self._strength = None
        self._p_mag = None

    def add_scores(self, stamp, frame):
        """All ready, scored origins of one hour: columns symbol, PRED, return_168h_rank."""
        stamp = pd.Timestamp(stamp)
        rows = frame[["symbol", PRED, "return_168h_rank"]].reset_index(drop=True)
        rows.index = pd.DatetimeIndex([stamp] * len(rows), name="timestamp").as_unit("ns")
        self.scored[stamp] = rows
        ranked = persistence.cross_sectional_rank(rows, PRED)
        centred = sizing.centred(rows, PRED)
        if len(ranked):
            self.ranks.put(stamp, ranked.set_index("symbol")["rank"])
        if len(centred):
            self.centred.put(stamp, centred.set_index("symbol")["centred"])
        self._strength = self._p_mag = None

    def strength(self):
        if self._strength is None:
            table = self.centred.frame()
            self._strength = persistence.persistent_score(table) if len(table) else table
        return self._strength

    def p_mag(self):
        if self._p_mag is None:
            table = self.ranks.frame()
            self._p_mag = persistence.persistent_score(table) if len(table) else table
        return self._p_mag

    def persistent_at(self, stamp):
        """The `decision_inputs` rows of one stamp (tie_order=True path)."""
        table = self.p_mag()
        if stamp < self.start or stamp not in self.scored or len(table) == 0 or stamp not in table.index:
            return _empty_rows()
        long = persistence.long_form(table.loc[[stamp]], "p_mag")
        joined = long.merge(
            self.scored[stamp].reset_index()[["timestamp", "symbol", "return_168h_rank"]],
            on=["timestamp", "symbol"],
            how="inner",
        )
        return joined.sort_values(["timestamp", "symbol"]).set_index("timestamp")

    def decide(self, stamp, prices):
        """Decision stamped `stamp` (taken at stamp + 1h). `prices`: perp closes, columns = symbols."""
        stamp = pd.Timestamp(stamp)
        if stamp not in self.scored:
            return StampDecision(stamp, None, _empty_blend(), _empty_rows(), _empty_rows(), "NO_SCORES")
        persistent = self.persistent_at(stamp)
        if persistent.empty:
            return StampDecision(stamp, None, _empty_blend(), persistent, _empty_rows(), "PERSISTENCE_WARMUP")
        eligible = causal.qualify(persistent, prices)
        decisions = causal.portfolios(persistent, self.strength(), eligible)
        reason = "OK" if len(decisions.blended) else "NO_ELIGIBLE_BOOK"
        return StampDecision(stamp, decisions, decisions.blended, persistent, eligible, reason)


class PortfolioEngine:
    """Desired book per row: `tracking.desired_portfolio` arithmetic, accumulated one row at a time.

    desired_portfolio: wide = blended (non-zero) pivoted on the grid from the session start,
    cum = column cumulative sum, target[u] = (cum[u-2] - cum[u-14] (0 before row 14)) / 12,
    0 for u < 2. The cumulative sum is sequential, so adding one row at a time is the same float
    computation.
    """

    def __init__(self, start):
        self.start = pd.Timestamp(start)
        self.columns = {}
        self.cum = []  # cum[k] for grid row k, as dict-free arrays padded on demand
        self.signals = {}  # stamp -> Series of non-zero blended weights

    def add(self, stamp, blended):
        stamp = pd.Timestamp(stamp)
        if stamp < self.start:
            return
        part = blended.loc[blended.weight != 0]
        if len(part):
            self.signals[stamp] = pd.Series(part.weight.to_numpy(dtype=float), index=part.symbol.to_numpy())
            for symbol in part.symbol:
                if symbol not in self.columns:
                    self.columns[symbol] = len(self.columns)

    def _row(self, k):
        stamp = self.start + k * HOUR
        values = np.zeros(len(self.columns))
        sig = self.signals.get(stamp)
        if sig is not None:
            # pivot_table(aggfunc="sum") of unique keys is the value itself
            values[[self.columns[s] for s in sig.index]] = sig.to_numpy()
        return values

    def _cum(self, k):
        while len(self.cum) <= k:
            row = self._row(len(self.cum))
            if not self.cum:
                self.cum.append(row)
            else:
                previous = self.cum[-1]
                if len(previous) < len(row):
                    previous = np.concatenate([previous, np.zeros(len(row) - len(previous))])
                self.cum.append(previous + row)
        out = self.cum[k]
        if len(out) < len(self.columns):
            out = np.concatenate([out, np.zeros(len(self.columns) - len(out))])
        return out

    def target_row(self, stamp):
        """Target weights of book row `stamp` (signals stamped stamp-13 .. stamp-2), Series by symbol."""
        stamp = pd.Timestamp(stamp)
        u = int((stamp - self.start) / HOUR)
        names = list(self.columns)
        if u < tracking.ENTRY_OFFSET_HOURS + 1:
            return pd.Series(0.0, index=pd.Index(names, dtype=object))
        upper = self._cum(u - tracking.ENTRY_OFFSET_HOURS - 1)
        k = u - tracking.EXIT_OFFSET_HOURS - 1
        lower = self._cum(k) if k >= 0 else np.zeros(len(names))
        values = (upper - lower) / tracking.SLEEVES
        return pd.Series(values, index=pd.Index(names, dtype=object))
