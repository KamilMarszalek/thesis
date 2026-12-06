"""Canonical funding accounting, as frozen by FUNDING-CORRECTION-DESIGN-0.

A new module. The frozen `run_xsec2.panels`, `tracking.TrackedBook` and `economics.Book` are
not edited; the canonical books below reuse their trading paths untouched and replace only the
funding column (and therefore net_return).

Clock: row u is the kline with open_time u; the tracker acts at its close C_u = u + 1h - 1 ms.
Rule: every settlement with C_{u-1} < calc_time <= C_u is booked in row u, owned by the position
held through calc_time (carried into step u, before its forced exits and trade), valued at the
last mark observed at or before calc_time, cash = -notional * rate, several events summed, a
COMPLETE interval without events gives 0, and a non-COMPLETE interval gives UNKNOWN -- excluded
from observed funding and reported as unknown exposure, never as zero funding.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from research.xsec.economics import Book
from research.xsec.tracking import COST_ONE_WAY, TrackedBook

FUNDING = Path("data/raw/xsec2/funding")
END = pd.Timestamp("2026-01-01", tz="UTC")
HOUR_NS = 3_600_000_000_000
CLOSE_OFFSET_NS = HOUR_NS - 1_000_000
GAP_TOLERANCE = 1.5
COMPLETE, UNKNOWN_START, INTERNAL_GAP, UNKNOWN_END, NO_ARCHIVE = (
    "COMPLETE", "UNKNOWN_START", "INTERNAL_GAP", "UNKNOWN_END", "NO_ARCHIVE",
)


def step_instants(grid):
    """C_u in int64 ns for every open_time u."""
    return pd.DatetimeIndex(grid).as_unit("ns").asi8 + CLOSE_OFFSET_NS


class FundingEvents:
    """Per-symbol settlements at their actual calc_time, loaded once, strictly before 2026."""

    def __init__(self, directory=FUNDING, end=END):
        self.directory, self.end, self._cache = Path(directory), end, {}

    def load(self, symbol):
        if symbol not in self._cache:
            path = self.directory / f"{symbol}.parquet"
            if not path.exists():
                self._cache[symbol] = None
            else:
                raw = pd.read_parquet(path).sort_index()
                raw = raw[raw.index < self.end]
                hours = raw.funding_interval_hours.astype(float)
                hours = hours.fillna(hours.median()).fillna(8.0)
                self._cache[symbol] = (raw.index.as_unit("ns").asi8,
                                       raw.last_funding_rate.to_numpy(dtype=float),
                                       hours.to_numpy())
        return self._cache[symbol]

    def events_between(self, symbol, start_exclusive, end_inclusive):
        """Settlements with start < calc_time <= end, as (int64 ns times, rates)."""
        data = self.load(symbol)
        if data is None:
            return np.array([], dtype=np.int64), np.array([])
        times, rates, _ = data
        start = int(pd.Timestamp(start_exclusive).as_unit("ns").value)
        end = int(pd.Timestamp(end_inclusive).as_unit("ns").value)
        lo = np.searchsorted(times, start, side="right")
        hi = np.searchsorted(times, end, side="right")
        return times[lo:hi], rates[lo:hi]

    def interval_rate_sums(self, symbols, grid):
        """hours x symbols sum of rates in (C_{u-1}, C_u], via searchsorted and a cumulative sum."""
        edges = step_instants(grid)
        out = np.zeros((len(edges), len(symbols)))
        for j, symbol in enumerate(symbols):
            data = self.load(symbol)
            if data is None:
                continue
            times, rates, _ = data
            upto = np.searchsorted(times, edges, side="right")
            before = np.r_[np.searchsorted(times, edges[0] - HOUR_NS, side="right"), upto[:-1]]
            cumulative = np.r_[0.0, np.cumsum(rates)]
            out[:, j] = cumulative[upto] - cumulative[before]
        return out

    def coverage(self, symbols, grid):
        """hours x symbols FundingCoverage, with the frozen 1.5x-interval gap rule."""
        end = step_instants(grid)
        start = end - HOUR_NS
        out = np.full((len(end), len(symbols)), COMPLETE, dtype=object)
        for j, symbol in enumerate(symbols):
            data = self.load(symbol)
            if data is None or len(data[0]) == 0:
                out[:, j] = NO_ARCHIVE
                continue
            times, _, hours = data
            column = out[:, j]
            column[end < times[0]] = UNKNOWN_START
            horizon = times[-1] + int(hours[-1] * GAP_TOLERANCE * HOUR_NS)
            column[start >= horizon] = UNKNOWN_END
            spacing = np.diff(times)
            allowed = hours[:-1] * GAP_TOLERANCE * HOUR_NS
            for i in np.flatnonzero(spacing > allowed):
                inside = (start >= times[i]) & (end < times[i + 1]) & (column == COMPLETE)
                column[inside] = INTERNAL_GAP
        return out


_EVENTS = None


def default_events():
    global _EVENTS
    if _EVENTS is None:
        _EVENTS = FundingEvents()
    return _EVENTS


def ownership_event_loop(carried, grid, symbols, events, known):
    """Method A: walk every settlement and charge the position held through it.

    `carried[u, i]` is the notional carried into step u, valued at the last mark at or before
    C_{u-1}. A settlement s belongs to the first step u with s <= C_u; the position that entered
    at or before C_{u-1} < s and was still open at C_u >= s is exactly carried[u].
    """
    edges = step_instants(grid)
    out = np.zeros(len(edges))
    for j, symbol in enumerate(symbols):
        times, rates = events.events_between(symbol, pd.Timestamp(edges[0] - HOUR_NS, tz="UTC"),
                                             pd.Timestamp(edges[-1], tz="UTC"))
        rows = np.searchsorted(edges, times, side="left")
        for u, rate in zip(rows, rates, strict=True):
            if known[u, j]:
                out[u] -= carried[u, j] * rate
    return out


def interval_sum_funding(carried, rate_sums, known):
    """Method B: carried notional times the interval rate sum, over COMPLETE cells."""
    return -(np.where(known, carried * rate_sums, 0.0)).sum(axis=1)


class CanonicalFundingTrackedBook(TrackedBook):
    """TrackedBook's frozen trading path, canonical funding. Everything but funding is untouched."""

    replay = None          # set by the caller to the frozen bookprobe.replay
    recorder = None        # optional callable receiving attribution for every run
    events = None          # FundingEvents; the default loader when None

    def run(self):
        desired = pd.DataFrame(self.desired, index=self.grid, columns=self.symbols)
        price = pd.DataFrame(self.price, index=self.grid, columns=self.symbols)
        funding = pd.DataFrame(self.funding, index=self.grid, columns=self.symbols)
        frame, path, forced = type(self).replay(desired, price, funding, self.budget,
                                                self.cost_one_way, self.capital)
        post = path.to_numpy(dtype=float) * self.capital
        carried = np.vstack([np.zeros((1, post.shape[1])), post[:-1]])
        canonical, extra = canonical_funding(carried, self.grid, self.symbols, type(self).events)
        out = frame.copy()
        out["funding"] = canonical / self.capital
        out["net_return"] = out.price + out.funding + out.cost
        self.forced_exits = forced
        self.path = path
        if type(self).recorder is not None:
            type(self).recorder(kind="tracked", grid=self.grid, symbols=self.symbols, frame=frame,
                                canonical=out, owner_frozen=post, owner_canonical=carried,
                                rates_exact=self.funding, price=price, **extra)
        return out


def canonical_funding(carried, grid, symbols, events=None):
    """Both methods on one carried-notional path; returns method A and the diagnostics."""
    events = events or default_events()
    rate_sums = events.interval_rate_sums(symbols, grid)
    status = events.coverage(symbols, grid)
    known = status == COMPLETE
    a = ownership_event_loop(carried, grid, symbols, events, known)
    b = interval_sum_funding(carried, rate_sums, known)
    return a, dict(method_b=b, rate_sums=rate_sums, status=status, known=known)


def canonical_replay(desired, price, funding, budget, cost_one_way=COST_ONE_WAY, capital=1.0):
    """Drop-in for bookprobe.replay with canonical funding: (frame, path, forced)."""
    book = CanonicalFundingTrackedBook(desired, price, funding, budget, cost_one_way, capital)
    frame = book.run()
    return frame, book.path, book.forced_exits


class CanonicalFundingBook(Book):
    """XSEC-2's Book with canonical funding. Its size at row u is already the quantity held
    through (C_{u-1}, C_u]; the canonical rule changes the alignment of settlements and values
    the held quantity at the previous mark instead of close(u)."""

    recorder = None
    events = None

    def hourly(self):
        frame = super().hourly()
        size = self.size.to_numpy(dtype=float)
        previous = self.price.shift(1).to_numpy(dtype=float)
        carried = np.where(size != 0, size * np.nan_to_num(previous, nan=0.0), 0.0)
        canonical, extra = canonical_funding(carried, self.grid, self.symbols, type(self).events)
        out = frame.copy()
        out["funding"] = canonical
        out["net_return"] = out.price + out.funding + out.cost
        if type(self).recorder is not None:
            owner_frozen = size * np.nan_to_num(self.price.to_numpy(dtype=float), nan=0.0)
            type(self).recorder(kind="book", grid=self.grid, symbols=self.symbols, frame=frame,
                                canonical=out, owner_frozen=owner_frozen, owner_canonical=carried,
                                rates_exact=self.funding.to_numpy(dtype=float),
                                price=self.price,
                                missing_previous_mark=int(((size != 0) & np.isnan(previous)).sum()),
                                **extra)
        return out
