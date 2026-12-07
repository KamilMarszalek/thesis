"""Observed perpetual funding: settlements known at each bar close, without authenticated receipts.

Row u is the kline with open time u; the book acts at its close C_u = u + 1h - 1 ms. Every
settlement with C_{u-1} < calc_time <= C_u is booked in row u, owned by the notional carried into
step u (before its forced exits and trade), cash = -notional * rate, several events summed.

Coverage of a cell is known only from settlements observed by C_u: COMPLETE when the latest one
has a finite rate and a known cadence and is no more than 1.5 cadences old, otherwise
UNKNOWN_START (nothing observed yet), UNKNOWN_RATE, UNKNOWN_INTERVAL or OVERDUE. A cell that is
not COMPLETE is reported as unknown exposure, never as zero funding.

This is the event-interval rule of FUNDING-CORRECTION-DESIGN-0 as run by the TCN_L24 causal
execution study, for live paper accounting. The authenticated, receipt-bound path is
`verified_funding` (C14).
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

HOUR_NS = 3_600_000_000_000
CLOSE_OFFSET_NS = HOUR_NS - 1_000_000
GAP_TOLERANCE = 1.5
COMPLETE = "COMPLETE"
UNKNOWN_START = "UNKNOWN_START"
UNKNOWN_RATE = "UNKNOWN_RATE"
UNKNOWN_INTERVAL = "UNKNOWN_INTERVAL"
OVERDUE = "OVERDUE"
RATE_COLUMN = "last_funding_rate"
INTERVAL_COLUMN = "funding_interval_hours"


def step_instants(grid: pd.DatetimeIndex) -> np.ndarray:
    """C_u in int64 ns for every open time u."""
    return pd.DatetimeIndex(grid).as_unit("ns").asi8 + CLOSE_OFFSET_NS


class ObservedFunding:
    """Settlements per symbol at their calc_time, as observed so far.

    `observations` maps a symbol to a frame indexed by UTC calc_time (unique, increasing) with
    columns last_funding_rate and funding_interval_hours. A caller must pass only settlements
    observed by the closes it asks about.
    """

    def __init__(self, observations: Mapping[str, pd.DataFrame]) -> None:
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for symbol, frame in observations.items():
            if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
                raise ValueError(f"Funding observations must be unique and ordered for {symbol}")
            self._cache[symbol] = (
                frame.index.as_unit("ns").asi8,
                frame[RATE_COLUMN].to_numpy(dtype=float),
                frame[INTERVAL_COLUMN].to_numpy(dtype=float),
            )

    def load(self, symbol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        return self._cache.get(symbol)

    def events_between(
        self, symbol: str, start_exclusive: pd.Timestamp, end_inclusive: pd.Timestamp
    ) -> tuple[np.ndarray, np.ndarray]:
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

    def coverage(self, symbols: list[str], grid: pd.DatetimeIndex) -> np.ndarray:
        """hours x symbols coverage status known at each close."""
        edges = step_instants(grid)
        status = np.full((len(edges), len(symbols)), UNKNOWN_START, dtype=object)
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
            elapsed = edges[seen] - HOUR_NS - times[i]
            stale = elapsed >= hours[i] * GAP_TOLERANCE * HOUR_NS
            status[seen, j] = np.where(
                ~rate_known,
                UNKNOWN_RATE,
                np.where(~cadence_known, UNKNOWN_INTERVAL, np.where(stale, OVERDUE, COMPLETE)),
            )
            # An invalid observed rate also makes the cell incomplete when a later valid
            # settlement in that same cell supplies the latest cadence.
            invalid = times[~np.isfinite(rates)]
            rows = np.searchsorted(edges, invalid, side="left")
            inside = (invalid > edges[0] - HOUR_NS) & (rows < len(edges))
            status[rows[inside], j] = UNKNOWN_RATE
        return status

    def funding(
        self, carried: np.ndarray, grid: pd.DatetimeIndex, symbols: list[str]
    ) -> np.ndarray:
        """hours x symbols cash of the settlements in each cell, owned by `carried` notional."""
        edges = step_instants(grid)
        out = np.zeros_like(carried)
        start, end = (
            pd.Timestamp(ns, unit="ns", tz="UTC") for ns in (edges[0] - HOUR_NS, edges[-1])
        )
        for j, symbol in enumerate(symbols):
            times, rates = self.events_between(symbol, start, end)
            valid = np.isfinite(rates)
            rows = np.searchsorted(edges, times[valid], side="left")
            np.add.at(out[:, j], rows, -carried[rows, j] * rates[valid])
        return out
