"""Perpetual futures funding settlements and data-coverage checks.

Each hourly bar `u` closes at `C_u = u + 1h - 1ms`. Every funding settlement with
`C_{u-1} < calc_time <= C_u` is booked on row `u` against the position notional carried into
that hour (`cash = -notional * rate`).

Coverage is evaluated strictly from settlements observed by `C_u`:
  - `COMPLETE`: latest settlement has finite rate, known cadence, and is <= 1.5 cadences old.
  - Otherwise one of `UNKNOWN_START`, `UNKNOWN_RATE`, `UNKNOWN_INTERVAL`, or `OVERDUE`.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from quant.nat import not_nat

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
    """Bar close timestamps `C_u = u + 1h - 1ms` as int64 nanoseconds."""
    return pd.DatetimeIndex(grid).as_unit("ns").asi8 + CLOSE_OFFSET_NS


class ObservedFunding:
    """In-memory index of funding settlements observed up to the current clock.

    Args:
        observations: Mapping of symbol -> DataFrame indexed by unique, increasing UTC `calc_time`
            with columns `last_funding_rate` and `funding_interval_hours`.
    """

    def __init__(self, observations: Mapping[str, pd.DataFrame]) -> None:
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for symbol, frame in observations.items():
            if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
                raise ValueError(f"Funding observations must be unique and ordered for {symbol}")
            self._cache[symbol] = (
                pd.DatetimeIndex(frame.index).as_unit("ns").asi8,
                frame[RATE_COLUMN].to_numpy(dtype=float),
                frame[INTERVAL_COLUMN].to_numpy(dtype=float),
            )

    def load(self, symbol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        return self._cache.get(symbol)

    def events_between(
        self, symbol: str, start_exclusive: pd.Timestamp, end_inclusive: pd.Timestamp
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(calc_times_ns, rates)` in `(start_exclusive, end_inclusive]`."""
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
        """Return `[hours, symbols]` array of coverage status strings known at each bar close."""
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
            # Any invalid rate marks the cell incomplete, even if a later valid rate also arrived.
            invalid = times[~np.isfinite(rates)]
            rows = np.searchsorted(edges, invalid, side="left")
            inside = (invalid > edges[0] - HOUR_NS) & (rows < len(edges))
            status[rows[inside], j] = UNKNOWN_RATE
        return status

    def funding(
        self, carried: np.ndarray, grid: pd.DatetimeIndex, symbols: list[str]
    ) -> np.ndarray:
        """Return `[hours, symbols]` funding cash flows (`-carried * rate`) per bar interval."""
        edges = step_instants(grid)
        out = np.zeros_like(carried)
        start, end = (
            not_nat(pd.Timestamp(ns, unit="ns", tz="UTC")) for ns in (edges[0] - HOUR_NS, edges[-1])
        )
        for j, symbol in enumerate(symbols):
            times, rates = self.events_between(symbol, start, end)
            valid = np.isfinite(rates)
            rows = np.searchsorted(edges, times[valid], side="left")
            np.add.at(out[:, j], rows, -carried[rows, j] * rates[valid])
        return out
