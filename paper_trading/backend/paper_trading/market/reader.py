"""Perpetual closes and funding observations for the paper book, from archives + live store.

Precedence and cleaning are those of `evaluate_causal_execution.observations/market_inputs`:
sources in declared order, first source wins on a duplicate timestamp, stable sort, and a bar
with a non-finite or non-positive price is treated as absent (`futures.on_hourly_grid`).
Frames are cached per symbol and re-read only when a file changes.
"""

import threading
from pathlib import Path

import numpy as np
import pandas as pd

from research.tcn_l24_final_2026 import causal_execution as causal


class _Cached:
    def __init__(self, columns):
        self.columns = columns
        self.frames = {}
        self.lock = threading.Lock()

    def get(self, symbol, paths):
        key = tuple((str(p), p.stat().st_mtime_ns) for p in paths if p.is_file())
        with self.lock:
            hit = self.frames.get(symbol)
            if hit is not None and hit[0] == key:
                return hit[1]
        parts = [pd.read_parquet(Path(p), columns=self.columns) for p, _ in key]
        if parts:
            frame = pd.concat(parts)
            frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
            # One time unit for every lookup: a ms index probed with ns stamps falls back to a slow object path.
            frame.index = frame.index.as_unit("ns")
        else:
            frame = None
        with self.lock:
            self.frames[symbol] = (key, frame)
        return frame


class MarketReader:
    def __init__(self, market):
        self.market = market
        self._bars = _Cached(["open", "high", "low", "close"])
        self._funding = _Cached(["last_funding_rate", "funding_interval_hours"])

    def _paths(self, dirs, symbol):
        return [Path(d) / f"{symbol}.parquet" for d in dirs]

    def perp_closes(self, symbols, stamps):
        """Close of perp candle per stamp (rows) and symbol (columns); NaN when absent or malformed."""
        stamps = pd.DatetimeIndex(stamps).as_unit("ns")
        if len(stamps):
            self.market.guard(stamps[-1] + pd.Timedelta(hours=1))
        out = {}
        for symbol in symbols:
            bars = self._bars.get(symbol, self._paths(self.market.perp_hourly_dirs(), symbol))
            if bars is None:
                continue
            part = bars.reindex(stamps)
            price = part[["open", "high", "low", "close"]].to_numpy(dtype=float)
            bad = (~np.isfinite(price) | (price <= 0)).any(axis=1)
            out[symbol] = np.where(bad, np.nan, part.close.to_numpy(dtype=float))
        return pd.DataFrame(out, index=stamps, columns=list(symbols), dtype=float)

    def funding_events(self, symbols, known_at):
        """CausalFundingEvents built from observations with calc_time <= known_at."""
        known_at = pd.Timestamp(known_at)
        observations = {}
        for symbol in symbols:
            frame = self._funding.get(symbol, self._paths(self.market.funding_dirs(), symbol))
            if frame is None:
                continue
            frame = frame.loc[frame.index <= known_at]
            if len(frame):
                observations[symbol] = frame
        return causal.CausalFundingEvents(observations)
