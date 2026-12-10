"""Perpetual closes, spot volatility closes, and funding observations from archives + live store.

Sources are read in declared order, the first source wins on a duplicate timestamp, rows are
stably sorted, and a bar with a non-finite or non-positive open, high, low or close is absent.
Frames are cached per symbol and re-read only when a file changes.
"""

import threading
from pathlib import Path

import numpy as np
import pandas as pd

from quant.execution import (
    VOL_BAND_LAG_HOURS,
    VOL_BAND_WINDOW_HOURS,
)
from quant.execution import (
    spot_vol_multipliers as compute_spot_vol_multipliers,
)
from quant.funding import ObservedFunding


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


class _CachedCloses:
    """Per-symbol clean positive OHLC close cache stored as sorted `(ts_ns, close)` arrays."""

    COLUMNS = ["open", "high", "low", "close"]

    def __init__(self):
        self.entries = {}
        self.lock = threading.Lock()

    def get(self, symbol, paths, *, check_mtime=True):
        if not check_mtime:
            with self.lock:
                hit = self.entries.get(symbol)
                if hit is not None:
                    return hit[1]
        key = tuple((str(p), p.stat().st_mtime_ns) for p in paths if p.is_file())
        with self.lock:
            hit = self.entries.get(symbol)
            if hit is not None and hit[0] == key:
                return hit[1]
        parts = [pd.read_parquet(Path(p), columns=self.COLUMNS) for p, _ in key]
        if parts:
            frame = pd.concat(parts)
            frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
            ts_ns = pd.DatetimeIndex(frame.index).as_unit("ns").asi8
            ohlc = frame[self.COLUMNS].to_numpy(dtype=np.float64)
            bad = (~np.isfinite(ohlc) | (ohlc <= 0.0)).any(axis=1)
            close = np.where(bad, np.nan, ohlc[:, 3])
            entry = (ts_ns, close)
        else:
            entry = None
        with self.lock:
            self.entries[symbol] = (key, entry)
        return entry


def _lookup_closes(entry, stamps_ns):
    ts_ns, close = entry
    if not len(ts_ns) or ts_ns[-1] < stamps_ns[0] or ts_ns[0] > stamps_ns[-1]:
        return None
    pos = np.searchsorted(ts_ns, stamps_ns)
    in_bounds = pos < len(ts_ns)
    matched = np.zeros(len(stamps_ns), dtype=bool)
    matched[in_bounds] = ts_ns[pos[in_bounds]] == stamps_ns[in_bounds]
    if not matched.any():
        return None
    vals = np.full(len(stamps_ns), np.nan, dtype=np.float64)
    vals[matched] = close[pos[matched]]
    return vals


class MarketReader:
    def __init__(self, market):
        self.market = market
        self._bars = _CachedCloses()
        self._spot_bars = _CachedCloses()
        self._funding = _Cached(["last_funding_rate", "funding_interval_hours"])
        self._archive_spot_paths = None

    def _paths(self, dirs, symbol):
        return [Path(d) / f"{symbol}.parquet" for d in dirs]

    def _spot_symbol_paths(self, symbols=None):
        """Return `{symbol: [existing_parquet_paths]}` across archive + optional live spot dirs."""
        dirs = [Path(d) for d in self.market.spot_hourly_dirs()]
        live_dir = self.market.live_dir / "spot_1h" if self.market.live_dir is not None else None
        archive_dirs = [d for d in dirs if live_dir is None or d != live_dir]

        if self._archive_spot_paths is None:
            found = {}
            for d in archive_dirs:
                if not d.is_dir():
                    continue
                for p in d.glob("*.parquet"):
                    found.setdefault(p.stem, []).append(p)
            self._archive_spot_paths = found

        if live_dir is None:
            if symbols is None:
                return {s: self._archive_spot_paths[s] for s in sorted(self._archive_spot_paths)}
            return {s: self._archive_spot_paths.get(s, []) for s in symbols}

        combined = {s: list(ps) for s, ps in self._archive_spot_paths.items()}
        if live_dir.is_dir():
            for p in live_dir.glob("*.parquet"):
                combined.setdefault(p.stem, []).append(p)
        if symbols is None:
            return {s: combined[s] for s in sorted(combined)}
        return {s: combined.get(s, []) for s in symbols}

    def perp_closes(self, symbols, stamps):
        """Close of perp candle per stamp (rows) and symbol (columns); NaN when absent or malformed."""
        stamps = pd.DatetimeIndex(stamps).as_unit("ns")
        if len(stamps):
            self.market.guard(stamps[-1] + pd.Timedelta(hours=1))
        symbols = list(symbols)
        if not len(stamps) or not symbols:
            return pd.DataFrame(index=stamps, columns=symbols, dtype=float)
        stamps_ns = stamps.asi8
        dirs = self.market.perp_hourly_dirs()
        check_mtime = self.market.live_dir is not None
        out = {}
        for symbol in symbols:
            entry = self._bars.get(symbol, self._paths(dirs, symbol), check_mtime=check_mtime)
            if entry is None:
                continue
            vals = _lookup_closes(entry, stamps_ns)
            if vals is not None:
                out[symbol] = vals
        return pd.DataFrame(out, index=stamps, columns=symbols, dtype=float)

    def spot_closes(self, stamps, symbols=None):
        """Close of spot 1h candle per stamp (rows) and symbol (columns); NaN when absent or malformed."""
        stamps = pd.DatetimeIndex(stamps).as_unit("ns")
        if len(stamps):
            self.market.guard(stamps[-1] + pd.Timedelta(hours=1))
        path_map = self._spot_symbol_paths(symbols)
        names = list(path_map)
        if not len(stamps) or not names:
            return pd.DataFrame(index=stamps, columns=names, dtype=float)
        stamps_ns = stamps.asi8
        check_mtime = self.market.live_dir is not None
        out = {}
        for symbol, paths in path_map.items():
            if not paths:
                continue
            entry = self._spot_bars.get(symbol, paths, check_mtime=check_mtime)
            if entry is None:
                continue
            vals = _lookup_closes(entry, stamps_ns)
            if vals is not None:
                out[symbol] = vals
        return pd.DataFrame(out, index=stamps, columns=names, dtype=float)

    def spot_vol_multipliers(self, stamp, symbols):
        """Causal `r - 2h` relative spot volatility multipliers for book bar `stamp`."""
        stamp = pd.Timestamp(stamp)
        symbols = list(symbols)
        if not symbols:
            return pd.Series(dtype=float)
        lag_stamp = stamp - pd.Timedelta(hours=VOL_BAND_LAG_HOURS)
        start = lag_stamp - pd.Timedelta(hours=VOL_BAND_WINDOW_HOURS)
        window = pd.date_range(start, lag_stamp, freq="h", tz="UTC")
        closes = self.spot_closes(window)
        return compute_spot_vol_multipliers(closes, pd.DatetimeIndex([stamp]), symbols).iloc[0]

    def funding_events(self, symbols, known_at):
        """Observed funding settlements with calc_time <= known_at."""
        known_at = pd.Timestamp(known_at)
        observations = {}
        for symbol in symbols:
            frame = self._funding.get(symbol, self._paths(self.market.funding_dirs(), symbol))
            if frame is None:
                continue
            frame = frame.loc[frame.index <= known_at]
            if len(frame):
                observations[symbol] = frame
        return ObservedFunding(observations)
