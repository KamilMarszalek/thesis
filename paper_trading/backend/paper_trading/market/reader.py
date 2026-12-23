"""Perpetual closes, spot volatility closes, and funding observations from archives + live store.

Sources are read in declared order, the first source wins on a duplicate timestamp, rows are
stably sorted, and a bar with a non-finite or non-positive open, high, low or close is absent.
Frames are cached per symbol and re-read only when a file changes.
"""

import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from paper_trading.market.sources import DirectoryMarketData
from quant.funding import ObservedFunding
from quant.nat import not_nat
from quant.no_trade_band import VOL_BAND_LAG_HOURS, VOL_BAND_WINDOW_HOURS
from quant.no_trade_band import spot_vol_multipliers as compute_spot_vol_multipliers

OHLC_COLUMNS = ["open", "high", "low", "close"]


def _extract_clean_closes(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted `(ts_ns, close)` arrays with malformed OHLC rows masked to NaN."""
    ts_ns = pd.DatetimeIndex(frame.index).as_unit("ns").asi8
    ohlc = frame[OHLC_COLUMNS].to_numpy(dtype=np.float64)
    bad = (~np.isfinite(ohlc) | (ohlc <= 0.0)).any(axis=1)
    close = np.where(bad, np.nan, ohlc[:, 3])
    return ts_ns, close


def _normalize_ns_frame(frame: pd.DataFrame) -> pd.DataFrame:
    # One time unit for every lookup: a ms index probed with ns stamps falls back to a slow object path.
    frame.index = pd.DatetimeIndex(frame.index).as_unit("ns")
    return frame


class _SymbolCache[T]:
    """Thread-safe per-symbol Parquet cache invalidated when any source file mtime changes."""

    def __init__(self, columns: list[str], transform: Callable[[pd.DataFrame], T]) -> None:
        self.columns = columns
        self.transform = transform
        self.entries = {}
        self.lock = threading.Lock()

    def get(self, symbol: str, paths: list[Path], *, check_mtime: bool = True) -> T | None:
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
        parts = [pd.read_parquet(Path(p), columns=self.columns) for p, _ in key]
        if parts:
            frame = pd.concat(parts)
            frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
            value = self.transform(frame)
        else:
            value = None
        with self.lock:
            self.entries[symbol] = (key, value)
        return value


def _lookup_closes(
    entry: tuple[np.ndarray, np.ndarray], stamps_ns: np.ndarray
) -> np.ndarray | None:
    ts_ns, close = entry
    if not len(ts_ns) or ts_ns[-1] < stamps_ns.min() or ts_ns[0] > stamps_ns.max():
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
    def __init__(self, market: DirectoryMarketData) -> None:
        self.market = market
        self._bars = _SymbolCache(OHLC_COLUMNS, _extract_clean_closes)
        self._spot_bars = _SymbolCache(OHLC_COLUMNS, _extract_clean_closes)
        self._funding = _SymbolCache(
            ["last_funding_rate", "funding_interval_hours"], _normalize_ns_frame
        )
        self._archive_spot_paths = None

    def _paths(self, dirs: list[Path], symbol: str) -> list[Path]:
        return [Path(d) / f"{symbol}.parquet" for d in dirs]

    def _spot_symbol_paths(self, symbols: Iterable[str] | None = None) -> dict[str, list[Path]]:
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
            source = self._archive_spot_paths
        else:
            source = {s: list(ps) for s, ps in self._archive_spot_paths.items()}
            if live_dir.is_dir():
                for p in live_dir.glob("*.parquet"):
                    source.setdefault(p.stem, []).append(p)

        if symbols is None:
            return {s: source[s] for s in sorted(source)}
        return {s: source.get(s, []) for s in symbols}

    def _read_closes(
        self,
        cache: _SymbolCache[tuple[np.ndarray, np.ndarray]],
        path_map: dict[str, list[Path]],
        stamps: pd.DatetimeIndex | list[pd.Timestamp],
    ) -> pd.DataFrame:
        stamps = pd.DatetimeIndex(stamps).as_unit("ns")
        if len(stamps):
            self.market.guard(stamps.max() + pd.Timedelta(hours=1))
        names = list(path_map)
        if not len(stamps) or not names:
            return pd.DataFrame(index=stamps, columns=names, dtype=float)
        stamps_ns = stamps.asi8
        check_mtime = self.market.live_dir is not None
        out = {}
        for symbol, paths in path_map.items():
            if not paths:
                continue
            entry = cache.get(symbol, paths, check_mtime=check_mtime)
            if entry is None:
                continue
            vals = _lookup_closes(entry, stamps_ns)
            if vals is not None:
                out[symbol] = vals
        return pd.DataFrame(out, index=stamps, columns=names, dtype=float)

    def perp_closes(
        self, symbols: Iterable[str], stamps: pd.DatetimeIndex | list[pd.Timestamp]
    ) -> pd.DataFrame:
        """Close of perp candle per stamp (rows) and symbol (columns); NaN when absent or malformed."""
        dirs = self.market.perp_hourly_dirs()
        path_map = {symbol: self._paths(dirs, symbol) for symbol in symbols}
        return self._read_closes(self._bars, path_map, stamps)

    def spot_closes(
        self, stamps: pd.DatetimeIndex | list[pd.Timestamp], symbols: Iterable[str] | None = None
    ) -> pd.DataFrame:
        """Close of spot 1h candle per stamp (rows) and symbol (columns); NaN when absent or malformed."""
        return self._read_closes(self._spot_bars, self._spot_symbol_paths(symbols), stamps)

    def spot_vol_multipliers(self, stamp: pd.Timestamp, symbols: Iterable[str]) -> pd.Series:
        """Causal `r - 2h` relative spot volatility multipliers for book bar `stamp`."""
        stamp = not_nat(pd.Timestamp(stamp))
        symbols = list(symbols)
        if not symbols:
            return pd.Series(dtype=float)
        lag_stamp = stamp - pd.Timedelta(hours=VOL_BAND_LAG_HOURS)
        start = lag_stamp - pd.Timedelta(hours=VOL_BAND_WINDOW_HOURS)
        window = pd.date_range(start, lag_stamp, freq="h", tz="UTC")
        closes = self.spot_closes(window)
        return compute_spot_vol_multipliers(closes, pd.DatetimeIndex([stamp]), symbols).iloc[0]

    def funding_events(self, symbols: Iterable[str], known_at: pd.Timestamp) -> ObservedFunding:
        """Observed funding settlements with calc_time <= known_at."""
        known_at = not_nat(pd.Timestamp(known_at))
        check_mtime = self.market.live_dir is not None
        observations = {}
        for symbol in symbols:
            frame = self._funding.get(
                symbol,
                self._paths(self.market.funding_dirs(), symbol),
                check_mtime=check_mtime,
            )
            if frame is None:
                continue
            frame = frame.loc[frame.index <= known_at]
            if len(frame):
                observations[symbol] = frame
        return ObservedFunding(observations)
