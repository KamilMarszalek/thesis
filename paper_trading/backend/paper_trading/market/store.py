"""Live market store: per-symbol Parquet files in the research layout, under the application's var/.

Layout (each file indexed like the Binance Vision archives the research code reads):

  <market_dir>/spot_1d/<SYMBOL>.parquet   index open_time (ms, UTC)  + kline fields + received_at
  <market_dir>/spot_1h/<SYMBOL>.parquet
  <market_dir>/perp_1h/<SYMBOL>.parquet
  <market_dir>/funding/<SYMBOL>.parquet   index calc_time (ms, UTC)  last_funding_rate, funding_interval_hours, received_at
  <market_dir>/metrics/<SYMBOL>/<SYMBOL>-metrics-<day>.zip           Binance Vision archive bytes as published

Writes are append-only and deduplicated: a stored row is never rewritten. If Binance returns a
different value for a closed candle already stored, the stored value is kept and the conflict is
counted (data-quality evidence). Files are replaced atomically (write temp, rename).
"""

import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = {
    "spot_1d": "open_time",
    "spot_1h": "open_time",
    "perp_1h": "open_time",
    "funding": "calc_time",
}


class LiveStore:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self._locks = {}
        self._guard = threading.Lock()
        self._last = {}

    def _lock(self, key: tuple[str, str]) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def path(self, kind: str, symbol: str) -> Path:
        return self.root / kind / f"{symbol}.parquet"

    def read(self, kind: str, symbol: str) -> pd.DataFrame | None:
        path = self.path(kind, symbol)
        if not path.is_file():
            return None
        return pd.read_parquet(path)

    def last(self, kind: str, symbol: str) -> pd.Timestamp | None:
        key = (kind, symbol)
        if key not in self._last:
            frame = self.read(kind, symbol)
            self._last[key] = None if frame is None or frame.empty else frame.index.max()
        return self._last[key]

    def symbols(self, kind: str) -> list[str]:
        directory = self.root / kind
        return sorted(p.stem for p in directory.glob("*.parquet")) if directory.is_dir() else []

    def append(
        self, kind: str, symbol: str, frame: pd.DataFrame | None, received_at: pd.Timestamp
    ) -> tuple[int, int]:
        """Append new rows; returns (added, conflicts)."""
        if frame is None or frame.empty:
            return 0, 0
        index_name = KINDS[kind]
        frame = frame.copy()
        frame.index.name = index_name
        frame["received_at"] = pd.Timestamp(received_at).tz_convert("UTC")
        with self._lock((kind, symbol)):
            existing = self.read(kind, symbol)
            conflicts = 0
            if existing is not None and not existing.empty:
                overlap = frame.index.intersection(existing.index)
                if len(overlap):
                    columns = [
                        c for c in frame.columns if c != "received_at" and c in existing.columns
                    ]
                    a = existing.loc[overlap, columns].to_numpy(dtype=float)
                    b = frame.loc[overlap, columns].to_numpy(dtype=float)
                    conflicts = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(axis=1).sum())
                new = frame.loc[~frame.index.isin(existing.index)]
                if new.empty:
                    return 0, conflicts
                merged = pd.concat([existing, new]).sort_index(kind="stable")
            else:
                new = frame
                merged = frame.sort_index(kind="stable")
            path = self.path(kind, symbol)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".parquet.tmp")
            merged.to_parquet(tmp)
            os.replace(tmp, path)
            self._last[(kind, symbol)] = merged.index.max()
            return len(new), conflicts

    # ------------------------------------------------------------------ metrics archives
    def metrics_dir(self) -> Path:
        return self.root / "metrics"

    def metrics_path(self, symbol: str, day: pd.Timestamp) -> Path:
        return self.metrics_dir() / symbol / f"{symbol}-metrics-{pd.Timestamp(day):%Y-%m-%d}.zip"

    def has_metrics(self, symbol: str, day: pd.Timestamp) -> bool:
        return self.metrics_path(symbol, day).is_file()

    def save_metrics(self, symbol: str, day: pd.Timestamp, content: bytes) -> bool:
        path = self.metrics_path(symbol, day)
        if path.is_file():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".zip.tmp")
        tmp.write_bytes(content)
        os.replace(tmp, path)
        return True
