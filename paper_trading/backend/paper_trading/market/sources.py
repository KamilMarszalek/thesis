"""Market data sources: per-symbol Parquet directories and daily Binance metrics archives.

Bars are read per symbol from an ordered list of directories, first source wins on duplicate
timestamps (`market.bars`). The application keeps exactly that layout:

  archives (read-only research data, Binance Vision)  ->  live store (REST, this application)

so the same readers see historical and live data without knowing which is which.

`as_of` makes any read that reaches past the controlled clock fail loudly: in replay and in
tests the data layer itself enforces that nothing later than "now" can be observed.
"""

import io
import zipfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

METRIC_FIELDS = [
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]


class FutureReadError(RuntimeError):
    """A read asked for data later than the controlled clock allows."""


@lru_cache(maxsize=4096)
def _read_metric_zip(path):
    with zipfile.ZipFile(io.BytesIO(Path(path).read_bytes())) as archive:
        return pd.read_csv(archive.open(archive.namelist()[0]))


class DirectoryMarketData:
    """Archives plus an optional live store, with an optional as-of guard."""

    def __init__(self, archives, live_dir=None, as_of=None):
        self.archives = archives
        self.live_dir = Path(live_dir) if live_dir else None
        self.as_of = as_of  # callable returning the latest observable instant, or None

    def _with_live(self, archive_dirs, kind):
        dirs = [Path(d) for d in archive_dirs]
        if self.live_dir is not None:
            dirs.append(self.live_dir / kind)
        return dirs

    def guard(self, end):
        if self.as_of is not None and pd.Timestamp(end) > self.as_of():
            raise FutureReadError(f"read until {end} after as-of {self.as_of()}")

    def daily_dirs(self):
        return self._with_live(self.archives.spot_1d, "spot_1d")

    def spot_hourly_dirs(self):
        return self._with_live(self.archives.spot_1h, "spot_1h")

    def perp_hourly_dirs(self):
        return self._with_live(self.archives.perp_1h, "perp_1h")

    def funding_dirs(self):
        return self._with_live(self.archives.funding, "funding")

    def metrics_snapshots(self, symbol, start, end):
        """Raw 5-minute Binance metrics snapshots with create_time in [start, end)."""
        self.guard(end)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        parts = []
        covered = set()
        directories = [Path(d) for d in self.archives.metrics]
        if self.live_dir is not None:
            directories.append(self.live_dir / "metrics")  # Vision zips fetched by the application
        for day in pd.date_range(
            start.floor("D"), (end - pd.Timedelta(microseconds=1)).floor("D"), freq="D"
        ):
            for directory in directories:
                path = directory / symbol / f"{symbol}-metrics-{day:%Y-%m-%d}.zip"
                if path.is_file():
                    parts.append(_read_metric_zip(str(path)))
                    covered.add(day)
                    break
        if not parts:
            return None
        frame = pd.concat(parts, ignore_index=True)
        stamps = pd.to_datetime(frame.create_time, utc=True)
        return frame.loc[(stamps >= start) & (stamps < end)].reset_index(drop=True)


def metrics_hourly(snapshots):
    """Hourly last-valid projection of 5-minute metrics snapshots (TCN_L24 regime producer).

    Hour label h holds, per column, the last non-missing value among snapshots with create_time
    in [h, h + 1h); it is known at h + 1h.
    """
    full = snapshots.copy()
    full["create_time"] = pd.to_datetime(full["create_time"], utc=True).dt.as_unit("ns")
    full = (
        full.drop_duplicates(subset=["create_time"])
        .sort_values("create_time")
        .set_index("create_time")
    )
    return full.resample("1h").last()
