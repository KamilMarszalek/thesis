"""Binance USD-M perpetual data: klines and funding, parsed from the monthly archive.

Funding files carry `calc_time, funding_interval_hours, last_funding_rate`, one row per
settlement. A position open across a settlement instant pays the rate if it is long and the
rate is positive, and receives it if the rate is negative; the short side is the mirror.
Nothing here decides which positions exist -- that is the portfolio's job -- and funding is
never used to pick an asset.
"""

import io
import zipfile

import numpy as np
import pandas as pd

FUNDING_COLUMNS = ["calc_time", "funding_interval_hours", "last_funding_rate"]
MICROSECOND_THRESHOLD = 1e15


def _to_utc(series):
    """Binance switched some archives to microseconds mid-2025; decide per row, not per file."""
    values = pd.to_numeric(series, errors="coerce")
    microsecond = values > MICROSECOND_THRESHOLD
    values = values.where(~microsecond, values // 1000)
    return pd.to_datetime(values, unit="ms", utc=True)


def parse_funding(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected one csv, got {names}")
        raw = archive.read(names[0])
    head = raw[:20].decode("utf-8", "replace")
    frame = pd.read_csv(
        io.BytesIO(raw),
        names=FUNDING_COLUMNS,
        header=0 if head.startswith("calc_time") else None,
        usecols=range(len(FUNDING_COLUMNS)),
    )
    frame["calc_time"] = _to_utc(frame.calc_time)
    frame["funding_interval_hours"] = pd.to_numeric(
        frame.funding_interval_hours, errors="coerce"
    )
    frame["last_funding_rate"] = pd.to_numeric(frame.last_funding_rate, errors="coerce")
    frame = frame.dropna(subset=["calc_time"]).set_index("calc_time").sort_index()
    return frame[~frame.index.duplicated(keep="first")]


def on_hourly_grid(bars, start, end):
    """Perp bars on the unbroken hourly clock, with malformed prices removed."""
    bars = bars[(bars.index >= start) & (bars.index < end)]
    if bars.empty:
        return None
    grid = pd.date_range(bars.index.min(), bars.index.max(), freq="h", tz="UTC")
    wide = bars.reindex(grid)
    price = wide[["open", "high", "low", "close"]]
    bad = (~np.isfinite(price) | (price <= 0)).any(axis=1)
    wide.loc[bad, ["open", "high", "low", "close", "quote_volume"]] = np.nan
    return wide


def funding_between(rates, entry, exit_time):
    """Sum of funding rates settled in (entry, exit]. Empty where the position is flat."""
    if rates is None or rates.empty:
        return 0.0
    window = rates.loc[(rates.index > entry) & (rates.index <= exit_time)]
    return float(window.last_funding_rate.sum())


def funding_matrix(rates, entries, exits):
    """Vectorised funding sums for many (entry, exit] pairs sharing one rate series."""
    if rates is None or rates.empty:
        return np.zeros(len(entries))
    stamps = rates.index.to_numpy()
    cumulative = np.r_[0.0, np.cumsum(rates.last_funding_rate.to_numpy())]
    after_entry = np.searchsorted(stamps, entries.to_numpy(), side="right")
    through_exit = np.searchsorted(stamps, exits.to_numpy(), side="right")
    return cumulative[through_exit] - cumulative[after_entry]
