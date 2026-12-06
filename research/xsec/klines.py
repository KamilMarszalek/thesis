"""Parsing of Binance Vision monthly kline archives into a tidy frame.

Two archive quirks are handled explicitly because they silently corrupt a naive read:
files written from 2025 onward carry a CSV header row, and some carry open_time in
microseconds rather than milliseconds.
"""

import io
import zipfile

import pandas as pd

COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]
MICROSECOND_THRESHOLD = 1e15


def parse_zip(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected one csv, got {names}")
        raw = archive.read(names[0])
    head = raw[:20].decode("utf-8", "replace")
    frame = pd.read_csv(
        io.BytesIO(raw),
        names=COLUMNS,
        header=0 if head.startswith("open_time") else None,
        usecols=range(len(COLUMNS)),
    )
    for column in COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    # Binance switched open_time to microseconds during 2025 and at least one archive
    # (KLAYUSDT-1d-2024-10) carries both widths in the same file, so the unit is decided
    # per row rather than per file.
    microsecond = frame.open_time > MICROSECOND_THRESHOLD
    frame.loc[microsecond, "open_time"] //= 1000
    frame["open_time"] = pd.to_datetime(frame.open_time, unit="ms", utc=True)
    frame = frame.drop(columns=["close_time", "ignore"])
    frame = frame.set_index("open_time").sort_index()
    frame.attrs["microsecond_rows"] = int(microsecond.sum())
    frame.attrs["mixed_units"] = bool(0 < microsecond.sum() < len(microsecond))
    return frame
