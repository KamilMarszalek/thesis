"""Per-symbol Parquet bars from an ordered list of source directories (archives, then live store).

At equal candle times the first source in the declared order wins, then rows are stably sorted.
A read is bounded by `end_exclusive` (candle open time), so a caller only sees bars that opened
before the instant it is allowed to observe.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DAILY_FIELDS = ["close", "quote_volume"]


def splice_bars(parts: list[pd.DataFrame], end_exclusive: pd.Timestamp) -> pd.DataFrame:
    clipped = [part.loc[part.index < end_exclusive] for part in parts]
    if not clipped:
        return pd.DataFrame()
    bars = pd.concat(clipped)
    return bars.loc[~bars.index.duplicated(keep="first")].sort_index(kind="stable")


def read_bars(
    sources: list[Path],
    symbol: str,
    columns: list[str],
    end_exclusive: pd.Timestamp,
    *,
    start: pd.Timestamp | None = None,
    include_receipt: bool = False,
) -> pd.DataFrame:
    paths = [source / f"{symbol}.parquet" for source in sources]
    filters = [("open_time", "<", end_exclusive.to_pydatetime())]
    if start is not None:
        filters.append(("open_time", ">=", start.to_pydatetime()))
    parts = []
    for path in paths:
        if path.is_file():
            fields = columns
            if include_receipt and "received_at" in pq.read_schema(path).names:
                fields = [*columns, "received_at"]
            parts.append(pd.read_parquet(path, columns=fields, filters=filters))
    return splice_bars(parts, end_exclusive)


def load_daily(sources: list[Path], end_exclusive: pd.Timestamp) -> pd.DataFrame:
    """Daily USDT bars before the end, retaining live receipt times if supplied."""
    symbols = sorted({path.stem for source in sources for path in source.glob("*USDT.parquet")})
    parts = []
    for symbol in symbols:
        bars = read_bars(sources, symbol, DAILY_FIELDS, end_exclusive, include_receipt=True)
        if not bars.empty:
            parts.append(bars.rename_axis("date").reset_index().assign(symbol=symbol))
    if not parts:
        return pd.DataFrame(
            {
                "date": pd.DatetimeIndex([], tz="UTC"),
                "symbol": pd.Series(dtype=str),
                **{column: pd.Series(dtype=float) for column in DAILY_FIELDS},
            }
        )
    return pd.concat(parts, ignore_index=True)
