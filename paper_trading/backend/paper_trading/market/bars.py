"""Per-symbol Parquet bars from an ordered list of source directories (archives, then live store).

At equal candle times the first source in the declared order wins, then rows are stably sorted.
A read is bounded by `end_exclusive` (candle open time), so a caller only sees bars that opened
before the instant it is allowed to observe.
"""

import pandas as pd

DAILY_FIELDS = ["close", "quote_volume"]


def splice_bars(parts, end_exclusive):
    clipped = [part.loc[part.index < end_exclusive] for part in parts]
    if not clipped:
        return pd.DataFrame()
    bars = pd.concat(clipped)
    return bars.loc[~bars.index.duplicated(keep="first")].sort_index(kind="stable")


def read_bars(sources, symbol, columns, end_exclusive, *, start=None):
    paths = [source / f"{symbol}.parquet" for source in sources]
    filters = [("open_time", "<", end_exclusive.to_pydatetime())]
    if start is not None:
        filters.append(("open_time", ">=", start.to_pydatetime()))
    return splice_bars(
        [
            pd.read_parquet(path, columns=columns, filters=filters)
            for path in paths
            if path.is_file()
        ],
        end_exclusive,
    )


def load_daily(sources, end_exclusive):
    """Long frame (date, symbol, close, quote_volume) of every USDT pair's daily bars before the end."""
    symbols = sorted({path.stem for source in sources for path in source.glob("*USDT.parquet")})
    parts = []
    for symbol in symbols:
        bars = read_bars(sources, symbol, DAILY_FIELDS, end_exclusive)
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
