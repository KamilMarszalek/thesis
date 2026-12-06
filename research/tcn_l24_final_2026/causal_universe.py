"""Event-time universe for raw inputs to the frozen-model execution evaluation."""

import pandas as pd

from research.xsec import contract, universe

DAY = pd.Timedelta(days=1)
DAILY_FIELDS = ["close", "quote_volume"]
MEMBERSHIP_COLUMNS = ["date", "symbol", "median_quote_volume_30d"]


def splice_bars(parts, end_exclusive):
    """At equal candle times, retain the first source in the declared source order."""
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


def leveraged_known_days(panel):
    """Infer a name-pair flag once both names have a closed daily observation."""
    first = {
        universe.base_asset(symbol): day + DAY
        for symbol, day in panel.groupby("symbol").date.min().items()
    }
    result = {}
    for base, known in first.items():
        for pair in universe.LEVERAGED_PAIRS:
            for suffix, counterpart in (pair, pair[::-1]):
                stem = base.removesuffix(suffix)
                partner = stem + counterpart
                if stem and stem != base and partner in first:
                    jointly_known = max(known, first[partner])
                    result[base + "USDT"] = min(
                        result.get(base + "USDT", jointly_known), jointly_known
                    )
    return result


def membership(panel, decision_through):
    """Use only closed daily bars and an explicit last decision day (inclusive)."""
    daily = panel.loc[panel.date < decision_through]
    if daily.empty:
        return daily[["date", "symbol"]].assign(median_quote_volume_30d=pd.Series(dtype=float))
    stats = universe.trailing(
        daily,
        window=contract.TRAILING_WINDOW_DAYS,
        min_history_days=contract.MIN_HISTORY_DAYS,
        reset_after_gap_days=contract.RESET_AFTER_GAP_DAYS,
        decision_lag_days=contract.DECISION_LAG_DAYS,
        panel_end=decision_through,
    )
    known_day = pd.to_datetime(stats.symbol.map(leveraged_known_days(daily)), utc=True)
    nonleveraged = known_day.isna() | (stats.date < known_day)
    static = stats.symbol.map(universe.mechanical_exclusion).eq("")
    liquid = universe.eligible(
        stats, contract.VOLUME_FLOOR_USDT, contract.MIN_COVERAGE, contract.MAX_INACTIVE_DAYS
    )
    return stats.loc[static & nonleveraged & liquid, MEMBERSHIP_COLUMNS].sort_values(
        ["date", "symbol"],
        ignore_index=True,
    )
