"""Point-in-time spot universe: which USDT pairs are ranked on each UTC decision day.

The row labelled day D is built from daily bars closed before D (bars dated <= D-1). A pair is a
member when it has 90 days of unbroken trading history, traded in the last two days, its trailing
30-day median quote volume is at least 5 million USDT and it traded on 90 % of those days.
Stablecoins, fiat, wrapped or staked duplicates and leveraged-token pairs never enter. A
leveraged pair is excluded only from the day both of its names have a closed bar, so the rule
never looks ahead to listings that had not happened yet.

The arithmetic is the XSEC-0 research universe with the event-dated leveraged-pair rule of the
TCN_L24 execution study, unchanged.
"""

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
QUOTE = "USDT"
VOLUME_FLOOR_USDT = 5_000_000.0
MIN_HISTORY_DAYS = 90
TRAILING_WINDOW_DAYS = 30
MIN_COVERAGE = 0.9
MAX_INACTIVE_DAYS = 2
RESET_AFTER_GAP_DAYS = 2
DECISION_LAG_DAYS = 1
DAILY_FIELDS = ("close", "quote_volume")
MEMBERSHIP_COLUMNS = ["date", "symbol", "median_quote_volume_30d"]

STABLE_BASES = frozenset(
    """
USDC BUSD TUSD USDP PAX DAI FDUSD SUSD USDS USDSB USDSOLD UST USTC AEUR EURI XUSD USD1 PYUSD RLUSD
USDE BFUSD
""".split()
)
FIAT_BASES = frozenset(
    "EUR GBP AUD TRY BRL RUB UAH NGN ZAR IDRT BIDR JPY PLN RON ARS CZK MXN COP".split()
)
WRAPPED_BASES = frozenset("WBTC WBETH BETH WETH STETH WSOL WNXM RENBTC".split())
LEVERAGED_PAIRS = (("UP", "DOWN"), ("BULL", "BEAR"))


def base_asset(symbol: str, quote: str = QUOTE) -> str:
    if not symbol.endswith(quote):
        raise ValueError(f"{symbol} is not quoted in {quote}")
    return symbol[: -len(quote)]


def mechanical_exclusion(symbol: str) -> str:
    """Name-based reason a pair can never enter the ranked cross-section ("" if none)."""
    base = base_asset(symbol)
    if base in STABLE_BASES:
        return "stablecoin"
    if base in FIAT_BASES:
        return "fiat"
    if base in WRAPPED_BASES:
        return "wrapped_or_staked_duplicate"
    return ""


def leveraged_known_days(daily: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """First decision day a leveraged pair is identifiable: both names have a closed bar."""
    first = {
        base_asset(symbol): day + DAY for symbol, day in daily.groupby("symbol").date.min().items()
    }
    result: dict[str, pd.Timestamp] = {}
    for base, known in first.items():
        for pair in LEVERAGED_PAIRS:
            for suffix, counterpart in (pair, pair[::-1]):
                stem = base.removesuffix(suffix)
                partner = stem + counterpart
                if stem and stem != base and partner in first:
                    jointly_known = max(known, first[partner])
                    result[base + QUOTE] = min(
                        result.get(base + QUOTE, jointly_known), jointly_known
                    )
    return result


def history_segments(
    traded: pd.Series, reset_after_gap_days: int = RESET_AFTER_GAP_DAYS
) -> pd.Series:
    """Index of the trading segment of each day: a halt of `reset_after_gap_days` restarts age."""
    inactive = (~traded).astype(int)
    run = inactive.groupby(traded.cumsum()).cumsum()
    restart = traded & (run.shift(1).fillna(0) >= reset_after_gap_days)
    restart.iloc[0] = True
    return restart.cumsum()


def trailing(
    daily: pd.DataFrame,
    *,
    window: int = TRAILING_WINDOW_DAYS,
    min_history_days: int = MIN_HISTORY_DAYS,
    reset_after_gap_days: int = RESET_AFTER_GAP_DAYS,
    panel_end: pd.Timestamp | None = None,
    decision_lag_days: int = DECISION_LAG_DAYS,
) -> pd.DataFrame:
    """Trailing statistics labelled by the first decision day on which their bars are closed.

    Each symbol's grid runs past its last bar by the inactivity limit and no further, so a halt
    and a delisting look identical for exactly as long as they are indistinguishable live.
    """
    if decision_lag_days < 1:
        raise ValueError("A decision may not use the day's own unfinished candle")
    out = []
    horizon = pd.Timedelta(days=reset_after_gap_days)
    lag = pd.Timedelta(days=decision_lag_days)
    limit = pd.Timestamp(panel_end) if panel_end is not None else daily.date.max()
    for symbol, part in daily.groupby("symbol", sort=False):
        part = part.set_index("date").sort_index()
        last_bar = min(part.index.max() + horizon, limit - lag)
        if last_bar < part.index.min():
            continue
        grid = pd.date_range(part.index.min(), last_bar, freq="D", tz="UTC")
        wide = part.reindex(grid)
        traded = wide.quote_volume.notna() & (wide.quote_volume > 0)
        segment = history_segments(traded, reset_after_gap_days)
        started = pd.Series(grid, index=grid).groupby(segment).transform("min")
        frame = pd.DataFrame(index=grid)
        frame["symbol"] = symbol
        frame["traded"] = traded
        frame["segment"] = segment
        frame["quote_volume"] = wide.quote_volume
        frame["close"] = wide.close
        frame["median_quote_volume_30d"] = wide.quote_volume.rolling(window, min_periods=1).median()
        frame["coverage_30d"] = traded.rolling(window, min_periods=1).mean()
        frame["age_days"] = (grid - started).dt.days.to_numpy()
        frame["listing_age_days"] = (grid - grid[0]).days
        frame["eligible_age"] = frame.age_days >= min_history_days
        frame["daily_return"] = np.log(wide.close / wide.close.shift(1))
        frame["abs_return_30d"] = frame.daily_return.abs().rolling(window, min_periods=5).median()
        frame["bar_date"] = grid
        frame.index = grid + lag
        out.append(frame.reset_index(names="date"))
    return pd.concat(out, ignore_index=True)


def eligible(
    stats: pd.DataFrame,
    volume_floor: float = VOLUME_FLOOR_USDT,
    min_coverage: float = MIN_COVERAGE,
    gap_days: int = MAX_INACTIVE_DAYS,
) -> pd.Series:
    """Liquidity, coverage, age and recent-activity rule on trailing statistics."""
    recent = stats.groupby("symbol", sort=False).traded.transform(
        lambda s: s.rolling(gap_days, min_periods=1).max().astype(bool)
    )
    return (
        stats.eligible_age
        & recent
        & (stats.median_quote_volume_30d >= volume_floor)
        & (stats.coverage_30d >= min_coverage)
    )


def membership(daily: pd.DataFrame, decision_through: pd.Timestamp) -> pd.DataFrame:
    """Members of every day through `decision_through` (inclusive), from bars dated before it.

    `daily` holds columns date (UTC day), symbol, close, quote_volume. Returns columns date,
    symbol, median_quote_volume_30d, sorted by (date, symbol).
    """
    daily = daily.loc[daily.date < decision_through]
    if daily.empty:
        return daily[["date", "symbol"]].assign(median_quote_volume_30d=pd.Series(dtype=float))
    stats = trailing(daily, panel_end=decision_through)
    known_day = pd.to_datetime(stats.symbol.map(leveraged_known_days(daily)), utc=True)
    nonleveraged = known_day.isna() | (stats.date < known_day)
    static = stats.symbol.map(mechanical_exclusion).eq("")
    return stats.loc[static & nonleveraged & eligible(stats), MEMBERSHIP_COLUMNS].sort_values(
        ["date", "symbol"], ignore_index=True
    )
