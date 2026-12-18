"""Point-in-time liquid USDT spot universe selection.

On each UTC decision day D, membership is built strictly from daily bars closed before D
(date <= D - 1). A USDT pair enters the universe when it has at least 90 days of unbroken
trading history, traded within the last 2 days, has a 30-day median quote volume >= 5M USDT,
and traded on at least 90% of those 30 days.

Stablecoins, fiat pairs, wrapped/staked duplicates, tokenized equities/ETFs, and leveraged tokens
are excluded. Leveraged pairs (e.g. *UP/*DOWN, *BULL/*BEAR) are excluded only from the first day
on which both sides of the pair have a closed bar, avoiding look-ahead bias.
"""

import numpy as np
import pandas as pd

from quant.nat import not_nat

DAY = not_nat(pd.Timedelta(days=1))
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
USDE BFUSD U RWUSD KGST BKRW
""".split()
)
FIAT_BASES = frozenset(
    "EUR GBP AUD TRY BRL RUB UAH NGN ZAR IDRT BIDR JPY PLN RON ARS CZK MXN COP".split()
)
WRAPPED_BASES = frozenset("WBTC WBETH BETH WETH STETH WSOL WNXM RENBTC BNSOL".split())
TOKENIZED_EQUITY_BASES = frozenset(
    """
AAOIB AAPLB ADBEB AGPUB ALABB AMATB AMCB AMDB AMZNB ANTB APPB ARMB ARTYB ASMLB ASTSB AVGOB AXTIB
BABAB BBB BEB BMNRB BNCB BOTB BRKBB BSPB CBRSB COHRB COINB COSTB CRCLB CRDOB CRMB CRWDB CRWVB
CYPHB DELLB DJTB DRAMB EWJB EWTB EWYB EWZB EWZSB FLNCB FRHCB FWDIB GEVB GLWB GMEB GOOGLB GPROB GSB
HIMSB HOODB HPEB IBITB IBMB IGVB INTCB INTWB IRENB IWMB JPMB KORUB KSTRB LITEB LLYB MDBB MELIB
METAB MINIMAXB MRNAB MRVLB MSFTB MSTRB MUB MUUB MVLLB NBISB NFLXB NOKB NUB NVDAB ORCLB PDDB PENGB
PLTRB PYPLB QCOMB QNTB QQQB RDDTB RKLBB SECZB SHAZB SKDDB SKHYB SKUUB SMCIB SMHB SNDKB SNXXB SOXLB
SOXSB SOXXB SPCXB SPYB SQQQB STXB TENCENTB TMFB TQQQB TSLAB TSMB TTWOB USARB USDEB UVXYB VSTB WDCB
WENB XIAOMIB ZHIPUB ZHONGJIB ZMB
""".split()
)
EXCLUDED_BASES = STABLE_BASES | FIAT_BASES | WRAPPED_BASES | TOKENIZED_EQUITY_BASES
LEVERAGED_PAIRS = (("UP", "DOWN"), ("BULL", "BEAR"))


def base_asset(symbol: str, quote: str = QUOTE) -> str:
    """Strip the quote suffix from a trading pair symbol."""
    if not symbol.endswith(quote):
        raise ValueError(f"{symbol} is not quoted in {quote}")
    return symbol[: -len(quote)]


def mechanical_exclusion(symbol: str) -> str:
    """Return the static exclusion category for a symbol, or '' if eligible."""
    base = base_asset(symbol)
    if base in STABLE_BASES:
        return "stablecoin"
    if base in FIAT_BASES:
        return "fiat"
    if base in WRAPPED_BASES:
        return "wrapped_or_staked_duplicate"
    if base in TOKENIZED_EQUITY_BASES:
        return "tokenized_equity"
    return ""


def leveraged_known_days(
    daily: pd.DataFrame, *, received_at: pd.Series | None = None
) -> dict[str, pd.Timestamp]:
    """Earliest joint availability of a pair's closed bars, optionally bounded by receipt."""
    available = daily.date + DAY
    if received_at is not None:
        # A late backfill can arrive after a more recent candle of the same symbol.
        available = available.mask(received_at.gt(available), received_at)
    first = {
        base_asset(symbol): stamp
        for symbol, stamp in available.groupby(daily.symbol, observed=True).min().items()
    }
    result: dict[str, pd.Timestamp] = {}
    for base, known in first.items():
        for pair in LEVERAGED_PAIRS:
            for suffix, counterpart in (pair, pair[::-1]):
                stem = base.removesuffix(suffix)
                partner = stem + counterpart
                if base.endswith(suffix) and partner in first:
                    jointly_known = max(known, first[partner])
                    result[base + QUOTE] = min(
                        result.get(base + QUOTE, jointly_known), jointly_known
                    )
    return result


def history_segments(
    traded: pd.Series, reset_after_gap_days: int = RESET_AFTER_GAP_DAYS
) -> pd.Series:
    """Assign consecutive segment IDs; any trading halt >= `reset_after_gap_days` restarts age."""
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
    """Compute trailing liquidity, coverage, and age statistics stamped by decision day.

    Each symbol's grid extends at most `reset_after_gap_days` past its last bar so halts
    and delistings behave identically for as long as they are indistinguishable live.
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
    """Apply age, recent-activity, median-volume, and coverage filters."""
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
    """Return eligible USDT pairs for every UTC day through `decision_through` (inclusive).

    Args:
        daily: DataFrame with columns `date` (UTC), `symbol`, `close`, `quote_volume`.
        decision_through: Latest UTC decision day (uses only bars with `date < decision_through`).

    Returns:
        DataFrame (`date`, `symbol`, `median_quote_volume_30d`) sorted by `(date, symbol)`.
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
