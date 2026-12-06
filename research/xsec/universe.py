"""Point-in-time eligibility for a cross-sectional crypto universe.

Every quantity here is a trailing statistic: the value attached to day d is computed from
bars with open_time <= d and never from a later bar. Assets that stopped trading stay in
the panel until their real last bar and drop out afterwards by the activity rule alone,
so the universe is never conditioned on surviving to the end of the sample.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DEST = Path("data/raw/xsec0/spot_1d")
MAX_DATE = pd.Timestamp("2026-01-01", tz="UTC")

# Frozen mechanical exclusions (XSEC-0 candidates; no predictive result informs them).
# Names are only the first screen. A peg is also detectable from price behaviour alone,
# which catches pegged assets no hand-written list anticipates.
STABLE_BASES = {
    "USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "SUSD", "USDS", "USDSB",
    "USDSOLD", "UST", "USTC", "AEUR", "EURI", "XUSD", "USD1", "PYUSD", "RLUSD",
    "USDE", "BFUSD",
}
FIAT_BASES = {"EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UAH", "NGN", "ZAR", "IDRT", "BIDR",
              "JPY", "PLN", "RON", "ARS", "CZK", "MXN", "COP"}
WRAPPED_BASES = {"WBTC", "WBETH", "BETH", "WETH", "STETH", "WSOL", "WNXM", "RENBTC"}
LEVERAGED_PAIRS = (("UP", "DOWN"), ("BULL", "BEAR"))
PEG_ABS_RETURN_FLOOR = 0.0005


def base_asset(symbol, quote="USDT"):
    if not symbol.endswith(quote):
        raise ValueError(f"{symbol} is not quoted in {quote}")
    return symbol[: -len(quote)]


def leveraged_tokens(symbols):
    """Binance leveraged tokens always ship as a matched pair on the same underlying.

    Requiring the counterpart to exist in the archive separates BTCUP/BTCDOWN from
    genuine assets whose ticker merely ends in those letters, such as JUP or SYRUP.
    """
    bases = {base_asset(s) for s in symbols}
    found = set()
    for long_suffix, short_suffix in LEVERAGED_PAIRS:
        for base in bases:
            for own, other in ((long_suffix, short_suffix), (short_suffix, long_suffix)):
                stem = base[: -len(own)]
                if base.endswith(own) and stem and stem + other in bases:
                    found.add(base)
    return found


def mechanical_exclusion(symbol, leveraged=frozenset()):
    """Name-based reasons an asset can never enter the ranked cross-section."""
    base = base_asset(symbol)
    if base in STABLE_BASES:
        return "stablecoin"
    if base in FIAT_BASES:
        return "fiat"
    if base in WRAPPED_BASES:
        return "wrapped_or_staked_duplicate"
    if base in leveraged:
        return "leveraged_token"
    return ""


def load_panel(dest=DEST, max_date=MAX_DATE):
    """Long daily panel. The date filter is applied per file, before concatenation."""
    frames = []
    for path in sorted(Path(dest).glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame = frame[frame.index < max_date]
        if frame.empty:
            continue
        frame = frame.assign(symbol=path.stem)
        frames.append(frame.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.rename(columns={"open_time": "date"})
    if panel.date.max() >= max_date:
        raise ValueError("Panel reaches the holdout")
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def life_table(panel):
    """First and last observed bar per symbol -- the archive's listing/delisting evidence."""
    grouped = panel.groupby("symbol")
    table = pd.DataFrame(
        dict(
            first_bar=grouped.date.min(),
            last_bar=grouped.date.max(),
            bars=grouped.size(),
            median_quote_volume=grouped.quote_volume.median(),
        )
    )
    table["calendar_days"] = (table.last_bar - table.first_bar).dt.days + 1
    table["coverage"] = table.bars / table.calendar_days
    leveraged = leveraged_tokens(table.index)
    table["exclusion"] = [mechanical_exclusion(s, leveraged) for s in table.index]
    return table.reset_index()


def history_segments(traded, reset_after_gap_days=2):
    """Index of the trading segment each day belongs to.

    A halt long enough to break the quote stream also breaks the asset's usable history.
    LUNA stopped on 2022-05-13 and came back on 2022-05-31 at a price 178 000 times lower
    after a redenomination; a momentum window that reaches across that gap measures the
    redenomination, not the market. Counting age from the restart instead of from the
    original listing is the mechanical fix, and it needs no knowledge of why the halt
    happened.
    """
    inactive = (~traded).astype(int)
    run = inactive.groupby(traded.cumsum()).cumsum()
    restart = traded & (run.shift(1).fillna(0) >= reset_after_gap_days)
    restart.iloc[0] = True
    return restart.cumsum()


def trailing(
    panel,
    window=30,
    min_history_days=90,
    reset_after_gap_days=2,
    panel_end=None,
    decision_lag_days=1,
):
    """Trailing statistics labelled by the first day on which they are actually knowable.

    A daily candle stamped D opens at 00:00 and is only complete at 24:00, so it carries
    information from the whole of day D. A decision taken at any hour of day D therefore may
    use completed candles up to D-1 and no further. Rather than shifting values after the
    fact, each row is labelled with the first decision day on which its inputs are closed:
    the row named D is built from bars up to D-1. Every column below is a completed-bar
    statistic under that label, so nothing downstream has to remember to lag anything.

    Each symbol's grid also runs past its last bar by the inactivity limit, and no further.
    That tail matters: without it a symbol has rows during a halt only when it later resumes,
    so its very presence in the cross-section would depend on the future. With it, a halt and
    a delisting look identical for exactly as long as they are indistinguishable in real
    time, and the asset then drops out on the activity rule alone.
    """
    if decision_lag_days < 1:
        raise ValueError("A decision may not use the day's own unfinished candle")
    out = []
    horizon = pd.Timedelta(days=reset_after_gap_days)
    lag = pd.Timedelta(days=decision_lag_days)
    limit = pd.Timestamp(panel_end) if panel_end is not None else panel.date.max()
    for symbol, part in panel.groupby("symbol", sort=False):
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


def eligible(stats, volume_floor, min_coverage=0.9, gap_days=2):
    """Candidate point-in-time rule. Every input is a trailing statistic."""
    recent = stats.groupby("symbol", sort=False).traded.transform(
        lambda s: s.rolling(gap_days, min_periods=1).max().astype(bool)
    )
    return (
        stats.eligible_age
        & recent
        & (stats.median_quote_volume_30d >= volume_floor)
        & (stats.coverage_30d >= min_coverage)
    )
