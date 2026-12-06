"""The one transformation XSEC-5 adds: a trailing mean of cross-sectional percentile ranks.

Nothing about the signal changes. The frozen Ridge prediction is ranked inside its own
cross-section, and the score a portfolio sees becomes the arithmetic mean of the last 72 of
those ranks. Ranking happens before averaging on purpose: the downstream book only reads
relative position, and a percentile rank has a stable [0, 1] scale, so a period in which the
raw Ridge output happens to be wider does not dominate the temporal average.

Two properties are load-bearing and are enforced rather than assumed. The window is 72
*consecutive* completed hourly timestamps, so a gap in an asset's prediction stream -- a halt,
a spell outside the universe, a redenomination that the universe rule already turns into a
history reset -- breaks the window and the asset must earn a full 72 hours again. And the
window never reaches across an outer scored window, because predictions on either side come
from different frozen fits and the first hours of a window would otherwise have to be filled
from a model that trained on those very timestamps.
"""

import numpy as np
import pandas as pd

WINDOW_HOURS = 72
WARMUP_HOURS = WINDOW_HOURS - 1
MIN_CROSS_SECTION = 20
RESET_AFTER_GAP_DAYS = 2
INSTANT = "instantaneous"
PERSISTENT = "persistent"


def cross_sectional_rank(frame, column, min_assets=MIN_CROSS_SECTION):
    """Percentile rank of a prediction inside its own timestamp, over eligible PIT assets.

    Returns the usable rows with the rank attached, rather than a bare series: the panel
    index repeats a timestamp once per asset, so a rank can only be matched back to its
    symbol by carrying the two together.
    """
    sizes = frame.groupby(level=0, sort=False).symbol.transform("size")
    usable = frame[(sizes >= min_assets) & np.isfinite(frame[column])][["symbol", column]].copy()
    usable["rank"] = usable.groupby(level=0, sort=False)[column].rank(
        method="average", pct=True
    )
    return usable


def wide_ranks(frame, column, min_assets=MIN_CROSS_SECTION):
    """Ranks as a dense timestamp x symbol grid, with every missing hour left missing."""
    ranked = cross_sectional_rank(frame, column, min_assets)
    table = ranked.reset_index().pivot_table(
        index="timestamp", columns="symbol", values="rank", aggfunc="first"
    )
    grid = pd.date_range(table.index.min(), table.index.max(), freq="h", tz="UTC")
    return table.reindex(grid)


def persistent_score(wide, window=WINDOW_HOURS):
    """Trailing mean of exactly `window` consecutive ranks; anything short yields nothing.

    min_periods equal to the window is what enforces 72/72: pandas counts only non-missing
    observations, so a single missing hour inside the trailing span removes the score rather
    than averaging over whatever happens to be there.
    """
    return wide.rolling(window=window, min_periods=window).mean()


def long_form(wide, name):
    out = wide.stack(future_stack=True).rename(name)
    out.index.names = ["timestamp", "symbol"]
    return out.dropna().reset_index()


def reset_points(daily_members, reset_after_gap_days=RESET_AFTER_GAP_DAYS):
    """First day of each trading segment, from daily membership alone.

    The universe rule already resets an asset's history after a gap of this length, so this
    reproduces the same segmentation from the membership record and lets verification assert
    that no persistence window straddles a reset.
    """
    out = {}
    for symbol, part in daily_members.groupby("symbol", sort=False):
        days = pd.DatetimeIndex(sorted(part.date.unique()))
        if len(days) == 0:
            continue
        gaps = days.to_series().diff().dt.days
        restarts = days[(gaps.isna() | (gaps > reset_after_gap_days)).to_numpy()]
        out[symbol] = restarts
    return out
