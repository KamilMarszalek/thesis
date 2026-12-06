"""Parameterised rebuild of the frozen universe and feature panel for an arbitrary end date.

The frozen build hard-codes its end at the holdout boundary in three places: the download
guard, `panel.END`, and the universe digest check that compares a re-derived membership table
against the development freeze. None of those are wrong -- they are what kept 2026 closed --
but evaluating the holdout needs the same construction run to a later date.

So this module reuses the frozen functions unchanged and only passes the dates explicitly. It
also carries its own proof obligation: whatever end date it is given, the part of its output
that falls inside the development period must reproduce the frozen artifacts exactly. A
pipeline that cannot rebuild the past it already agreed with has no business extending it.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from research.xsec import contract
from research.xsec.panel import (
    GRID_START,
    beta_and_residuals,
    leave_one_out,
    on_grid,
    own_features,
    raw_returns,
)
from research.xsec.universe import (
    eligible,
    leveraged_tokens,
    load_panel,
    mechanical_exclusion,
    trailing,
)

RANKED = [contract.ranked(name) for name in contract.FEATURES]
DEVELOPMENT_END = pd.Timestamp(contract.HOLDOUT_START, tz="UTC")


def as_sources(dests):
    """One directory or several; the rest of the module does not care which."""
    return [dests] if isinstance(dests, Path) else list(dests)


def load_hourly_until(symbol, dests, end):
    """Frozen `panel.load_hourly`, with the boundary supplied and the archive possibly split.

    The development bars and the holdout bars live in separate directories so that neither
    can overwrite the other. Concatenating them here, keeping the first copy of any repeated
    hour, reproduces exactly what a single archive would have held.
    """
    frames = []
    for dest in as_sources(dests):
        path = dest / f"{symbol}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames).sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    return frame[frame.index < end]


def load_daily_merged(dests, max_date):
    """Frozen `universe.load_panel`, over one or more archive directories."""
    sources = as_sources(dests)
    symbols = sorted({path.stem for dest in sources for path in Path(dest).glob("*.parquet")})
    frames = []
    for symbol in symbols:
        parts = [pd.read_parquet(Path(dest) / f"{symbol}.parquet")
                 for dest in sources if (Path(dest) / f"{symbol}.parquet").exists()]
        frame = pd.concat(parts).sort_index()
        frame = frame[~frame.index.duplicated(keep="first")]
        frame = frame[frame.index < max_date]
        if frame.empty:
            continue
        frames.append(frame.assign(symbol=symbol).reset_index())
    panel = pd.concat(frames, ignore_index=True).rename(columns={"open_time": "date"})
    if panel.date.max() >= max_date:
        raise ValueError("Panel reaches beyond the requested boundary")
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def universe_members(daily_dest, max_date, decision_end=None):
    """Re-derive point-in-time membership with the frozen rule, to an explicit date.

    `max_date` bounds the daily bars that may be read at all. `decision_end` bounds the
    decision days the table may label and defaults to the frozen behaviour, which is to let
    the last available daily bar set the limit -- passing `max_date` here instead would label
    one extra decision day and silently widen the universe by a few dozen member days.
    """
    sources = as_sources(daily_dest)
    panel = (load_panel(dest=sources[0], max_date=max_date) if len(sources) == 1
             else load_daily_merged(sources, max_date))
    stats = trailing(
        panel,
        window=contract.TRAILING_WINDOW_DAYS,
        min_history_days=contract.MIN_HISTORY_DAYS,
        reset_after_gap_days=contract.RESET_AFTER_GAP_DAYS,
        decision_lag_days=contract.DECISION_LAG_DAYS,
        panel_end=decision_end,
    )
    leveraged = leveraged_tokens(panel.symbol.unique())
    stats = stats[[mechanical_exclusion(s, leveraged) == "" for s in stats.symbol]].copy()
    mask = eligible(
        stats,
        volume_floor=contract.VOLUME_FLOOR_USDT,
        min_coverage=contract.MIN_COVERAGE,
        gap_days=contract.MAX_INACTIVE_DAYS,
    )
    members = stats[mask][["date", "symbol", "median_quote_volume_30d"]]
    return members.sort_values(["date", "symbol"]).reset_index(drop=True)


def membership_digest(members):
    """The frozen universe digest, computed exactly as the frozen build computes it."""
    return hashlib.sha256(
        pd.util.hash_pandas_object(members[["date", "symbol"]], index=False).values.tobytes()
    ).hexdigest()


def development_slice(members, boundary=DEVELOPMENT_END):
    """The part of a membership table that the frozen freeze also describes."""
    return members[members.date < boundary].sort_values(["date", "symbol"]).reset_index(drop=True)


def member_hours(grid, days):
    return pd.Series(grid.floor("D").isin(days), index=grid)


def accumulate(symbols, membership, raw_dest, start, end):
    """Cross-sectional sums and counts per return span, over member hours only."""
    totals = {span: None for span in contract.RETURN_SPANS}
    counts = {span: None for span in contract.RETURN_SPANS}
    for symbol in symbols:
        wide = on_grid(load_hourly_until(symbol, raw_dest, end), start=start, end=end)
        if wide is None:
            continue
        member = member_hours(wide.index, membership[symbol])
        if not member.any():
            continue
        returns = raw_returns(wide)
        for span in contract.RETURN_SPANS:
            value = returns[span].where(member & returns[span].notna())
            totals[span] = value if totals[span] is None else totals[span].add(value, fill_value=0)
            flag = value.notna().astype("int32")
            counts[span] = flag if counts[span] is None else counts[span].add(flag, fill_value=0)
    return totals, counts


def emit(symbols, membership, liquidity, totals, counts, raw_dest, start, end):
    """Features per member hour. No outcome column is produced: scoring never needs one."""
    rows = []
    for symbol in symbols:
        wide = on_grid(load_hourly_until(symbol, raw_dest, end), start=start, end=end)
        if wide is None:
            continue
        member = member_hours(wide.index, membership[symbol])
        if not member.any():
            continue
        returns = raw_returns(wide)
        market = pd.DataFrame(
            {
                span: leave_one_out(totals[span], counts[span], returns[span], member)
                for span in contract.RETURN_SPANS
            }
        )
        frame = own_features(wide, returns).join(beta_and_residuals(returns, market))
        frame["turnover"] = (
            pd.Series(wide.index.floor("D"), index=wide.index).map(liquidity[symbol]).astype(float)
        )
        frame["symbol"] = symbol
        rows.append(frame[member & wide.close.notna()])
    return pd.concat(rows).rename_axis("timestamp").sort_index()


def rank_cross_section(frame):
    """Frozen normalisation: percentile rank inside one timestamp, over that timestamp only."""
    grouped = frame.groupby(level=0, sort=False)
    for name in contract.FEATURES:
        source = contract.SOURCE.get(name, name)
        frame[contract.ranked(name)] = grouped[source].rank(method="average", pct=True)
    return frame


def build_panel(symbols, membership, liquidity, raw_dest, start=GRID_START, end=DEVELOPMENT_END):
    """The full two-pass build, returning the ranked panel the deployment model reads."""
    totals, counts = accumulate(symbols, membership, raw_dest, start, end)
    frame = emit(symbols, membership, liquidity, totals, counts, raw_dest, start, end)
    frame["n_assets"] = frame.groupby(level=0, sort=False).symbol.transform("size")
    frame = rank_cross_section(frame)
    complete = np.isfinite(frame[RANKED]).all(axis=1)
    usable = frame[complete].copy()
    usable["n_usable"] = usable.groupby(level=0, sort=False).symbol.transform("size")
    keep = [*RANKED, "symbol", "n_assets", "n_usable"]
    narrow = {column: "float32" for column in RANKED}
    return usable[keep].astype(narrow), dict(
        member_asset_hours=int(len(frame)),
        usable_asset_hours=int(len(usable)),
        dropped_incomplete_share=float((~complete).mean()),
        timestamps=int(frame.index.nunique()),
    )
