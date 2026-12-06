"""Point-in-time funding features, the persistence baseline and the canonical 72 h funding label.

Everything is per symbol on whole-hour indices (hours since the epoch, = open_time // 1h). A
decision row t may read only settlements with calc_time <= C_{t-1}; a trailing W-hour window is
the W canonical step cells t-W .. t-1, i.e. the settlements with C_{t-W-1} < s <= C_{t-1}.

A window is PIT-complete iff the canonical FundingEvents coverage rule, applied to the archive
TRUNCATED at C_{t-1}, marks every one of its cells COMPLETE:
  (i)   no cell before the first settlement            (UNKNOWN_START: t-W >= cell(first))
  (ii)  no cell inside an internal gap that has closed  (spacing > 1.5 x interval, closing
        settlement <= C_{t-1}; cells C_{u-1} >= s_i and C_u < s_{i+1})
  (iii) no cell past the overdue horizon of the last usable settlement
        (truncated UNKNOWN_END: C_{t-2} < s_last + int(1.5 x interval x 1h))
Every status string is itself a function of the truncated archive: a symbol with no settlement
observed by C_{t-1} is NO_SETTLEMENT_OBSERVED whether or not a later archive exists (attempt 1
labelled such rows from the full file, which the real truncation test rejected).
A gap whose closing settlement is still in the future is, at t, indistinguishable from a not-yet-
due settlement; rule (iii) covers it, and once it closes rule (ii) makes it retroactively UNKNOWN.

The label is computed only with the accepted research.xsec.funding_events.FundingEvents
(interval_rate_sums and coverage): Y(i,t) = sum of rates over cells t+3 .. t+74, KNOWN iff all 72
cells are COMPLETE, otherwise UNKNOWN by the first non-COMPLETE status. Never zero-imputed.
"""

# ruff: noqa: E501

import numpy as np
import pandas as pd

from research.funding_aware import contract as C
from research.xsec.funding_events import COMPLETE, FundingEvents

H = C.HOUR_NS
STATUS_ORDER = ["NO_SETTLEMENT_OBSERVED", "UNKNOWN_START", "INTERNAL_GAP", "OVERDUE"]


def close_ns(hours):
    """C_u in int64 ns for whole-hour indices u."""
    return np.asarray(hours, dtype=np.int64) * H + C.CLOSE_OFFSET_NS


def cell_of(times_ns):
    """Canonical step cell of a settlement: the smallest u with C_u >= s."""
    s = np.asarray(times_ns, dtype=np.int64)
    return -((-(s - H + C.MS_NS)) // H)


def hours_of(timestamps):
    return (pd.DatetimeIndex(timestamps).as_unit("ns").asi8 // H).astype(np.int64)


def _closed_gap_invalid(times, intervals, decisions, window):
    """Decisions whose window holds a cell of an internal gap that has closed by C_{t-1}."""
    bad = np.zeros(len(decisions), dtype=bool)
    if len(times) < 2:
        return bad
    spacing = np.diff(times)
    allowed = intervals[:-1] * C.GAP_TOLERANCE * H
    for i in np.flatnonzero(spacing > allowed):
        u_lo = int(cell_of(times[i])) + 1
        u_hi = int(cell_of(times[i + 1])) - 1
        if u_lo > u_hi:
            continue
        first = max(u_lo + 1, int(cell_of(times[i + 1])) + 1)
        last = u_hi + window
        if first > last:
            continue
        lo = np.searchsorted(decisions, first, side="left")
        hi = np.searchsorted(decisions, last, side="right")
        bad[lo:hi] = True
    return bad


def window_status(times, intervals, decisions, window):
    """Per decision: '' if the W-hour trailing window is PIT-complete, else the first failing reason."""
    decisions = np.asarray(decisions, dtype=np.int64)
    out = np.full(len(decisions), "", dtype=object)
    if times is None or len(times) == 0:
        out[:] = "NO_SETTLEMENT_OBSERVED"
        return out
    start_ok = decisions - window >= int(cell_of(times[0]))
    gap_bad = _closed_gap_invalid(times, intervals, decisions, window)
    last = np.searchsorted(times, close_ns(decisions - 1), side="right") - 1
    have = last >= 0
    horizon = np.where(have, times[np.maximum(last, 0)] + (intervals[np.maximum(last, 0)] * C.GAP_TOLERANCE * H).astype(np.int64), 0)
    tail_ok = have & (close_ns(decisions - 2) < horizon)
    out[~tail_ok] = "OVERDUE"
    out[gap_bad] = "INTERNAL_GAP"
    out[~start_ok] = "UNKNOWN_START"
    out[~have] = "NO_SETTLEMENT_OBSERVED"   # a function of the truncated archive only (attempt 2 fix)
    return out


def symbol_features(times, rates, intervals, decisions):
    """PIT features of one symbol at sorted whole-hour decisions. Invalid rows carry NaN."""
    decisions = np.asarray(decisions, dtype=np.int64)
    n = len(decisions)
    out = {name: np.full(n, np.nan) for name in C.CORE_FEATURES + C.LONG_FEATURES}
    core = window_status(times, intervals, decisions, C.CORE_WINDOW_HOURS)
    long_ = window_status(times, intervals, decisions, C.LONG_WINDOW_HOURS)
    out["core_status"] = np.where(core == "", "VALID", core)
    out["long_status"] = np.where(long_ == "", "VALID", long_)
    valid = core == ""
    valid_long = long_ == ""
    if times is None or len(times) == 0 or not valid.any():
        out["core_valid"], out["long_valid"] = valid, valid_long & valid
        return out
    times = np.asarray(times, dtype=np.int64)
    rates = np.asarray(rates, dtype=np.float64)
    intervals = np.asarray(intervals, dtype=np.float64)
    norm = rates / intervals

    top = int(decisions.max())
    base = int(min(cell_of(times[0]), decisions.min() - C.LONG_WINDOW_HOURS - 1))
    keep = cell_of(times) <= top
    cells = cell_of(times[keep]) - base
    size = top - base + 1
    per_cell = {k: np.zeros(size) for k in ("sum", "norm", "count", "pos")}
    np.add.at(per_cell["sum"], cells, rates[keep])
    np.add.at(per_cell["norm"], cells, norm[keep])
    np.add.at(per_cell["count"], cells, 1.0)
    np.add.at(per_cell["pos"], cells, (rates[keep] > 0).astype(float))
    cum = {k: np.r_[0.0, np.cumsum(v)] for k, v in per_cell.items()}

    def window_sum(kind, w):
        return cum[kind][decisions - base] - cum[kind][decisions - w - base]

    for w in (24, 72, 168):
        out[f"cum_{w}h"] = np.where(valid, window_sum("sum", w), np.nan)
    cnt168 = window_sum("count", 168)
    out["pos_frac_168h"] = np.where(valid, window_sum("pos", 168) / np.where(cnt168 > 0, cnt168, np.nan), np.nan)
    last = np.searchsorted(times, close_ns(decisions - 1), side="right") - 1
    safe = np.maximum(last, 0)
    out["last_rate_72h_runrate"] = np.where(valid, rates[safe] * C.HORIZON_HOURS / intervals[safe], np.nan)

    both = valid & valid_long
    out["cum_720h"] = np.where(both, window_sum("sum", 720), np.nan)
    mean72 = window_sum("norm", 72) / np.where(window_sum("count", 72) > 0, window_sum("count", 72), np.nan)
    hi = last + 1
    lo168 = np.searchsorted(times, close_ns(decisions - 169), side="right")
    lo720 = np.searchsorted(times, close_ns(decisions - 721), side="right")
    vol = out["vol_168h"]
    z = out["z_720h"]
    for k in np.flatnonzero(valid):
        x = norm[lo168[k]:hi[k]]
        if len(x) >= 2:
            vol[k] = 0.0 if x.max() == x.min() else float(np.std(x, ddof=1))
        if both[k]:
            y = norm[lo720[k]:hi[k]]
            if len(y) >= 2:
                if y.max() == y.min():
                    z[k] = 0.0
                else:
                    z[k] = float((mean72[k] - y.mean()) / np.std(y, ddof=1))
    out["core_valid"] = valid & np.isfinite(vol)
    out["long_valid"] = both & np.isfinite(z)
    return out


def cross_sectional(frame, min_assets=C.MIN_CROSS_SECTION):
    """Hour-t rank and median spread of cum_72h over the core-valid funding cross-section."""
    frame = frame.copy()
    frame["xs_rank_cum_72h"] = np.nan
    frame["xs_spread_cum_72h"] = np.nan
    usable = frame[frame.core_valid]
    sizes = usable.groupby("timestamp", sort=False).symbol.transform("size")
    usable = usable[sizes >= min_assets]
    if len(usable):
        frame.loc[usable.index, "xs_rank_cum_72h"] = usable.groupby("timestamp", sort=False).cum_72h.rank(method="average", pct=True)
        frame.loc[usable.index, "xs_spread_cum_72h"] = usable.cum_72h - usable.groupby("timestamp", sort=False).cum_72h.transform("median")
    frame["xs_ok"] = frame.index.isin(usable.index)
    frame["feature_valid"] = frame.core_valid & frame.xs_ok
    frame[C.INDICATOR] = np.where(frame.long_valid, 0.0, 1.0)
    return frame


def persistence_forecast(cum_168h):
    """Frozen comparator: the trailing 168 h funding run-rate mapped onto the 72 h horizon."""
    return np.asarray(cum_168h, dtype=float) * (C.HORIZON_HOURS / C.PERSISTENCE_LOOKBACK_HOURS)


def canonical_labels(events, symbol, decisions, data_end_hour):
    """Y(i,t) over cells t+3 .. t+74 with the accepted FundingEvents; (values, status)."""
    decisions = np.asarray(decisions, dtype=np.int64)
    n = len(decisions)
    values = np.full(n, np.nan)
    status = np.full(n, "BEYOND_DATA", dtype=object)
    first = int(decisions.min()) + C.LABEL_FIRST_CELL
    last = min(int(decisions.max()) + C.LABEL_LAST_CELL, int(data_end_hour))
    if last < first:
        return values, status
    grid = pd.DatetimeIndex(np.arange(first, last + 1, dtype=np.int64) * H, tz="UTC")
    sums = events.interval_rate_sums([symbol], grid)[:, 0]
    cover = events.coverage([symbol], grid)[:, 0]
    csum = np.r_[0.0, np.cumsum(sums)]
    counts = {s: np.r_[0, np.cumsum(cover == s)] for s in ("NO_ARCHIVE", "UNKNOWN_START", "INTERNAL_GAP", "UNKNOWN_END")}
    lo = decisions + C.LABEL_FIRST_CELL - first
    hi = decisions + C.LABEL_LAST_CELL - first + 1
    inside = hi <= len(grid)
    status[inside] = COMPLETE
    for name in ("UNKNOWN_END", "INTERNAL_GAP", "UNKNOWN_START", "NO_ARCHIVE"):
        c = counts[name]
        hit = inside.copy()
        hit[inside] = (c[hi[inside]] - c[lo[inside]]) > 0
        status[hit] = name
    known = status == COMPLETE
    values[known] = csum[hi[known]] - csum[lo[known]]
    return values, status


def load_archive(events, symbol):
    data = events.load(symbol)
    if data is None:
        return None, None, None
    return data


def truncated(times, rates, intervals, cutoff_ns):
    k = np.searchsorted(times, cutoff_ns, side="right")
    return times[:k], rates[:k], intervals[:k]


class ArrayEvents(FundingEvents):
    """FundingEvents over in-memory arrays (synthetic tests, truncation and mutation probes)."""

    def __init__(self, arrays):
        super().__init__(directory="__in_memory__")
        for symbol, (times, rates, intervals) in arrays.items():
            self._cache[symbol] = (np.asarray(times, dtype=np.int64), np.asarray(rates, dtype=float), np.asarray(intervals, dtype=float))
