"""Long/flat time-series momentum sleeve on liquid spot majors, exactly as frozen in TREND-DESIGN-0.

Bar t covers day [t, t+1). The target computed from closes <= t-1 is filled at the close of bar t,
so a position filled at close t earns close_{t+1}/close_t - 1 in bar t+1.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from research.carry.engine import excluded


@dataclass(frozen=True)
class TrendParams:
    top_n: int = 10
    volume_days: int = 90
    min_history: int = 180
    recent_days: int = 7
    lookbacks: tuple = (20, 60, 120)
    target_vol: float | None = 0.50
    vol_days: int = 60
    band: float = 0.02
    cost: float = 0.0015


@dataclass
class Daily:
    grid: pd.DatetimeIndex
    symbols: list
    close: np.ndarray
    qv: np.ndarray


def load_daily(dirs, start, end):
    names = sorted(set().union(*({p.stem for p in Path(d).glob("*.parquet")} for d in dirs)))
    names = [s for s in names if s.endswith("USDT")]
    names = sorted(set(names) - excluded(names))
    grid = pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC")
    close = np.full((len(grid), len(names)), np.nan)
    qv = close.copy()
    for j, s in enumerate(names):
        parts = [pd.read_parquet(Path(d) / f"{s}.parquet", columns=["close", "quote_volume"]).sort_index()
                 for d in dirs if (Path(d) / f"{s}.parquet").exists()]
        f = pd.concat(parts).sort_index()
        f = f[~f.index.duplicated(keep="first")]
        f = f[(f.index >= grid[0]) & (f.index <= grid[-1])]
        idx = grid.get_indexer(f.index)
        close[idx, j] = f.close.to_numpy(float)
        qv[idx, j] = f.quote_volume.to_numpy(float)
    return Daily(grid, names, close, qv)


def run_trend(d, p=TrendParams(), first=None, end=None, benchmark=False):
    T, J = d.close.shape
    has = np.isfinite(d.close)
    cff = pd.DataFrame(d.close).ffill().to_numpy()
    first_bar = np.where(has.any(0), has.argmax(0), T)
    ret = np.zeros((T, J))
    ret[1:] = np.nan_to_num(cff[1:] / cff[:-1] - 1.0)
    logc = np.log(cff)
    t0 = d.grid.get_loc(pd.Timestamp(first))
    t1 = d.grid.get_loc(pd.Timestamp(end) - pd.Timedelta(days=1)) + 1 if end is not None else T
    w = np.zeros(J)
    members = np.zeros(J, bool)
    out = np.zeros(T)
    gross = np.zeros(T)
    turnover = np.zeros(T)
    led = {"reconstitutions": 0, "trades": 0, "stale_held_days": 0}
    for t in range(t0, t1):
        # bar t return on weights filled at close t-1
        r = float(w @ ret[t])
        led["stale_held_days"] += int((~has[t] & (w != 0)).sum())
        if 1.0 + r != 0:
            w = w * (1.0 + ret[t]) / (1.0 + r)
        target = w.copy()
        if t == t0 or d.grid[t].day == 1:
            hist_ok = first_bar <= t - p.min_history
            recent_ok = has[t - p.recent_days:t].all(0)
            vol = np.nanmedian(np.where(has[t - p.volume_days:t], d.qv[t - p.volume_days:t], np.nan), axis=0)
            cand = np.flatnonzero(hist_ok & recent_ok & np.isfinite(vol))
            order = cand[np.lexsort((np.array(d.symbols)[cand], -vol[cand]))][: p.top_n]
            members = np.zeros(J, bool)
            members[order] = True
            led["reconstitutions"] += 1
        if benchmark:
            if t == t0 or d.grid[t].day == 1:
                target = np.where(members, 1.0 / p.top_n, 0.0)
        else:
            sig = np.zeros(J)
            for L in p.lookbacks:
                sig += np.sign(logc[t - 1] - logc[t - 1 - L])
            sig /= len(p.lookbacks)
            scale = np.ones(J)
            if p.target_vol is not None:
                lr = np.diff(logc[t - 1 - p.vol_days:t], axis=0)
                sd = np.std(lr, axis=0, ddof=1) * np.sqrt(365)
                with np.errstate(divide="ignore", invalid="ignore"):
                    scale = np.minimum(1.0, p.target_vol / sd)
            desired = np.where(members, np.nan_to_num(np.maximum(sig, 0.0) * scale) / p.top_n, 0.0)
            move = (np.abs(desired - w) > p.band) | ((desired == 0) & (w != 0))
            target = np.where(move, desired, w)
        dw = np.abs(target - w)
        c = float(dw.sum() * p.cost)
        led["trades"] += int((dw > 0).sum())
        out[t] = r - c
        turnover[t] = dw.sum()
        w = target
        gross[t] = w.sum()
    s = pd.DataFrame({"net": out, "gross": gross, "turnover": turnover}, index=d.grid).iloc[t0:t1]
    return s, led


__all__ = ["TrendParams", "Daily", "load_daily", "run_trend"]
