"""Spot-perpetual funding carry sleeve, exactly as frozen in CARRY-DESIGN-0.

Long spot quantity q, short perp quantity q per held symbol. Decisions at 00:00 UTC use only
data stamped before the decision instant; fills happen at the close of the 00:00-01:00 bar.
Funding settlements in (C_{h-1}, C_h] are owned by the position held through calc_time and
are valued at the perp close of the last bar closed at or before calc_time.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
CLOSE_OFFSET = pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)

# Copied verbatim from the frozen XSEC universe module (main repo research/xsec/universe.py).
STABLE_BASES = {
    "USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "SUSD", "USDS", "USDSB",
    "USDSOLD", "UST", "USTC", "AEUR", "EURI", "XUSD", "USD1", "PYUSD", "RLUSD",
    "USDE", "BFUSD",
}
FIAT_BASES = {"EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UAH", "NGN", "ZAR", "IDRT", "BIDR",
              "JPY", "PLN", "RON", "ARS", "CZK", "MXN", "COP"}
WRAPPED_BASES = {"WBTC", "WBETH", "BETH", "WETH", "STETH", "WSOL", "WNXM", "RENBTC"}
LEVERAGED_PAIRS = (("UP", "DOWN"), ("BULL", "BEAR"))


def excluded(symbols):
    bases = {s[:-4] for s in symbols}
    lev = set()
    for a, b in LEVERAGED_PAIRS:
        for base in bases:
            for own, other in ((a, b), (b, a)):
                stem = base[: -len(own)]
                if base.endswith(own) and stem and stem + other in bases:
                    lev.add(base)
    return {s for s in symbols if s[:-4] in STABLE_BASES | FIAT_BASES | WRAPPED_BASES | lev}


@dataclass(frozen=True)
class Params:
    settlements: int = 21
    enter_annual: float = 0.08
    exit_annual: float = 0.0
    slots: int = 10
    margin_ratio: float = 1.0
    top_enter: int = 20
    top_keep: int = 40
    min_history_days: int = 60
    recent_hours: int = 24
    volume_days: int = 30
    cost_spot: float = 0.0015
    cost_perp: float = 0.0015
    monthly_resize: bool = True
    margin_model: bool = False  # CARRY-DESIGN-1
    topup_trigger: float = 0.5
    liquidation_at: float = 0.95
    liquidation_fee: float = 0.01
    max_vol_enter: float | None = None  # CARRY-DESIGN-2
    max_vol_keep: float | None = None
    vol_days: int = 30


@dataclass
class Market:
    """Hourly matrices on a common open_time grid; NaN where a leg has no bar."""
    grid: pd.DatetimeIndex
    symbols: list
    spot: np.ndarray
    perp: np.ndarray
    perp_qv: np.ndarray
    funding: dict = field(default_factory=dict)  # symbol -> (calc_time ns int64, rate, interval_hours)
    perp_high: np.ndarray | None = None


def _read(path, cols):
    d = pd.read_parquet(path, columns=cols).sort_index()
    return d[~d.index.duplicated(keep="first")]


def load_market(spot_dirs, perp_dirs, funding_dirs, start, end, symbols=None):
    """Splice per-symbol archives (earlier directories first, never overlapping) onto one grid."""
    names = None
    for dirs in (spot_dirs, perp_dirs, funding_dirs):
        found = set().union(*({p.stem for p in Path(d).glob("*.parquet")} for d in dirs))
        names = found if names is None else names & found
    names = sorted(names - excluded(names))
    if symbols is not None:
        names = [s for s in names if s in set(symbols)]
    grid = pd.date_range(start, end - HOUR, freq="h", tz="UTC")
    spot = np.full((len(grid), len(names)), np.nan)
    perp, qv, high = spot.copy(), spot.copy(), spot.copy()
    funding = {}
    for j, s in enumerate(names):
        for dirs, target, col in ((spot_dirs, spot, "close"), (perp_dirs, perp, "close")):
            parts = [_read(Path(d) / f"{s}.parquet", [col] + (["quote_volume", "high"] if target is perp else []))
                     for d in dirs if (Path(d) / f"{s}.parquet").exists()]
            frame = _splice(parts)
            frame = frame[(frame.index >= grid[0]) & (frame.index <= grid[-1])]
            idx = grid.get_indexer(frame.index)
            target[idx, j] = frame[col].to_numpy(float)
            if target is perp:
                qv[idx, j] = frame["quote_volume"].to_numpy(float)
                high[idx, j] = frame["high"].to_numpy(float)
        parts = [_read(Path(d) / f"{s}.parquet", ["funding_interval_hours", "last_funding_rate"])
                 for d in funding_dirs if (Path(d) / f"{s}.parquet").exists()]
        f = _splice(parts)
        f = f[f.index < end]
        hours = f.funding_interval_hours.astype(float)
        hours = hours.fillna(hours.median()).fillna(8.0)
        funding[s] = (f.index.as_unit("ns").asi8, f.last_funding_rate.to_numpy(float), hours.to_numpy())
    return Market(grid, names, spot, perp, qv, funding, high)


def _splice(parts):
    out = None
    for p in parts:
        out = p if out is None else pd.concat([out, p[p.index > out.index[-1]]]) if len(out) else p
    return out if out is not None else pd.DataFrame()


def funding_matrix(m):
    """fund[h, j] = sum over settlements in (C_{h-1}, C_h] of rate * mark (short receives +)."""
    closes = (m.grid + CLOSE_OFFSET).as_unit("ns").asi8
    out = np.zeros(m.spot.shape)
    gaps = 0
    perp_ff = pd.DataFrame(m.perp).ffill().to_numpy()
    for j, s in enumerate(m.symbols):
        t, r, hrs = m.funding[s]
        if len(t) > 1:
            gaps += int(np.sum(np.diff(t) > 1.5 * hrs[1:] * 3.6e12))
        bar = np.searchsorted(closes, t, side="left")  # first h with C_h >= calc_time
        mark_bar = np.searchsorted(closes, t, side="right") - 1  # last bar closed at or before calc_time
        ok = (bar < len(closes)) & (bar > 0) & (mark_bar >= 0)
        mark = np.where(ok, perp_ff[np.clip(mark_bar, 0, len(closes) - 1), j], np.nan)
        ok &= np.isfinite(mark)
        np.add.at(out[:, j], bar[ok], r[ok] * mark[ok])
    return out, gaps


def run(m, p=Params(), first_decision=None, end=None, fund=None):
    """Simulate the sleeve. Returns hourly P&L components (on capital K = 1) and a ledger."""
    if fund is None:
        fund, _ = funding_matrix(m)
    H, J = m.spot.shape
    spot_ff = pd.DataFrame(m.spot).ffill().to_numpy()
    perp_ff = pd.DataFrame(m.perp).ffill().to_numpy()
    has_spot, has_perp = np.isfinite(m.spot), np.isfinite(m.perp)
    first_spot = np.where(has_spot.any(0), has_spot.argmax(0), H)
    first_perp = np.where(has_perp.any(0), has_perp.argmax(0), H)
    qv_cum = np.vstack([np.zeros(J), np.cumsum(np.nan_to_num(m.perp_qv), 0)])
    both_cum = np.vstack([np.zeros(J), np.cumsum(has_spot & has_perp, 0)])
    slot_notional = 1.0 / (1.0 + p.margin_ratio) / p.slots
    ftimes = [m.funding[s][0] for s in m.symbols]
    frates = [m.funding[s][1] for s in m.symbols]
    fhours = [m.funding[s][2] for s in m.symbols]

    first_decision = pd.Timestamp(first_decision or m.grid[0] + pd.Timedelta(days=p.min_history_days))
    end = pd.Timestamp(end) if end is not None else m.grid[-1] + HOUR
    days = pd.date_range(first_decision, end - pd.Timedelta(days=1), freq="D")
    q = np.zeros(J)
    held_since = {}
    price_pnl = np.zeros(H)
    fund_pnl = np.zeros(H)
    cost = np.zeros(H)
    gross_notional = np.zeros(H)
    f_ref = np.full(J, np.nan)
    sym = {k: np.zeros(J) for k in ('price', 'funding', 'cost', 'liq')}
    high = m.perp_high if m.perp_high is not None else m.perp
    ledger = {"topups": 0, "liquidations": 0, "liquidation_loss": 0.0, "liquidated": [],
              "entries": 0, "exits": 0, "resizes": 0, "forced_archive_exits": 0, "missing_held_hours": 0,
              "undefined_held_prices": 0, "excursions": [], "slots_used": []}
    entry_px = {}
    for D in days:
        h0 = m.grid.get_loc(D)  # bar opening at D; decision uses bars < h0
        # signal from settlements with calc_time < D
        dns = D.as_unit("ns").value
        sig = np.full(J, np.nan)
        for j in range(J):
            k = np.searchsorted(ftimes[j], dns, side="left")
            if k >= p.settlements:
                sl = slice(k - p.settlements, k)
                sig[j] = frates[j][sl].mean() * 8760.0 / np.median(fhours[j][sl])
        lo = max(h0 - p.recent_hours, 0)
        recent_ok = (both_cum[h0] - both_cum[lo]) == p.recent_hours
        hist_ok = (first_spot <= h0 - p.min_history_days * 24) & (first_perp <= h0 - p.min_history_days * 24)
        base_ok = recent_ok & hist_ok
        vol = qv_cum[h0] - qv_cum[max(h0 - p.volume_days * 24, 0)]
        rank = np.full(J, np.inf)
        cand = np.flatnonzero(base_ok)
        order = cand[np.lexsort((np.array(m.symbols)[cand], -vol[cand]))]
        rank[order] = np.arange(1, len(order) + 1)

        if p.max_vol_enter is not None:
            pts = h0 - 1 - 24 * np.arange(p.vol_days + 1)[::-1]
            if pts[0] >= 0:
                with np.errstate(divide="ignore", invalid="ignore"):
                    vol = np.std(np.diff(np.log(perp_ff[pts]), axis=0), axis=0, ddof=1)
            else:
                vol = np.full(J, np.nan)
            calm_enter = vol <= p.max_vol_enter
            calm_keep = ~(vol > p.max_vol_keep)
        else:
            calm_enter = calm_keep = np.ones(J, bool)
        target = q.copy()
        fill_s, fill_f = spot_ff[h0], perp_ff[h0]
        topup = set()
        if p.margin_model and h0 > 0:
            for j in np.flatnonzero(q):
                if perp_ff[h0 - 1, j] > f_ref[j] * (1 + p.topup_trigger * p.margin_ratio):
                    topup.add(j)
        for j in np.flatnonzero(q):
            if not base_ok[j] or rank[j] > p.top_keep or (np.isfinite(sig[j]) and sig[j] <= p.exit_annual) or not calm_keep[j]:
                target[j] = 0.0
                ledger["exits"] += 1
                if not (has_spot[h0, j] and has_perp[h0, j]):
                    ledger["forced_archive_exits"] += 1
                ledger["excursions"].append(np.nanmax(perp_ff[held_since[j]:h0 + 1, j]) / entry_px[j] - 1.0)
                held_since.pop(j)
        free = p.slots - int(np.count_nonzero(target))
        entrants = [j for j in np.flatnonzero((target == 0) & base_ok & calm_enter & (rank <= p.top_enter) & (sig >= p.enter_annual))]
        entrants.sort(key=lambda j: (-sig[j], m.symbols[j]))
        for j in entrants[:max(free, 0)]:
            target[j] = slot_notional / fill_s[j]
            held_since[j] = h0
            entry_px[j] = fill_f[j]
            f_ref[j] = fill_f[j]
            ledger["entries"] += 1
        for j in np.flatnonzero(target):
            if q[j] != 0 and target[j] == q[j] and ((p.monthly_resize and D.day == 1) or j in topup):
                target[j] = slot_notional / fill_s[j]
                f_ref[j] = fill_f[j]
                ledger["resizes"] += 1
                ledger["topups"] += int(j in topup and not (p.monthly_resize and D.day == 1))
        dq = np.abs(target - q)
        trade_cost = np.nan_to_num(dq * (fill_s * p.cost_spot + fill_f * p.cost_perp))
        sym['cost'] += trade_cost
        cost[h0] += float(trade_cost.sum())
        q = target
        ledger["slots_used"].append(int(np.count_nonzero(q)))
        # hold q over bars h0+1 .. h0+24 (until the next fill at the close of the next 00:00 bar)
        h1 = min(h0 + 25, H)
        seg = slice(h0 + 1, h1)
        held = q != 0
        if held.any():
            ds = spot_ff[seg][:, held] - spot_ff[h0:h1 - 1][:, held]
            df = perp_ff[seg][:, held] - perp_ff[h0:h1 - 1][:, held]
            undefined = ~np.isfinite(ds) | ~np.isfinite(df)
            ledger["undefined_held_prices"] += int(undefined.sum())
            price_pnl[seg] += np.nansum((ds - df) * q[held], 1)
            fund_pnl[seg] += np.nansum(fund[seg][:, held] * q[held], 1)
            sym['price'][held] += np.nansum((ds - df) * q[held], 0)
            sym['funding'][held] += np.nansum(fund[seg][:, held] * q[held], 0)
            ledger["missing_held_hours"] += int((~(has_spot[seg][:, held] & has_perp[seg][:, held])).sum())
            gross_notional[seg] = np.nansum(spot_ff[seg][:, held] * q[held], 1)
            if p.margin_model:
                for j in np.flatnonzero(held):
                    f_liq = f_ref[j] * (1 + p.liquidation_at * p.margin_ratio)
                    hit = np.flatnonzero(high[seg, j] >= f_liq)
                    if not len(hit):
                        continue
                    k = h0 + 1 + hit[0]
                    # undo this symbol's booked P&L from hour k on, then book the liquidation hour
                    tail = slice(k, h1)
                    undo = q[j] * ((spot_ff[tail, j] - spot_ff[k - 1:h1 - 1, j]) - (perp_ff[tail, j] - perp_ff[k - 1:h1 - 1, j]))
                    price_pnl[tail] -= undo
                    fund_pnl[tail] -= q[j] * fund[tail, j]
                    sym['price'][j] -= np.nansum(undo)
                    sym['funding'][j] -= np.nansum(q[j] * fund[tail, j])
                    liq_hour = q[j] * ((spot_ff[k, j] - spot_ff[k - 1, j]) - (f_liq - perp_ff[k - 1, j]))
                    sym['price'][j] += liq_hour
                    sym['liq'][j] += liq_hour - q[j] * (f_liq * p.liquidation_fee + spot_ff[k, j] * p.cost_spot)
                    sym['cost'][j] += q[j] * (f_liq * p.liquidation_fee + spot_ff[k, j] * p.cost_spot)
                    gross_notional[tail] -= spot_ff[tail, j] * q[j]
                    price_pnl[k] += q[j] * ((spot_ff[k, j] - spot_ff[k - 1, j]) - (f_liq - perp_ff[k - 1, j]))
                    cost[k] += q[j] * (f_liq * p.liquidation_fee + spot_ff[k, j] * p.cost_spot)
                    ledger["liquidations"] += 1
                    ledger["liquidation_loss"] += float(q[j] * (spot_ff[k, j] - f_liq) - q[j] * (f_liq * p.liquidation_fee + spot_ff[k, j] * p.cost_spot))
                    ledger["liquidated"].append((m.symbols[j], str(m.grid[k])))
                    ledger["excursions"].append(f_liq / entry_px[j] - 1.0)
                    held_since.pop(j)
                    q[j] = 0.0
                    f_ref[j] = np.nan
    out = pd.DataFrame({"price": price_pnl, "funding": fund_pnl, "cost": -cost, "notional": gross_notional}, index=m.grid)
    out["net"] = out.price + out.funding + out.cost
    ledger["by_symbol"] = pd.DataFrame(sym, index=m.symbols)
    return out, ledger


def daily(hourly, start, end):
    h = hourly[(hourly.index >= start) & (hourly.index < end)]
    return h[["price", "funding", "cost", "net"]].resample("D").sum(), h.notional.resample("D").mean()


def block_bootstrap_mean(x, block=14, reps=10000, seed=20261006):
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n] % n
    return x[idx].mean(1)


def sharpe(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(365)) if x.std(ddof=1) > 0 else float("nan")


__all__ = ["Params", "Market", "load_market", "funding_matrix", "run", "daily", "block_bootstrap_mean", "sharpe", "replace"]
