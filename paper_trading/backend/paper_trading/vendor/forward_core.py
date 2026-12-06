"""FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0 core: append-only, state-continued execution of the frozen PRODUCT-DESIGN-0 sleeves.

Nothing here changes a decision rule. Every economic operation is a frozen function (persistence.*, sizing.*, economics.build_weights,
blend.blend_signal_weights, CommonEngine.step, the TREND-DESIGN-0 loop body). What is new is only state:

  state_{M} --(month M+1 raw data)--> state_{M+1} + immutable ledger segment M+1

Decisions are computed once, at their live time, from (frozen state tail + new month data) and never recomputed. A decision whose
execution bar lies in the next month is frozen as a PENDING input (its persistent rows and strength) and executed, not recomputed,
when that bar exists. The frozen unstable quantile tie-break is preserved; it can no longer rewrite history because history is
never recomputed. Requires sys.path[0] = main checkout (research.* = frozen code).
"""
# ruff: noqa: E501
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from research.port_opt.engine import CommonEngine
from research.xsec import blend, persistence, sizing, slow
from research.xsec.economics import ENTRY_OFFSET_HOURS, MIN_EXECUTABLE, build_weights
from research.xsec.magnitude import PREDICTION
from research.xsec.tracking import ENTRY_OFFSET_HOURS as DESIRED_ENTRY, EXIT_OFFSET_HOURS as DESIRED_EXIT, SLEEVES

H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)
WINDOW = persistence.WINDOW_HOURS
RANK_TAIL = WINDOW - 1          # hours of exact rank / centred inputs carried (contract: 71)
CUM_TAIL = DESIRED_EXIT + 1     # hours of desired cumulative sums carried (contract: 14)
STATE_FILES = ('a_engine', 'a_cum_tail', 'a_pending', 'a_pending_strength', 'a_ranks_tail', 'a_centred_tail', 'a_decisions_tail', 'b_weights')


class StateMismatch(RuntimeError):
    pass


# ---------------------------------------------------------------- hashing / state IO

def frame_digest(df):
    """Content hash: column names, dtypes, index and values (pandas hash, order-sensitive)."""
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    h.update(json.dumps([str(t) for t in df.dtypes]).encode())
    h.update(pd.util.hash_pandas_object(df.reset_index(), index=False).to_numpy().tobytes())
    return h.hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)


@dataclass
class State:
    meta: dict
    frames: dict = field(default_factory=dict)

    def digests(self):
        return {k: frame_digest(self.frames[k]) for k in sorted(self.frames)}

    def content_hash(self):
        core = {k: v for k, v in self.meta.items() if k not in ('state_hash', 'written_utc')}
        return hashlib.sha256(canon({'meta': core, 'frames': self.digests()}).encode()).hexdigest()


def save_state(state, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)          # a state directory is written exactly once
    for k, f in state.frames.items():
        f.to_parquet(directory / f'{k}.parquet')
    # digests are taken from the files as written (after the parquet round trip), so a reload reproduces them exactly
    written = State(meta=state.meta, frames={k: pd.read_parquet(directory / f'{k}.parquet') for k in state.frames})
    meta = dict(state.meta, frame_digests=written.digests(), state_hash=written.content_hash())
    with (directory / 'state.json').open('x', encoding='utf-8') as fh:
        fh.write(json.dumps(meta, indent=2, default=str) + '\n')
    return meta['state_hash']


def load_state(directory, expected_hash):
    """Load and re-verify a frozen state. Any mismatch STOPs (no opportunistic rebuild)."""
    directory = Path(directory)
    meta = json.loads((directory / 'state.json').read_text(encoding='utf-8'))
    frames = {k: pd.read_parquet(directory / f'{k}.parquet') for k in meta['frame_digests']}
    meta_core = {k: v for k, v in meta.items() if k not in ('frame_digests',)}
    st = State(meta=meta_core, frames=frames)
    if st.digests() != meta['frame_digests'] or st.content_hash() != meta['state_hash'] or meta['state_hash'] != expected_hash:
        raise StateMismatch(f'STOP: state {directory} does not reproduce its hash (expected {expected_hash})')
    return st


def write_segment(frame, path):
    """Ledger segments are immutable: exclusive create, never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as fh:
        frame.to_parquet(fh)
    return frame_digest(pd.read_parquet(path))


# ---------------------------------------------------------------- Sleeve A: decisions

def executable(saved, market):
    """Frozen run_xsec2.executable semantics: perp printed at the signal and an entry bar exists."""
    keep = []
    for symbol, part in saved.groupby('symbol', sort=False):
        close = market.price(symbol)
        if close is None or market.funding(symbol) is None:
            continue
        stamps = part.index
        live = close.reindex(stamps).notna().to_numpy()
        entry = close.reindex(stamps + pd.Timedelta(hours=ENTRY_OFFSET_HOURS))
        ok = live & entry.notna().to_numpy()
        if ok.any():
            keep.append(part[ok])
    if not keep:
        return saved.iloc[0:0]
    frame = pd.concat(keep).sort_index()
    size = frame.groupby(level=0).symbol.transform('size')
    return frame[size >= MIN_EXECUTABLE]


def wide_inputs(scored, start, end):
    """Exact per-hour inputs of the frozen persistence/strength chain for hours [start, end): ranks and centred predictions."""
    ranks = persistence.cross_sectional_rank(scored, PREDICTION).reset_index().pivot_table(index='timestamp', columns='symbol', values='rank', aggfunc='first')
    cen = sizing.centred(scored, PREDICTION).reset_index().pivot_table(index='timestamp', columns='symbol', values='centred', aggfunc='first')
    grid = pd.date_range(start, end - H, freq='h', tz='UTC')
    return ranks.reindex(grid), cen.reindex(grid)


def decide(scored_new, tail_ranks, tail_centred, pending, pending_strength, market, month_start, month_end):
    """Live decisions for the month, once. Returns (blended decisions, new pending rows, new pending strength, ranks, centred).

    p_mag and strength are the frozen 72 h trailing means, computed over the carried exact inputs (71 h) plus the month.
    Decision hours whose entry bar is not yet observable (last hour of the month) become PENDING: their persistent rows and
    strength are frozen and executed in the next month without recomputation.
    """
    r_new, c_new = wide_inputs(scored_new, month_start, month_end)
    cols_r = sorted(set(tail_ranks.columns) | set(r_new.columns))
    cols_c = sorted(set(tail_centred.columns) | set(c_new.columns))
    ranks = pd.concat([tail_ranks.reindex(columns=cols_r), r_new.reindex(columns=cols_r)])
    cen = pd.concat([tail_centred.reindex(columns=cols_c), c_new.reindex(columns=cols_c)])
    p_mag = persistence.long_form(persistence.persistent_score(ranks), 'p_mag').dropna(subset=['p_mag'])
    strength = persistence.persistent_score(cen)
    p_mag = p_mag[(p_mag.timestamp >= month_start) & (p_mag.timestamp < month_end)].set_index('timestamp').sort_index()
    p_mag = p_mag.merge(scored_new.reset_index()[['timestamp', 'symbol', 'return_168h_rank']], on=['timestamp', 'symbol'], how='inner').set_index('timestamp').sort_index()
    edge = month_end - pd.Timedelta(hours=ENTRY_OFFSET_HOURS)
    new_pending = p_mag[p_mag.index >= edge]
    new_pending_strength = strength[strength.index >= edge]
    rows = pd.concat([pending, p_mag[p_mag.index < edge]]) if len(pending) else p_mag[p_mag.index < edge]
    month_strength = strength[(strength.index >= month_start) & (strength.index < edge)]
    strength_all = pd.concat([pending_strength, month_strength]) if len(pending_strength) else month_strength
    blended = execute_rows(rows, strength_all, market)
    return blended, new_pending, new_pending_strength, ranks.iloc[-RANK_TAIL:], cen.iloc[-RANK_TAIL:], strength


def execute_rows(rows, strength, market):
    """The frozen tail of alpha_path + B3 + blend on already-frozen persistent rows (never recomputes p_mag/strength)."""
    if not len(rows):
        return pd.DataFrame(columns=['timestamp', 'symbol', 'w_x7', 'w_b3', 'weight'])
    live = executable(rows, market)
    if not len(live):
        return pd.DataFrame(columns=['timestamp', 'symbol', 'w_x7', 'w_b3', 'weight'])
    sized, _ = sizing.size_legs(build_weights(live, 'p_mag'), strength)
    b3 = live.copy()
    b3['B3_WEEKLY'] = b3['return_168h_rank'].to_numpy() * slow.ANCHORS['B3_WEEKLY'][1]
    return blend.blend_signal_weights(sized, build_weights(b3, 'B3_WEEKLY'))


# ---------------------------------------------------------------- Sleeve A: desired book continuation

def desired_continue(cum_tail, decisions, month_grid):
    """Frozen tracking.desired_portfolio arithmetic, continued: cum[u] = cum[u-1] + x[u] (sequential, bit-identical),
    target[u] = (cum[u-2] - cum[u-14]) / 12. Decisions stamped inside the carried tail (pending executions) re-accumulate
    the tail from their hour on, exactly as a single cumulative pass would have."""
    part = decisions[decisions['weight'] != 0]
    wide = part.pivot_table(index='timestamp', columns='symbol', values='weight', aggfunc='sum') if len(part) else pd.DataFrame()
    cols = sorted(set(cum_tail.columns) | set(wide.columns))
    tail = cum_tail.reindex(columns=cols).fillna(0.0)
    full_grid = tail.index.append(month_grid)
    x = wide.reindex(index=full_grid, columns=cols).fillna(0.0).to_numpy()
    cum = np.vstack([tail.to_numpy(), np.zeros((len(month_grid), len(cols)))])
    touched = np.flatnonzero((x[:len(tail)] != 0).any(axis=1))
    # contract: ENTRY_OFFSET_HOURS == 1, so only the LAST carried hour can hold a pending execution
    assert set(touched.tolist()) <= {len(tail) - 1}, 'STOP: decisions stamped inside the carried tail other than the pending last hour'
    start = int(touched[0]) if len(touched) else len(tail)
    for i in range(start, len(full_grid)):
        cum[i] = cum[i - 1] + x[i]
    cumdf = pd.DataFrame(cum, index=full_grid, columns=cols)
    target = (cumdf.shift(DESIRED_ENTRY + 1) - cumdf.shift(DESIRED_EXIT + 1).fillna(0.0)) / SLEEVES
    return target.loc[month_grid].fillna(0.0), cumdf.iloc[-CUM_TAIL:]


def engine_continue(state_engine, target, price_frame, events, budget):
    """CommonEngine (frozen canonical step) started from the carried (quantity, last); column order = carried order + new symbols
    appended in sorted order (never re-sorted, so carried float summation order is stable)."""
    carried = list(state_engine.symbol)
    new = sorted(set(target.columns) - set(carried))
    cols = carried + new
    grid = target.index
    eng = CommonEngine(grid, cols, price_frame.reindex(index=grid, columns=cols).to_numpy(float), events, budget)
    eng.quantity = np.r_[state_engine.quantity.to_numpy(float), np.zeros(len(new))]
    eng.last = np.r_[state_engine['last'].to_numpy(float), np.full(len(new), np.nan)]
    ledger = eng.run(target.reindex(columns=cols).fillna(0.0).to_numpy())
    q, last = eng.state()
    return ledger, pd.DataFrame({'symbol': cols, 'quantity': q, 'last': last})


# ---------------------------------------------------------------- Sleeve B: TREND-DESIGN-0 loop, continued

def trend_continue(d, p, w0, first, end):
    """The TREND-DESIGN-0 run_trend loop body verbatim, started from carried weights w0 (by symbol) at day `first`."""
    T, J = d.close.shape
    has = np.isfinite(d.close)
    cff = pd.DataFrame(d.close).ffill().to_numpy()
    first_bar = np.where(has.any(0), has.argmax(0), T)
    ret = np.zeros((T, J))
    ret[1:] = np.nan_to_num(cff[1:] / cff[:-1] - 1.0)
    logc = np.log(cff)
    t0 = d.grid.get_loc(pd.Timestamp(first))
    t1 = d.grid.get_loc(pd.Timestamp(end) - D) + 1
    w = np.array([float(w0.get(s, 0.0)) for s in d.symbols])
    members = np.zeros(J, bool)
    out, gross, turnover = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(t0, t1):
        r = float(w @ ret[t])
        if 1.0 + r != 0:
            w = w * (1.0 + ret[t]) / (1.0 + r)
        target = w.copy()
        if t == t0 or d.grid[t].day == 1:
            hist_ok = first_bar <= t - p.min_history
            recent_ok = has[t - p.recent_days:t].all(0)
            with np.errstate(all='ignore'):
                vol = np.nanmedian(np.where(has[t - p.volume_days:t], d.qv[t - p.volume_days:t], np.nan), axis=0)
            cand = np.flatnonzero(hist_ok & recent_ok & np.isfinite(vol))
            order = cand[np.lexsort((np.array(d.symbols)[cand], -vol[cand]))][: p.top_n]
            members = np.zeros(J, bool)
            members[order] = True
        sig = np.zeros(J)
        for L in p.lookbacks:
            sig += np.sign(logc[t - 1] - logc[t - 1 - L])
        sig /= len(p.lookbacks)
        scale = np.ones(J)
        if p.target_vol is not None:
            lr = np.diff(logc[t - 1 - p.vol_days:t], axis=0)
            sd = np.std(lr, axis=0, ddof=1) * np.sqrt(365)
            with np.errstate(divide='ignore', invalid='ignore'):
                scale = np.minimum(1.0, p.target_vol / sd)
        desired = np.where(members, np.nan_to_num(np.maximum(sig, 0.0) * scale) / p.top_n, 0.0)
        move = (np.abs(desired - w) > p.band) | ((desired == 0) & (w != 0))
        target = np.where(move, desired, w)
        dw = np.abs(target - w)
        c = float(dw.sum() * p.cost)
        out[t] = r - c
        turnover[t] = dw.sum()
        w = target
        gross[t] = w.sum()
    s = pd.DataFrame({'net': out, 'gross': gross, 'turnover': turnover}, index=d.grid).iloc[t0:t1]
    return s, {sym: float(x) for sym, x in zip(d.symbols, w) if x != 0}, {sym: bool(m) for sym, m in zip(d.symbols, members) if m}


# ---------------------------------------------------------------- product

def product_update(a_hourly, b_daily, w_a, w_b, pstate, halt_level):
    a = a_hourly.net_return.groupby(a_hourly.index.floor('D')).sum()
    x = pd.concat([a.rename('A'), b_daily.rename('B')], axis=1).sort_index()
    x = x.fillna({'A': 0.0})
    x['product'] = w_a * x.A + w_b * x.B
    cum, peak, mdd = pstate['cum'], pstate['peak'], pstate['max_dd']
    rows = []
    for t, v in x['product'].items():
        cum += v
        peak = max(peak, cum)
        mdd = min(mdd, cum - peak)
        rows.append((t, cum, peak, cum - peak))
    halted = bool(pstate['halted'] or mdd < halt_level)
    x[['cum', 'peak', 'drawdown']] = pd.DataFrame([r[1:] for r in rows], index=[r[0] for r in rows])
    return x, dict(cum=cum, peak=peak, max_dd=mdd, halted=halted, days=pstate['days'] + len(x))
