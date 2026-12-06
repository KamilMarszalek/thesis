"""Synthetic worlds and tests 13-16 for the append-only runner. Every test goes through runner.run_month (the same code path real months use)."""
# ruff: noqa: E501
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from forward.append_only.core import StateMismatch, execute_rows, frame_digest, load_state, trend_continue
from forward.append_only.runner import initial_state, run_month
from forward.append_only.wt import trend_module
from research.funding_aware.features import ArrayEvents
from research.xsec import persistence, sizing
from research.xsec.magnitude import PREDICTION
from research.xsec.tracking import PRIMARY_ANNUAL_TURNOVER, hourly_budget

H = pd.Timedelta(hours=1)
W = dict(w_A=0.669608, w_B=0.330392)
HALT = -0.2146
BUDGET = hourly_budget(PRIMARY_ANNUAL_TURNOVER)
MONTHS = ['2023-01', '2023-02', '2023-03']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class SynthMarket:
    def __init__(self, prices, funding, end):
        self.prices, self.funding_series, self.end = prices, funding, pd.Timestamp(end)

    def price(self, s):
        p = self.prices.get(s)
        return None if p is None else p[p.index < self.end].dropna()

    def funding(self, s):
        return self.funding_series.get(s)


class World:
    def __init__(self, seed=7, ties=True, new_symbols=True):
        rng = np.random.default_rng(seed)
        self.base = [f'S{i:02d}' for i in range(30)]
        self.new = [f'S{i:02d}' for i in range(30, 34)] if new_symbols else []
        syms = self.base + self.new
        self.grid = pd.date_range('2023-01-01', '2023-04-01 02:00', freq='h', tz='UTC')
        n = len(self.grid)
        new_from = pd.Timestamp('2023-02-01', tz='UTC')
        self.prices = {}
        for s in syms:
            p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=self.grid)
            if s in self.new:
                p[p.index < new_from] = np.nan
            self.prices[s] = p
        fund_t = pd.date_range('2022-12-31 16:00', '2023-04-02', freq='8h', tz='UTC') + pd.Timedelta(milliseconds=1)
        self.events = ArrayEvents({s: (fund_t.as_unit('ns').asi8, rng.normal(1e-4, 5e-5, len(fund_t)), np.full(len(fund_t), 8.0)) for s in syms})
        self.funding = {s: pd.Series(1e-4, index=fund_t) for s in syms}
        base = {s: rng.uniform(-1.0, 1.2) for s in syms}
        for s in self.base[4:8]:
            base[s] = 3.0
        common = rng.normal(0, 0.01, n)
        rows = []
        for s in syms:                                   # per-symbol emission, like holdout.emit
            noise = rng.normal(0, 0.3, n)
            vals = (1.5 + common) if (ties and s in self.base[:4]) else (base[s] + noise)
            f = pd.DataFrame({'symbol': s, PREDICTION: vals, 'return_168h_rank': rng.uniform(0, 1, n)}, index=self.grid.rename('timestamp'))
            if s in self.new:
                f = f[f.index >= new_from]
            rows.append(f)
        self.scored_all = pd.concat(rows)

    def scored(self, start, end):
        part = self.scored_all[(self.scored_all.index >= start) & (self.scored_all.index < end)]
        return part.sort_index()                         # frozen emit(): per-symbol concat then sort_index (unstable)

    def market(self, end):
        return SynthMarket(self.prices, self.funding, end)

    def price_frame(self, symbols, grid):
        return pd.DataFrame({s: self.prices[s].reindex(grid) for s in symbols}, index=grid)


def synth_daily(seed=11):
    tm = trend_module()
    rng = np.random.default_rng(seed)
    grid = pd.date_range('2021-06-01', '2023-03-31', freq='D', tz='UTC')
    syms = [f'T{i:02d}USDT' for i in range(25)]
    close = np.exp(np.cumsum(rng.normal(0.0005, 0.04, (len(grid), len(syms))), axis=0)) * 10
    close[:300, 20:] = np.nan                            # late listings
    qv = rng.lognormal(15, 1, (len(grid), len(syms)))
    return tm.Daily(grid, syms, close, qv)


def batch_decisions(world, start, end):
    """The frozen batch chain (run_forward/holdout signals) recomputed over [start, end): the path the repair retires."""
    scored = world.scored(start, end)
    strength = sizing.persistent_strength(scored, PREDICTION)
    p = persistence.long_form(persistence.persistent_score(persistence.wide_ranks(scored, PREDICTION)), 'p_mag').dropna(subset=['p_mag'])
    persistent = p[p.timestamp >= start].set_index('timestamp').sort_index()
    persistent = persistent.merge(scored.reset_index()[['timestamp', 'symbol', 'return_168h_rank']], on=['timestamp', 'symbol'], how='inner').set_index('timestamp').sort_index()
    return execute_rows(persistent, strength, world.market(end))


def keyed(d):
    return d.sort_values(['timestamp', 'symbol'], kind='stable').reset_index(drop=True)


def run_chain(world, daily, root, months, start_state=None):
    root = Path(root)
    tm = trend_module()
    m0 = pd.Timestamp(months[0] + '-01', tz='UTC')
    if start_state is None:
        h = initial_state(m0, W, HALT, 'SYNTHETIC', root / 'states' / 'S0')
        prev = (root / 'states' / 'S0', h)
    else:
        prev = start_state
    out = {'S0': prev[1]}
    for m in months:
        a, b = pd.Timestamp(m + '-01', tz='UTC'), pd.Timestamp(m + '-01', tz='UTC') + pd.offsets.MonthBegin(1)
        r = run_month(prev[0], prev[1], m, scored_new=world.scored(a, b), market=world.market(b), events=world.events, price_frame_fn=world.price_frame,
                      daily=daily, trend_params=tm.TrendParams(), budget=BUDGET, out_root=root, synthetic=True)
        out[m] = r
        prev = (Path(r['state_dir']), r['state_hash'])
    return out


def files_digest(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def test_future_append(tmp):
    w, dly = World(), synth_daily()
    r1 = run_chain(w, dly, tmp / 'chain', MONTHS[:1])
    before = files_digest(tmp / 'chain')
    s1 = r1[MONTHS[0]]
    r2 = run_chain(w, dly, tmp / 'chain', MONTHS[1:2], start_state=(Path(s1['state_dir']), s1['state_hash']))
    after = files_digest(tmp / 'chain')
    unchanged = all(after.get(k) == v for k, v in before.items())
    d1, d2 = keyed(s1['decisions']), keyed(r2[MONTHS[1]]['decisions'])
    overlap = len(d1.merge(d2, on=['timestamp', 'symbol']))
    m2a = pd.Timestamp('2023-02-01', tz='UTC')
    new_only = bool((pd.DatetimeIndex(d2.timestamp) >= m2a - H).all() and (r2[MONTHS[1]]['ledger'].index >= m2a).all())
    # determinism: the same month from the same state into a fresh directory
    r1b = run_chain(w, dly, tmp / 'chain_b', MONTHS[:1])
    det = r1b[MONTHS[0]]['state_hash'] == s1['state_hash'] and r1b[MONTHS[0]]['segments'] == s1['segments']
    # the retired batch path: appending February rewrites January decisions at the tie
    b1 = keyed(batch_decisions(w, pd.Timestamp('2023-01-01', tz='UTC'), m2a))
    b12 = keyed(batch_decisions(w, pd.Timestamp('2023-01-01', tz='UTC'), pd.Timestamp('2023-03-01', tz='UTC')))
    b12_jan = b12[pd.DatetimeIndex(b12.timestamp) < m2a - H].reset_index(drop=True)
    b1_cmp = b1[pd.DatetimeIndex(b1.timestamp) < m2a - H].reset_index(drop=True)
    mm = b1_cmp.merge(b12_jan, on=['timestamp', 'symbol'], how='outer', suffixes=('_a', '_b'), indicator=True)
    changed = mm[(mm._merge != 'both') | (mm.weight_a != mm.weight_b)]
    tied = set(w.base[:4])
    ao_vs_batch = d1[pd.DatetimeIndex(d1.timestamp) < m2a - H].reset_index(drop=True)
    eq_batch_m1 = bool(len(ao_vs_batch) == len(b1_cmp) and np.array_equal(ao_vs_batch.weight.to_numpy(), b1_cmp.weight.to_numpy()) and (ao_vs_batch.symbol == b1_cmp.symbol).all())
    return dict(month1_files_unchanged_after_month2=unchanged, month1_and_month2_rows_disjoint=overlap == 0, month2_rows_only_new=new_only,
                month1_rerun_from_same_state_identical=det, month1_decisions=int(len(d1)), month2_decisions=int(len(d2)),
                batch_defect_demonstrated=dict(january_rows_changed_by_appending_february=int(len(changed)),
                                               membership_changes_only_tied_names=bool(set(mm[mm._merge != 'both'].symbol) <= tied),
                                               membership_changed_rows=int((mm._merge != 'both').sum()),
                                               note='a tie flip changes leg membership of tied names only; co-members of that leg renormalize (sizing), so their magnitudes change too',
                                               changed_symbols=sorted(set(changed.symbol))),
                append_only_january_equals_batch_january_only=eq_batch_m1,
                passed=bool(unchanged and overlap == 0 and new_only and det))


def test_multi_month(tmp):
    w, dly = World(seed=8), synth_daily()
    r = run_chain(w, dly, tmp / 'multi', MONTHS)
    snap = files_digest(tmp / 'multi')
    hashes = {m: r[m]['state_hash'] for m in MONTHS}
    # re-verify every frozen state from disk after M3
    reload_ok = all(load_state(r[m]['state_dir'], hashes[m]) is not None for m in MONTHS)
    seg_ok = all(all(frame_digest(pd.read_parquet(Path(tmp / 'multi' / 'segments' / f'{k}_{m}.parquet'))) == v for k, v in r[m]['segments'].items()) for m in MONTHS)
    # tamper: a modified copy of the M2 state must STOP
    t = tmp / 'tamper'
    shutil.copytree(r[MONTHS[1]]['state_dir'], t)
    eng = pd.read_parquet(t / 'a_engine.parquet')
    eng.loc[eng.index[0], 'quantity'] += 1e-12
    eng.to_parquet(t / 'a_engine.parquet')
    try:
        load_state(t, hashes[MONTHS[1]])
        tamper_stops = False
    except StateMismatch:
        tamper_stops = True
    # overwrite attempt: re-running M2 into the same root must refuse (exclusive create)
    tm = trend_module()
    try:
        a, b = pd.Timestamp('2023-02-01', tz='UTC'), pd.Timestamp('2023-03-01', tz='UTC')
        run_month(r[MONTHS[0]]['state_dir'], hashes[MONTHS[0]], MONTHS[1], scored_new=w.scored(a, b), market=w.market(b), events=w.events,
                  price_frame_fn=w.price_frame, daily=dly, trend_params=tm.TrendParams(), budget=BUDGET, out_root=tmp / 'multi', synthetic=True)
        overwrite_refused = False
    except FileExistsError:
        overwrite_refused = True
    unchanged_after_attempt = files_digest(tmp / 'multi') == snap
    wrong_hash_stops = False
    try:
        load_state(r[MONTHS[0]]['state_dir'], '0' * 64)
    except StateMismatch:
        wrong_hash_stops = True
    chain = [r[m]['state_hash'] for m in MONTHS]
    prev_links = [load_state(r[m]['state_dir'], hashes[m]).meta['previous_state_hash'] for m in MONTHS]
    return dict(state_hashes=hashes, chain_links_ok=prev_links[1:] == chain[:-1], all_states_reload_after_m3=reload_ok, all_segments_unchanged=seg_ok,
                tampered_state_stops=tamper_stops, wrong_previous_hash_stops=wrong_hash_stops, overwrite_of_existing_month_refused=overwrite_refused,
                files_unchanged_after_refused_overwrite=unchanged_after_attempt,
                m3_rows_only_new=bool((r[MONTHS[2]]['ledger'].index >= pd.Timestamp('2023-03-01', tz='UTC')).all()),
                passed=bool(reload_ok and seg_ok and tamper_stops and overwrite_refused and unchanged_after_attempt and wrong_hash_stops and prev_links[1:] == chain[:-1]))


def test_pending(tmp):
    """A month-end decision is frozen as pending inputs in M and executed (not recomputed) with the first M+1 bar."""
    edge = pd.Timestamp('2023-02-01', tz='UTC') - H
    start, end = pd.Timestamp('2023-01-01', tz='UTC'), pd.Timestamp('2023-03-01', tz='UTC')
    runs = {}
    for label, revise in (('clean', False), ('revised_after_freeze', True)):
        w, dly = World(seed=9, ties=False, new_symbols=False), synth_daily()
        r1 = run_chain(w, dly, tmp / f'pend_{label}', MONTHS[:1])
        s1 = r1[MONTHS[0]]
        if revise:   # January's last hours change AFTER the January state is frozen
            w.scored_all.loc[(w.scored_all.index >= edge - 5 * H) & (w.scored_all.index <= edge), PREDICTION] *= -1
        r2 = run_chain(w, dly, tmp / f'pend_{label}', MONTHS[1:2], start_state=(Path(s1['state_dir']), s1['state_hash']))
        d2 = keyed(r2[MONTHS[1]]['decisions'])
        runs[label] = dict(world=w, s1=s1, edge_rows=d2[pd.DatetimeIndex(d2.timestamp) == edge].reset_index(drop=True))
    clean, rev = runs['clean'], runs['revised_after_freeze']
    m1_has_edge = bool((pd.DatetimeIndex(clean['s1']['decisions'].timestamp) == edge).any())
    not_recomputed = bool(clean['edge_rows'].equals(rev['edge_rows']))
    ref = keyed(batch_decisions(World(seed=9, ties=False, new_symbols=False), start, end))
    ref_e = ref[pd.DatetimeIndex(ref.timestamp) == edge].reset_index(drop=True)
    ex = clean['edge_rows']
    same_membership = bool(len(ex) == len(ref_e) and (ex.symbol == ref_e.symbol).all() and (np.sign(ex.weight) == np.sign(ref_e.weight)).all())
    max_abs = float(np.abs(ex.weight.to_numpy() - ref_e.weight.to_numpy()).max()) if same_membership else None
    # bitwise once the frozen rows are fed in the batch run's own row order (row order is the only difference: size_legs sums in input order)
    st = load_state(clean['s1']['state_dir'], clean['s1']['state_hash'])
    w0 = World(seed=9, ties=False, new_symbols=False)
    sc = w0.scored(start, end)
    p = persistence.long_form(persistence.persistent_score(persistence.wide_ranks(sc, PREDICTION)), 'p_mag').dropna(subset=['p_mag'])
    per = p[p.timestamp >= start].set_index('timestamp').sort_index()
    per = per.merge(sc.reset_index()[['timestamp', 'symbol', 'return_168h_rank']], on=['timestamp', 'symbol'], how='inner').set_index('timestamp').sort_index()
    from forward.append_only.core import executable
    batch_live_order = list(executable(per, w0.market(end)).loc[[edge]].symbol)
    pend = st.frames['a_pending']
    ordered = pd.concat([pend.set_index('symbol').loc[batch_live_order].reset_index().set_index(pend.index[:len(batch_live_order)]),
                         pend[~pend.symbol.isin(batch_live_order)]])[['symbol', 'p_mag', 'return_168h_rank']]
    ex_ordered = keyed(execute_rows(ordered, st.frames['a_pending_strength'], w0.market(end)))
    bitwise_in_batch_order = bool(np.array_equal(ex_ordered.weight.to_numpy(), ref_e.weight.to_numpy()) and (ex_ordered.symbol == ref_e.symbol).all())
    rev_batch = keyed(batch_decisions(rev['world'], start, end))
    rev_e = rev_batch[pd.DatetimeIndex(rev_batch.timestamp) == edge].reset_index(drop=True)
    recompute_would_differ = not (len(rev_e) == len(ref_e) and np.array_equal(rev_e.weight.to_numpy(), ref_e.weight.to_numpy()))
    return dict(pending_hour=str(edge), pending_rows_frozen_in_month1_state=int(len(pend)), month1_has_no_decision_at_pending_hour=not m1_has_edge,
                executed_in_month2_rows=int(len(ex)), not_recomputed_bitwise_despite_post_freeze_revision=not_recomputed,
                same_membership_as_original_rule=same_membership, max_abs_weight_diff_vs_original_rule=max_abs,
                bitwise_equal_when_rows_in_batch_order=bitwise_in_batch_order, batch_recompute_after_revision_would_differ=recompute_would_differ,
                note='size_legs sums positive strengths in input-row order; row order is not an input of the rule, so differences vs the batch path are ULP-level summation order only',
                passed=bool(len(pend) > 0 and not m1_has_edge and len(ex) > 0 and not_recomputed and same_membership and max_abs is not None and max_abs <= 1e-15
                            and bitwise_in_batch_order and recompute_would_differ))


def test_trend_state():
    tm = trend_module()
    dly = synth_daily()
    p = tm.TrendParams()
    first, end = pd.Timestamp('2023-01-01', tz='UTC'), pd.Timestamp('2023-04-01', tz='UTC')
    full, _ = tm.run_trend(dly, p, first, end)
    cont, w = [], {}
    for m in MONTHS:
        a, b = pd.Timestamp(m + '-01', tz='UTC'), pd.Timestamp(m + '-01', tz='UTC') + pd.offsets.MonthBegin(1)
        s, w, _ = trend_continue(dly, p, w, a, b)
        cont.append(s)
    cont = pd.concat(cont)
    bit = bool(np.array_equal(cont.net.to_numpy(), full.net.to_numpy()) and np.array_equal(cont.gross.to_numpy(), full.gross.to_numpy()))
    # windowed loading (state + only the history the rule needs) gives the same rows
    tmD = tm.Daily
    k = dly.grid.get_loc(pd.Timestamp('2022-01-01', tz='UTC'))
    win = tmD(dly.grid[k:], dly.symbols, dly.close[k:], dly.qv[k:])
    _, w_feb = trend_continue(dly, p, {}, first, pd.Timestamp('2023-02-01', tz='UTC'))[:2]
    s_w, _, _ = trend_continue(win, p, w_feb, pd.Timestamp('2023-02-01', tz='UTC'), pd.Timestamp('2023-03-01', tz='UTC'))
    windowed = bool(np.array_equal(s_w.net.to_numpy(), full.net.loc['2023-02-01':'2023-02-28'].to_numpy()))
    return dict(monthly_continuation_bitwise_equals_frozen_run_trend=bit, windowed_history_bitwise_equal=windowed, days=int(len(full)), passed=bool(bit and windowed))
