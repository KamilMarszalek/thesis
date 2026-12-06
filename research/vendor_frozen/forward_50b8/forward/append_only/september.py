"""Section 9 + 17: bootstrap FORWARD_STATE_2026-08 from the authoritative FORWARD-1 record, run September through the append-only runner
in BOOTSTRAP-INGEST mode (September is already consumed: its decisions are ingested, never recomputed), prove bitwise reproduction of the
authoritative September ledger, and freeze FORWARD_STATE_2026-09. Reads only data through 2026-09-30; no October path exists here."""
# ruff: noqa: E501
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forward.append_only.core import CUM_TAIL, RANK_TAIL, execute_rows, frame_digest, load_state, trend_continue, wide_inputs
from forward.append_only.runner import initial_state, run_month
from forward.append_only.wt import trend_module
from research.port_opt.engine import CommonEngine
from research.xsec import deployment, magnitude, slow
from research.xsec.tracking import PRIMARY_ANNUAL_TURNOVER, desired_portfolio, hourly_budget

MAIN = Path('C:/Users/kamil/thesis')
WT = Path(__file__).resolve().parents[2]
F1 = WT / 'artifacts/forward1'
H = pd.Timedelta(hours=1)
JAN, SEP, OCT = (pd.Timestamp(x, tz='UTC') for x in ('2026-01-01', '2026-09-01', '2026-10-01'))
EDGE_AUG, EDGE_SEP = SEP - H, OCT - H
MONTHS = ['2026-09']
PERP = [MAIN / 'data/raw/xsec2/klines', MAIN / 'data/raw/holdout1/um_klines', MAIN / 'data/raw/forward1/2026-09/um_klines']
FUND = [MAIN / 'data/raw/xsec2/funding', MAIN / 'data/raw/holdout1/funding', MAIN / 'data/raw/forward1/2026-09/funding']
DAILY = [MAIN / 'data/raw/xsec0/spot_1d', MAIN / 'data/raw/holdout1/spot_1d', MAIN / 'data/raw/forward1/2026-09/spot_1d']


def load_forward1():
    import sys
    sys.path.insert(1, str(WT / 'forward'))
    from run_forward import Market, MergedEvents, panels
    return Market, MergedEvents, panels


def anchored_decisions():
    h1w = pd.read_parquet(MAIN / 'artifacts/holdout1/final_desired_weights.parquet')
    un = pd.read_parquet(F1 / 'debug/blended.parquet')
    return pd.concat([h1w[h1w.timestamp < EDGE_AUG], un[un.timestamp >= EDGE_AUG]], ignore_index=True), un


def rel(p):
    p = Path(p)
    return p.relative_to(WT).as_posix() if p.is_relative_to(WT) else str(p)


def bitwise_cols(a, b, cols):
    return {c: bool(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)) for c in cols}


def main(out_root, product_protocol):
    out_root = Path(out_root)
    Market, MergedEvents, panels = load_forward1()
    tm = trend_module()
    report = {}
    D, un = anchored_decisions()
    stamps = sorted(D.timestamp.unique())
    grid = pd.date_range(stamps[0], min(stamps[-1] + pd.Timedelta(hours=slow.EXIT_OFFSET_HOURS), OCT - H), freq='h', tz='UTC')
    market = Market(PERP, FUND, OCT)
    events = MergedEvents(FUND, OCT)
    budget = hourly_budget(PRIMARY_ANNUAL_TURNOVER)
    price, _ = panels(sorted(D.symbol.unique()), grid, market)
    cols = list(price.columns)
    target_full = desired_portfolio(D[D['weight'] != 0], grid).reindex(columns=cols).fillna(0.0)
    auth = pd.read_parquet(F1 / 'sleeveA_canonical_hourly.parquet').set_index('timestamp')

    # ---- bootstrap FORWARD_STATE_2026-08 (end of the hour 2026-08-31 23:00) from the authoritative run
    k = grid.get_loc(EDGE_AUG)
    eng = CommonEngine(grid[:k + 1], cols, price.reindex(index=grid[:k + 1], columns=cols).to_numpy(float), events, budget)
    led_aug = eng.run(target_full.to_numpy()[:k + 1])
    q, last = eng.state()
    report['jan_aug_engine_bitwise_vs_authoritative'] = all(bitwise_cols(led_aug, auth.loc[:EDGE_AUG], [c for c in led_aug.columns if c in auth.columns]).values())
    pre = D[(D.timestamp < EDGE_AUG) & (D['weight'] != 0)]
    cum = pre.pivot_table(index='timestamp', columns='symbol', values='weight', aggfunc='sum').reindex(grid[:k + 1]).fillna(0.0).cumsum()
    cum_tail = cum.iloc[-CUM_TAIL:]
    persistent = pd.read_parquet(F1 / 'debug/persistent.parquet')
    live = pd.read_parquet(F1 / 'debug/live.parquet')
    strength = pd.read_parquet(F1 / 'debug/strength.parquet')

    def pending_at(hour):
        rows = persistent.loc[[hour]][['symbol', 'p_mag', 'return_168h_rank']] if hour in persistent.index else persistent.iloc[0:0][['symbol', 'p_mag', 'return_168h_rank']]
        order = list(live.loc[[hour]].symbol) if hour in live.index else []
        first = rows.set_index('symbol').loc[order].reset_index() if order else rows.iloc[0:0].reset_index(drop=True)
        rest = rows[~rows.symbol.isin(order)].reset_index(drop=True)
        out = pd.concat([first, rest], ignore_index=True)[['symbol', 'p_mag', 'return_168h_rank']]
        out.index = pd.DatetimeIndex([hour] * len(out), name='timestamp')
        return out, strength.loc[[hour]]
    pend_aug, pend_aug_s = pending_at(EDGE_AUG)
    panel = pd.read_parquet(F1 / 'panel_2026-10-01.parquet')
    model = json.loads((MAIN / 'artifacts/final0/final_model.json').read_text())
    scored = deployment.score_eligible(panel, model['ranked_features']).copy()
    scored[magnitude.PREDICTION] = scored[model['ranked_features']].to_numpy(dtype='float64') @ np.asarray(model['coefficients'], dtype='float64') + float(model['intercept'])
    r_aug, c_aug = wide_inputs(scored[(scored.index >= EDGE_AUG - H * (RANK_TAIL - 1)) & (scored.index <= EDGE_AUG)], EDGE_AUG - H * (RANK_TAIL - 1), SEP)
    d_aug = tm.load_daily(DAILY, pd.Timestamp('2025-01-01', tz='UTC'), OCT)
    b_aug, w_aug, mem_aug = trend_continue(d_aug, tm.TrendParams(), {}, JAN, SEP)
    full_b, _ = tm.run_trend(d_aug, tm.TrendParams(), JAN, OCT)
    report['trend_jan_aug_continuation_bitwise_vs_run_trend'] = bool(np.array_equal(b_aug.net.to_numpy(), full_b.net.loc[:EDGE_AUG].to_numpy()))
    eng_frame = pd.DataFrame({'symbol': cols, 'quantity': q, 'last': last})
    s_aug_dir = out_root / 'states' / '2026-08'
    s_aug_hash = initial_state(SEP, product_protocol['weights'] | {}, product_protocol['risk_halt_additive_drawdown'], 'PRODUCT-DESIGN-0:c4f013eebbd2ea2e', s_aug_dir,
                               engine=eng_frame, cum_tail=cum_tail, b_weights=pd.DataFrame({'symbol': list(w_aug), 'w': list(w_aug.values())}),
                               a_last_hour=EDGE_AUG, b_last_day=SEP - pd.Timedelta(days=1), pending=pend_aug, pending_strength=pend_aug_s, ranks_tail=r_aug, centred_tail=c_aug,
                               extra_meta=dict(label='FORWARD_STATE_2026-08 (bootstrap from authoritative HOLDOUT-1 + FORWARD-1 record)', bootstrap=True))

    # ---- pending execution of 2026-08-31 23:00 must equal the authoritative decisions of that hour
    ex = execute_rows(pend_aug, pend_aug_s, market).sort_values(['timestamp', 'symbol'], kind='stable').reset_index(drop=True)
    ref = D[D.timestamp == EDGE_AUG].sort_values(['timestamp', 'symbol'], kind='stable').reset_index(drop=True)
    report['aug31_2300_pending_execution'] = dict(rows=int(len(ex)), authoritative_rows=int(len(ref)), symbols_equal=bool(len(ex) == len(ref) and (ex.symbol == ref.symbol).all()),
                                                 bitwise=bool(len(ex) == len(ref) and all(np.array_equal(ex[c].to_numpy(), ref[c].to_numpy()) for c in ('w_x7', 'w_b3', 'weight'))))

    # ---- September through the runner (BOOTSTRAP-INGEST: already-consumed decisions, never recomputed)
    sep_dec = D[(D.timestamp >= SEP) & (D.timestamp < OCT)].reset_index(drop=True)
    pend_sep, pend_sep_s = pending_at(EDGE_SEP)
    r_sep, c_sep = wide_inputs(scored[(scored.index >= EDGE_SEP - H * (RANK_TAIL - 1)) & (scored.index <= EDGE_SEP)], EDGE_SEP - H * (RANK_TAIL - 1), OCT)
    files = sorted(p for d in (MAIN / 'data/raw/forward1/2026-09').iterdir() for p in d.glob('*.parquet'))
    import hashlib
    prov = dict(month='2026-09', download_manifest=json.loads((F1 / 'download_manifest_2026-09.json').read_text()), source='https://data.binance.vision (monthly archives)',
                files=len(files), files_sha256_digest=hashlib.sha256(''.join(hashlib.sha256(p.read_bytes()).hexdigest() + p.relative_to(MAIN).as_posix() for p in files).encode()).hexdigest(),
                date_range=['2026-09-01T00:00Z', '2026-09-30T23:00Z'], product_design0_contract='PRODUCT-DESIGN-0:c4f013eebbd2ea2e')
    res = run_month(s_aug_dir, s_aug_hash, '2026-09', scored_new=None, market=market, events=events,
                    price_frame_fn=lambda syms, g: panels(syms, g, market)[0].reindex(columns=syms), daily=d_aug, trend_params=tm.TrendParams(), budget=budget,
                    out_root=out_root, authoritative_decisions=sep_dec,
                    bootstrap_tails=dict(pending=pend_sep, pending_strength=pend_sep_s, ranks_tail=r_sep, centred_tail=c_sep), provenance=prov)
    led = res['ledger']
    auth_sep = auth.loc[SEP:]
    cmp_cols = [c for c in led.columns if c in auth_sep.columns]
    report['september_sleeveA_ledger_bitwise'] = bitwise_cols(led, auth_sep, cmp_cols)
    report['september_sleeveA_ledger_rows'] = [int(len(led)), int(len(auth_sep))]
    report['september_trend_bitwise_vs_run_trend'] = bool(np.array_equal(res['trend'].net.to_numpy(), full_b.net.loc[SEP:].to_numpy()))
    pdaily = pd.read_csv(F1 / 'product_daily.csv', index_col=0, parse_dates=True)
    fwd = pdaily[pdaily.index >= SEP]
    prod = res['product']
    report['september_product_daily_max_abs_vs_forward1_csv'] = float(np.abs(prod['product'].to_numpy() - fwd['product'].to_numpy()).max())
    rep = json.loads((F1 / 'product_report_2026-09.json').read_text())['forward']
    tot = float(prod['product'].sum())
    report['september_product_total'] = dict(append_only=tot, authoritative=rep['product']['total_additive'], abs_diff=abs(tot - rep['product']['total_additive']))
    report['september_sleeveA_total'] = dict(append_only=float(prod.A.sum()), authoritative=rep['A']['total_additive'])
    report['september_sleeveB_total'] = dict(append_only=float(prod.B.sum()), authoritative=rep['B']['total_additive'])
    report['risk_halt'] = dict(append_only=res['pstate']['halted'], authoritative=bool(json.loads((F1 / 'product_report_2026-09.json').read_text())['risk_halt_triggered']))
    report['september_terminal_state'] = dict(state_hash=res['state_hash'], state_dir=rel(res['state_dir']), segments=res['segments'],
                                              previous_state_hash=s_aug_hash, pending_hour=str(EDGE_SEP), pending_rows=int(len(pend_sep)))
    st = load_state(res['state_dir'], res['state_hash'])
    report['september_terminal_state_reloads'] = True
    report['september_terminal_state_meta'] = {k: v for k, v in st.meta.items() if k not in ('provenance',)}
    report['bootstrap_state_2026_08'] = dict(state_hash=s_aug_hash, state_dir=rel(s_aug_dir))
    report['passed'] = bool(report['jan_aug_engine_bitwise_vs_authoritative'] and report['trend_jan_aug_continuation_bitwise_vs_run_trend']
                            and report['aug31_2300_pending_execution']['bitwise'] and all(report['september_sleeveA_ledger_bitwise'].values())
                            and report['september_sleeveA_ledger_rows'][0] == report['september_sleeveA_ledger_rows'][1] and report['september_trend_bitwise_vs_run_trend']
                            and report['september_product_daily_max_abs_vs_forward1_csv'] < 1e-15 and report['september_product_total']['abs_diff'] < 1e-15
                            and report['risk_halt']['append_only'] == report['risk_halt']['authoritative'])
    return report, st
