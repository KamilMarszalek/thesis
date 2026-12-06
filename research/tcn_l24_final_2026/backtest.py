"""Controlled model-swap backtest 2026-01-01..2026-10-31: ONE harness (FORWARD-1 Sleeve-A chain), two score columns.
Arm R = frozen FINAL-0 Ridge scores on the frozen panel; arm T = TCN_L24_REPAIRED_FINAL_PRE2026 scores. Everything else identical.
Product = 0.669608 * A + 0.330392 * B, B = authoritative TREND. Run once."""
# ruff: noqa: E402, E501
import hashlib
import json
import sys
from pathlib import Path

MAIN = Path('C:/Users/kamil/thesis')
WT = Path('C:/Users/kamil/.codex/worktrees/50b8/thesis')
sys.path = [str(MAIN)] + [p for p in sys.path if p] + [str(WT / 'forward')]
import numpy as np
import pandas as pd

from research.xsec import blend, bookprobe, deployment, funding_events, magnitude, persistence, sizing, slow
from research.xsec.economics import build_weights
from research.xsec.tracking import PRIMARY_ANNUAL_TURNOVER, desired_portfolio, hourly_budget
from run_forward import Market, MergedEvents, executable, panels

OUT = MAIN / 'artifacts/tcn_l24_final_2026_equity1'
PROTO_SHA = 'a4718c7117143b356160b9a611882530ae3455a47c1aaf3b91a581451a953cd6'
START, END = pd.Timestamp('2026-01-01', tz='UTC'), pd.Timestamp('2026-11-01', tz='UTC')
WA, WB = 0.669608, 0.330392
F1 = WT / 'artifacts/forward1'
SEG = WT / 'artifacts/forward_append_only_semantics_repair0/forward_state/segments'
MONTHS = ['2026-09', '2026-10']
PERP = [MAIN / 'data/raw/xsec2/klines', MAIN / 'data/raw/holdout1/um_klines'] + [MAIN / f'data/raw/forward1/{m}/um_klines' for m in MONTHS] + [MAIN / 'data/raw/forward1/2026-10/um_klines_rest_gapfill']
FUND = [MAIN / 'data/raw/xsec2/funding', MAIN / 'data/raw/holdout1/funding'] + [MAIN / f'data/raw/forward1/{m}/funding' for m in MONTHS]
PRED = magnitude.PREDICTION


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def panel():
    h1w = pd.read_parquet(MAIN / 'data/processed/holdout1/warmup_features.parquet')
    h1 = pd.read_parquet(MAIN / 'data/processed/holdout1/features.parquet')
    p = pd.read_parquet(F1 / 'panel_2026-10-01.parquet')
    sep = p[(p.index >= pd.Timestamp('2026-09-01', tz='UTC'))]
    oc = pd.read_parquet(WT / 'artifacts/forward_monthly_score_builder0/scores/2026-10/features.parquet').set_index('timestamp')
    oc = oc[[c for c in h1.columns if c in oc.columns]]
    out = pd.concat([h1w, h1, sep, oc]).sort_index(kind='mergesort')
    assert not out.reset_index().duplicated(['timestamp', 'symbol']).any() and out.index.max() < END
    return out


def chain(scored, market, events, tag):
    strength = sizing.persistent_strength(scored, PRED)
    wide = persistence.wide_ranks(scored, PRED)
    p_mag = persistence.long_form(persistence.persistent_score(wide), 'p_mag').dropna(subset=['p_mag'])
    persistent = p_mag[p_mag.timestamp >= START].set_index('timestamp').sort_index()
    persistent = persistent.merge(scored.reset_index()[['timestamp', 'symbol', 'return_168h_rank']], on=['timestamp', 'symbol'], how='inner').set_index('timestamp').sort_index()
    live = executable(persistent, market)
    sized, sstats = sizing.size_legs(build_weights(live, 'p_mag'), strength)
    b3 = live.copy()
    b3['B3_WEEKLY'] = b3['return_168h_rank'].to_numpy() * slow.ANCHORS['B3_WEEKLY'][1]
    blended = blend.blend_signal_weights(sized, build_weights(b3, 'B3_WEEKLY'))
    stamps = sorted(blended.timestamp.unique())
    grid = pd.date_range(stamps[0], min(stamps[-1] + pd.Timedelta(hours=slow.EXIT_OFFSET_HOURS), END - pd.Timedelta(hours=1)), freq='h', tz='UTC')
    price, rates = panels(sorted(blended.symbol.unique()), grid, market)
    part = blended[blended['weight'] != 0]
    target = desired_portfolio(part, grid).reindex(columns=price.columns).fillna(0.0)
    funding_events.CanonicalFundingTrackedBook.replay = staticmethod(bookprobe.replay)
    funding_events.CanonicalFundingTrackedBook.events = events
    led = funding_events.CanonicalFundingTrackedBook(target, price, rates, hourly_budget(PRIMARY_ANNUAL_TURNOVER)).run()
    cov = dict(scored_rows=int(len(scored)), scored_rows_2026=int((scored.index >= START).sum()), persistent_rows=int(len(persistent)), executable_rows=int(len(live)),
               blended_rows=int(len(blended)), decision_hours=int(len(stamps)), first_decision=str(stamps[0]), last_decision=str(stamps[-1]), ledger_hours=int(len(led)),
               ledger_first=str(led.index.min()), ledger_last=str(led.index.max()), symbols_traded=int(len(price.columns)), sizing_stats=sstats)
    led.rename_axis('timestamp').reset_index().to_parquet(OUT / f'_work/ledger_{tag}.parquet')
    blended.to_parquet(OUT / f'_work/blended_{tag}.parquet')
    return led, cov


def metrics(r):
    r = r.astype(float)
    sd = r.std(ddof=1)
    eq = (1 + r).cumprod()
    full = np.concatenate([[1.0], eq.to_numpy()])
    add = np.concatenate([[0.0], r.cumsum().to_numpy()])
    return dict(days=len(r), first=str(r.index[0].date()), last=str(r.index[-1].date()), total_additive=float(r.sum()), equity_end_fixed_usd=float(10000 * (1 + r.sum())),
                total_compounded_hypothetical=float(eq.iloc[-1] - 1), ann_arith=float(r.mean() * 365), ann_vol=float(sd * np.sqrt(365)), sharpe=float(r.mean() / sd * np.sqrt(365)),
                max_dd_additive=float((add - np.maximum.accumulate(add)).min()), max_dd_compounded=float((full / np.maximum.accumulate(full) - 1).min()), hit_rate=float((r > 0).mean()))


def block_boot(d, base, reps=10000, block=20, seed=20261006):
    rng = np.random.default_rng(seed)
    n = len(d)
    k = int(np.ceil(n / block))
    dm, ds = [], []
    for _ in range(reps):
        st = rng.integers(0, n, size=k)
        ix = (st[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        a, b = (base + d)[ix], base[ix]
        dm.append(d[ix].mean() * 365)
        ds.append(a.mean() / a.std(ddof=1) * np.sqrt(365) - b.mean() / b.std(ddof=1) * np.sqrt(365))
    dm, ds = np.array(dm), np.array(ds)
    return dict(design='circular block bootstrap, 20-day blocks, 10000 reps, seed 20261006 (PRODUCT-DESIGN-0 bootstrap settings)',
                delta_ann_mean_point=float(d.mean() * 365), delta_ann_mean_ci95=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
                delta_sharpe_point=float((base + d).mean() / (base + d).std(ddof=1) * np.sqrt(365) - base.mean() / base.std(ddof=1) * np.sqrt(365)),
                delta_sharpe_ci95=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], share_delta_mean_le_0=float((dm <= 0).mean()))


def main():
    assert sha(OUT / 'FINAL_TCN_TRAINING_PROTOCOL.json') == PROTO_SHA
    cf = json.loads((OUT / 'code_freeze_before_inference.json').read_text())
    for n, h in cf['files'].items():
        assert sha(MAIN / 'research/tcn_l24_final_2026' / n) == h, n
    pm = json.loads((OUT / 'TCN_2026_PREDICTIONS_MANIFEST.json').read_text())
    assert sha(OUT / 'tcn_2026_predictions.parquet') == pm['predictions_sha256']
    pan = panel()
    model = json.loads((MAIN / 'artifacts/final0/final_model.json').read_text())
    ranked = model['ranked_features']
    ridge = deployment.score_eligible(pan, ranked).copy()
    ridge[PRED] = ridge[ranked].to_numpy(dtype='float64') @ np.asarray(model['coefficients'], dtype='float64') + float(model['intercept'])
    tp = pd.read_parquet(OUT / 'tcn_2026_predictions.parquet')
    tcn = tp[['timestamp', 'symbol', 'score_TCN_L24']].rename(columns={'score_TCN_L24': PRED}).merge(
        pan.reset_index()[['timestamp', 'symbol', 'return_168h_rank']], on=['timestamp', 'symbol'], how='left', validate='one_to_one').set_index('timestamp').sort_index(kind='mergesort')
    rep = dict(protocol_sha256=PROTO_SHA, tcn_rows_without_panel_return_168h_rank=int(tcn.return_168h_rank.isna().sum()))
    tcn = tcn.dropna(subset=['return_168h_rank'])
    market = Market(PERP, FUND, END)
    events = MergedEvents(FUND, END)
    ledR, rep['coverage_ridge'] = chain(ridge, market, events, 'ridge_harness')
    ledT, rep['coverage_tcn'] = chain(tcn, market, events, 'tcn')
    days = pd.date_range(START, END - pd.Timedelta(days=1), freq='D', tz='UTC')
    pdaily = pd.read_csv(F1 / 'product_daily.csv', index_col=0, parse_dates=True)
    p10 = pd.read_parquet(SEG / 'P_ledger_2026-10.parquet')
    Bauth = pd.concat([pdaily.B, p10.B]); Bauth.index = pd.DatetimeIndex(Bauth.index).as_unit('ns')
    Aauth = pd.concat([pdaily.A, p10.A]); Aauth.index = pd.DatetimeIndex(Aauth.index).as_unit('ns')
    Pauth = pd.concat([pdaily['product'], p10['product']]); Pauth.index = pd.DatetimeIndex(Pauth.index).as_unit('ns')
    assert len(Bauth) == len(days) and (Bauth.index == days.as_unit('ns')).all()

    def daily(led):
        a = led.net_return.resample('D').sum()
        a.index = pd.DatetimeIndex(a.index).as_unit('ns')
        return a.reindex(days.as_unit('ns')).fillna(0.0)
    AR, AT = daily(ledR), daily(ledT)
    d = pd.DataFrame(dict(A_ridge_harness=AR, A_tcn=AT, A_ridge_authoritative=Aauth, B_trend=Bauth, product_ridge_authoritative=Pauth))
    d['product_ridge_harness'] = WA * d.A_ridge_harness + WB * d.B_trend
    d['product_tcn'] = WA * d.A_tcn + WB * d.B_trend
    d.rename_axis('date').reset_index().to_parquet(OUT / '_work/daily_returns.parquet')
    rep['ridge_harness_vs_authoritative_A'] = dict(max_abs_daily_diff=float((d.A_ridge_harness - d.A_ridge_authoritative).abs().max()),
                                                   total_diff=float(d.A_ridge_harness.sum() - d.A_ridge_authoritative.sum()),
                                                   days_with_diff_gt_1e9=int(((d.A_ridge_harness - d.A_ridge_authoritative).abs() > 1e-9).sum()))
    per = {'Jan-Aug (previously consumed)': (START, pd.Timestamp('2026-09-01', tz='UTC')), 'Sep (previously observed forward)': (pd.Timestamp('2026-09-01', tz='UTC'), pd.Timestamp('2026-10-01', tz='UTC')),
           'Oct (newly authorized forward month)': (pd.Timestamp('2026-10-01', tz='UTC'), END), 'Jan-Oct (descriptive aggregate)': (START, END)}
    rep['metrics'] = {k: {c: metrics(d.loc[(d.index >= a) & (d.index < b), c]) for c in ['product_tcn', 'product_ridge_harness', 'product_ridge_authoritative', 'A_tcn', 'A_ridge_harness', 'A_ridge_authoritative', 'B_trend']} for k, (a, b) in per.items()}
    for tag, led in (('tcn', ledT), ('ridge_harness', ledR)):
        L = led[(led.index >= START) & (led.index < END)]
        rep[f'sleeveA_components_{tag}'] = dict(price=float(L.price.sum()), funding=float(L.funding.sum()), cost=float(L.cost.sum()), traded=float(L.traded.sum()),
                                                annualized_turnover=float(L.traded.sum() / len(days) * 365), mean_gross=float(L.gross.mean()), mean_net=float(L.net.mean()),
                                                usd_on_K0=dict(price=float(WA * 1e4 * L.price.sum()), funding=float(WA * 1e4 * L.funding.sum()), fees=float(WA * 1e4 * L.cost.sum())),
                                                hours=int(len(L)), nan_net=int(L.net_return.isna().sum()))
    rep['bootstrap_tcn_minus_ridge_harness_product'] = block_boot((d.product_tcn - d.product_ridge_harness).to_numpy(), d.product_ridge_harness.to_numpy())
    rep['bootstrap_tcn_minus_ridge_harness_sleeveA'] = block_boot((d.A_tcn - d.A_ridge_harness).to_numpy(), d.A_ridge_harness.to_numpy())
    rep['correlation_daily_A_tcn_vs_ridge'] = float(np.corrcoef(d.A_tcn, d.A_ridge_harness)[0, 1])
    with (OUT / '_work/backtest_results.json').open('x') as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != 'metrics'}, indent=1, default=str))
    for k, v in rep['metrics'].items():
        print(k, {c: (round(m['total_additive'], 5), round(m['sharpe'], 2)) for c, m in v.items()})


if __name__ == '__main__':
    main()
