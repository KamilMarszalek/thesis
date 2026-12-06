"""Synthetic raw archives and tests 19-22 (+ runner integration) for the monthly score builder. All builds go through build_month_scores."""
# ruff: noqa: E501
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from forward.append_only.core import load_state
from forward.append_only.runner import initial_state
from forward.monthly_scores.builder import build_month_scores, frame_sha, load_scores, sha

KCOLS = ['open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades_count', 'taker_buy_base_vol', 'taker_buy_quote_vol']
PARTS = {'base': ('2022-12-01', '2023-05-01'), 'm1': ('2023-05-01', '2023-06-01'), 'm2': ('2023-06-01', '2023-07-01')}
HOURLY_FROM = pd.Timestamp('2023-01-15', tz='UTC')


def bars(index, rng, scale):
    n = len(index)
    close = 50 * np.exp(np.cumsum(rng.normal(0, scale, n)))
    opn = np.r_[close[0], close[:-1]]
    hi, lo = np.maximum(opn, close) * (1 + rng.uniform(0, 0.002, n)), np.minimum(opn, close) * (1 - rng.uniform(0, 0.002, n))
    vol = rng.lognormal(10, 0.5, n)
    qv = vol * close * (24 if scale > 0.01 else 1) * 20
    tc = rng.integers(500, 5000, n).astype(float)
    return pd.DataFrame({'open': opn, 'high': hi, 'low': lo, 'close': close, 'volume': vol, 'quote_volume': qv, 'trades_count': tc,
                         'taker_buy_base_vol': vol / 2, 'taker_buy_quote_vol': qv / 2}, index=index.rename('open_time'))


def make_archive(root, seed=3, n=28, new=4, permute=False):
    """Daily + hourly archives split into base / m1 / m2 directories (like dev / holdout / forward); `new` symbols first appear in m2."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    syms = [f'S{i:02d}USDT' for i in range(n)] + [f'N{i:02d}USDT' for i in range(new)]
    dgrid = pd.date_range('2022-12-01', '2023-06-30', freq='D', tz='UTC')
    hgrid = pd.date_range(HOURLY_FROM, pd.Timestamp('2023-06-30 23:00', tz='UTC'), freq='h')
    for s in syms:
        d = bars(dgrid, rng, 0.03)
        h = bars(hgrid, rng, 0.004)
        if s.startswith('N'):
            d, h = d[d.index >= '2023-06-01'], h[h.index >= '2023-06-01']
        for part, (a, b) in PARTS.items():
            for kind, f in (('daily', d), ('hourly', h)):
                x = f[(f.index >= a) & (f.index < b)]
                if not len(x):
                    continue
                if permute:
                    x = x.sample(frac=1.0, random_state=seed)
                out = root / f'{kind}_{part}'
                out.mkdir(parents=True, exist_ok=True)
                x.to_parquet(out / f'{s}.parquet')
    return root


def dirs(root, parts):
    return [Path(root) / f'hourly_{p}' for p in parts], [Path(root) / f'daily_{p}' for p in parts]


def state_for(root, month):
    m0 = pd.Timestamp(month + '-01', tz='UTC')
    d = Path(root) / 'states' / f'before_{month}'
    h = initial_state(m0, dict(w_A=0.669608, w_B=0.330392), -0.2146, 'SYNTHETIC', d)
    return d, h


def build(root, archive, month, parts, warm=None, **kw):
    hd, dd = dirs(archive, parts)
    sd, sh = state_for(root, month)
    extra = dict(warm_hours=warm) if warm else {}
    return build_month_scores(month, prev_state_dir=sd, prev_state_hash=sh, hourly_dirs=hd, daily_dirs=dd, out_root=root, real=False, last_consumed='2099-12',
                              load_state=load_state, **extra, **kw)


def tree(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def test_append_and_symbols(tmp):
    arc = make_archive(tmp / 'archive')
    r1 = build(tmp / 'out', arc, '2023-05', ['base', 'm1'])
    m1_files = {k: v for k, v in tree(tmp / 'out').items() if k.startswith('scores/2023-05')}
    r2 = build(tmp / 'out', arc, '2023-06', ['base', 'm1', 'm2'])
    after = tree(tmp / 'out')
    unchanged = all(after[k] == v for k, v in m1_files.items())
    r1b = build(tmp / 'out_with_future', arc, '2023-05', ['base', 'm1', 'm2'])          # m2 raw data + new symbols present
    same_m1 = r1b['manifest']['score_frame_sha256'] == r1['manifest']['score_frame_sha256'] and r1b['manifest']['feature_frame_sha256'] == r1['manifest']['feature_frame_sha256']
    new_syms = sorted(s for s in r2['scores'].symbol.unique() if s.startswith('N'))
    try:
        build(tmp / 'out', arc, '2023-05', ['base', 'm1'])
        overwrite_refused = False
    except FileExistsError:
        overwrite_refused = True
    append = dict(m1_score_files_unchanged_after_m2=unchanged, m2_rows_only_in_m2=bool((r2['scores'].timestamp >= pd.Timestamp('2023-06-01', tz='UTC')).all()),
                  m1_rebuilt_with_future_raw_data_identical=same_m1, overwrite_refused=overwrite_refused, m1_rows=int(len(r1['scores'])), m2_rows=int(len(r2['scores'])),
                  passed=bool(unchanged and same_m1 and overwrite_refused))
    symbols = dict(new_symbols_first_in_m2=4, new_symbols_scored_in_m2=new_syms,
                   note='new symbols are not universe members until the frozen 90-day history rule admits them; their raw files exist from m2',
                   m1_identical_with_new_symbol_files_present=same_m1, passed=bool(same_m1))
    return append, symbols, r1


def test_row_order(tmp, r1_reference):
    arc = make_archive(tmp / 'archive_permuted', permute=True)
    r = build(tmp / 'out_permuted', arc, '2023-05', ['base', 'm1'])
    same = r['manifest']['score_frame_sha256'] == r1_reference['manifest']['score_frame_sha256'] and r['manifest']['feature_frame_sha256'] == r1_reference['manifest']['feature_frame_sha256']
    return dict(raw_rows_permuted_within_every_file=True, scores_identical_after_canonical_alignment=same, features_identical=same,
                bitwise_scores=bool(np.array_equal(r['scores'].magnitude.to_numpy(), r1_reference['scores'].magnitude.to_numpy())), passed=bool(same))


def test_history_tail(tmp):
    arc = make_archive(tmp / 'archive_tail', seed=4)
    full_h = int((pd.Timestamp('2023-06-01', tz='UTC') - HOURLY_FROM) / pd.Timedelta(hours=1))
    a = build(tmp / 'out_tail_min', arc, '2023-06', ['base', 'm1', 'm2'])                  # frozen 1464 h tail
    b = build(tmp / 'out_tail_full', arc, '2023-06', ['base', 'm1', 'm2'], warm=full_h)      # every consumed hour
    same = a['manifest']['score_frame_sha256'] == b['manifest']['score_frame_sha256'] and a['manifest']['feature_frame_sha256'] == b['manifest']['feature_frame_sha256']
    return dict(minimal_tail_hours=1464, full_history_hours=full_h, scores_identical=same, features_identical=same, passed=bool(same))


def test_runner_integration(tmp, r1):
    """Validated SCORES_M -> the existing append-only runner (separate stage). Synthetic market from the same archive."""
    from forward.append_only.runner import run_month
    from forward.append_only.synthetic import SynthMarket
    from forward.append_only.wt import trend_module
    from research.funding_aware.features import ArrayEvents
    from research.xsec.tracking import PRIMARY_ANNUAL_TURNOVER, hourly_budget
    month_dir = Path(r1['dir'])
    scored = load_scores(month_dir, hashlib.sha256((month_dir / 'score_manifest.json').read_bytes()).hexdigest())
    arc = Path(tmp / 'archive')
    prices = {}
    for d in ('hourly_base', 'hourly_m1', 'hourly_m2'):
        for p in (arc / d).glob('*.parquet'):
            prices.setdefault(p.stem, []).append(pd.read_parquet(p).close)
    prices = {k: pd.concat(v).sort_index() for k, v in prices.items()}
    ft = pd.date_range('2023-04-30 16:00', '2023-06-02', freq='8h', tz='UTC') + pd.Timedelta(milliseconds=1)
    events = ArrayEvents({s: (ft.as_unit('ns').asi8, np.full(len(ft), 1e-4), np.full(len(ft), 8.0)) for s in prices})
    funding = {s: pd.Series(1e-4, index=ft) for s in prices}
    end = pd.Timestamp('2023-06-01', tz='UTC')
    sd = Path(tmp / 'out' / 'states' / 'before_2023-05')
    sh = json_hash(sd)
    load_state(sd, sh)
    tm = trend_module()
    daily = tm.load_daily([arc / 'daily_base', arc / 'daily_m1'], pd.Timestamp('2022-12-01', tz='UTC'), end)
    r = run_month(sd, sh, '2023-05', scored_new=scored, market=SynthMarket(prices, funding, end), events=events,
                  price_frame_fn=lambda syms, g: pd.DataFrame({s: prices[s].reindex(g) for s in syms}, index=g), daily=daily,
                  trend_params=tm.TrendParams(), budget=hourly_budget(PRIMARY_ANNUAL_TURNOVER), out_root=tmp / 'runner', synthetic=True)
    return dict(scores_loaded_with_manifest_validation=True, score_rows=int(len(scored)), runner_decision_rows=int(len(r['decisions'])), runner_ledger_hours=int(len(r['ledger'])),
                stages_separate='build_month_scores never calls run_month; run_month consumes only validated scores', state_hash=r['state_hash'], passed=bool(len(r['decisions']) > 0))


def json_hash(state_dir):
    import json
    return json.loads((Path(state_dir) / 'state.json').read_text())['state_hash']


__all__ = ['test_append_and_symbols', 'test_row_order', 'test_history_tail', 'test_runner_integration', 'frame_sha']
