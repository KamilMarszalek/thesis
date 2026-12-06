"""FORWARD-MONTHLY-SCORE-BUILDER-0: frozen Sleeve-A model scores for ONE month, from FORWARD_STATE_(M-1) + raw data (infrastructure only).

Pipeline (every step is a frozen function; nothing is refit, reserialized or re-specified):
  authorization gate -> previous-state hash -> model/feature identity -> PIT universe (holdout.universe_members, frozen rule)
  -> frozen features (holdout.build_panel) over [M - WARM_HOURS, M_end) -> rows of month M only -> deployment.score_eligible
  -> frozen Ridge (final_model.json) -> immutable SCORES_M (canonical (timestamp, symbol) order).
The builder never produces portfolio decisions; execution is a separate stage (forward/append_only/runner.run_month).
Requires sys.path[0] = main checkout.
"""
# ruff: noqa: E501
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.xsec import deployment, holdout, magnitude

MAIN = Path('C:/Users/kamil/thesis')
MODEL = MAIN / 'artifacts/final0/final_model.json'
H = pd.Timedelta(hours=1)
WARM_HOURS = 1464                 # the frozen HOLDOUT-1 / FORWARD-1 warm-up (build_holdout1_panel.WARM_START offset)
DERIVED_MIN_LOOKBACK_HOURS = 889  # idiosyncratic_volatility_168h: 168 h window of residuals whose beta needs 720 h + 1 return bar
LAST_CONSUMED_MONTH = '2026-09'
SCORE_COLUMNS = ['timestamp', 'symbol', magnitude.PREDICTION, 'return_168h_rank']


class Refused(RuntimeError):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frame_sha(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes() + json.dumps([str(c) for c in df.columns]).encode()).hexdigest()


def month_bounds(month):
    m0 = pd.Timestamp(month + '-01', tz='UTC')
    return m0, m0 + pd.offsets.MonthBegin(1)


def model_identity():
    m = json.loads(MODEL.read_text())
    ranked, _features, feature_hash, normalisation = deployment.ranked_features()
    coef_hash = hashlib.sha256(json.dumps(dict(coefficients=m['coefficients'], intercept=m['intercept']), sort_keys=True).encode('utf-8')).hexdigest()
    ok = (coef_hash == m['coefficient_sha256'] and feature_hash == m['feature_list_sha256'] and list(ranked) == list(m['ranked_features'])
          and normalisation == m['normalisation'] == 'cross_section')
    return dict(model_file=str(MODEL), model_file_sha256=sha(MODEL), coefficient_sha256=coef_hash, recorded_coefficient_sha256=m['coefficient_sha256'],
                feature_list_sha256=feature_hash, recorded_feature_list_sha256=m['feature_list_sha256'], ordered_features=list(ranked),
                ordered_feature_list_sha256=hashlib.sha256(json.dumps(list(ranked)).encode()).hexdigest(), estimator=m['estimator'], alpha=m['alpha'],
                scaler='NONE: cross-sectional percentile-rank normalisation inside the frozen panel; no fitted scaler exists', deployment_module_sha256=sha(MAIN / 'research/xsec/deployment.py'),
                inference='prediction = ranked_features(float32 -> float64) @ coefficients + intercept (frozen run_holdout1_signals arithmetic)', exact=bool(ok)), m


def score_rows(panel, model, ranked):
    scored = deployment.score_eligible(panel, ranked).copy()
    scored[magnitude.PREDICTION] = scored[ranked].to_numpy(dtype='float64') @ np.asarray(model['coefficients'], dtype='float64') + float(model['intercept'])
    return scored


def canonical(frame):
    return frame.reset_index().sort_values(['timestamp', 'symbol'], kind='stable').reset_index(drop=True)


def build_month_scores(month, *, prev_state_dir, prev_state_hash, hourly_dirs, daily_dirs, out_root, authorized_new_forward_month=False,
                       real=True, warm_hours=WARM_HOURS, last_consumed=LAST_CONSUMED_MONTH, load_state=None):
    """Build SCORES_M once. Refuses an unauthorized pristine month before any raw path is touched; refuses to overwrite."""
    if month > last_consumed and not authorized_new_forward_month:
        raise Refused(f'{month} is pristine forward data: explicit human authorization required (nothing was read)')
    out = Path(out_root) / 'scores' / month
    if out.exists():
        raise FileExistsError(f'SCORES_{month} already exists: refusing to overwrite (no --force; corrections need a new adjudication namespace)')
    m0, m1 = month_bounds(month)
    prev_meta = None
    if load_state is not None:
        st = load_state(prev_state_dir, prev_state_hash)          # STOP on mismatch
        prev_meta = st.meta
        assert pd.Timestamp(st.meta['a_last_hour']) == m0 - H, 'STOP: previous state does not end at the hour before this month'
    ident, model = model_identity()
    if not ident['exact']:
        raise RuntimeError('STOP: frozen model / feature identity does not reproduce')
    members = holdout.universe_members([Path(d) for d in daily_dirs], m1)
    universe = dict(member_days_in_month=int((members.date >= m0).sum()), symbols_in_month=int(members[members.date >= m0].symbol.nunique()))
    if real:
        freeze = json.loads((MAIN / 'artifacts/xsec1/universe_freeze.json').read_text())
        universe['development_digest_reproduces'] = holdout.membership_digest(holdout.development_slice(members)) == freeze['universe_sha256']
        if not universe['development_digest_reproduces']:
            raise RuntimeError('STOP: the frozen universe no longer reproduces its development digest')
    membership = {s: set(p.date) for s, p in members.groupby('symbol')}
    liquidity = {s: dict(zip(p.date, p.median_quote_volume_30d, strict=True)) for s, p in members.groupby('symbol')}
    available = {p.stem for d in hourly_dirs for p in Path(d).glob('*.parquet')}
    symbols = sorted(set(membership) & available)
    panel, stats = holdout.build_panel(symbols, membership, liquidity, [Path(d) for d in hourly_dirs], start=m0 - H * warm_hours, end=m1)
    feats = panel[(panel.index >= m0) & (panel.index < m1)]
    ranked = ident['ordered_features']
    scored = score_rows(feats, model, ranked)
    features_c = canonical(feats)
    scores_c = canonical(scored[['symbol', magnitude.PREDICTION, 'return_168h_rank']])[SCORE_COLUMNS]
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'features.parquet').open('xb') as fh:
        features_c.to_parquet(fh, index=False)
    with (out / 'scores.parquet').open('xb') as fh:
        scores_c.to_parquet(fh, index=False)
    used = sorted({p for d in hourly_dirs for p in Path(d).glob('*.parquet') if p.stem in set(symbols)} | {p for d in daily_dirs for p in Path(d).glob('*.parquet')})
    raw_digest = hashlib.sha256(''.join(f'{p.as_posix()}:{sha(p)}' for p in used).encode()).hexdigest()
    manifest = dict(month=month, previous_state_hash=prev_state_hash, previous_state_label=(prev_meta or {}).get('label'), raw_input_files=len(used), raw_input_files_digest=raw_digest,
                    ordered_feature_list_sha256=ident['ordered_feature_list_sha256'], feature_list_sha256=ident['feature_list_sha256'], model_file_sha256=ident['model_file_sha256'],
                    coefficient_sha256=ident['coefficient_sha256'], scaler=ident['scaler'], score_file_sha256=sha(out / 'scores.parquet'), feature_file_sha256=sha(out / 'features.parquet'),
                    score_frame_sha256=frame_sha(scores_c), feature_frame_sha256=frame_sha(features_c), score_rows=int(len(scores_c)), feature_rows=int(len(features_c)),
                    first_timestamp=str(scores_c.timestamp.min()), last_timestamp=str(scores_c.timestamp.max()), symbol_count=int(scores_c.symbol.nunique()),
                    warm_hours=warm_hours, code_sha256={p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}, universe=universe, panel_stats=stats)
    with (out / 'score_manifest.json').open('x', encoding='utf-8') as fh:
        fh.write(json.dumps(manifest, indent=2, default=str) + '\n')
    prov = dict(month=month, built_utc=datetime.now(UTC).isoformat(), hourly_dirs=[str(d) for d in hourly_dirs], daily_dirs=[str(d) for d in daily_dirs],
                raw_window=[str(m0 - H * warm_hours), str(m1)], files={p.as_posix(): sha(p) for p in used}, model=ident)
    with (out / 'score_provenance.json').open('x', encoding='utf-8') as fh:
        fh.write(json.dumps(prov, indent=2, default=str) + '\n')
    return dict(dir=out, manifest=manifest, manifest_sha256=sha(out / 'score_manifest.json'), features=features_c, scores=scores_c, panel=panel, members=members)


def load_scores(month_dir, expected_manifest_sha256):
    """Validated SCORES_M for the execution stage: manifest hash, file hashes and frame hashes must all reproduce; else STOP."""
    month_dir = Path(month_dir)
    if sha(month_dir / 'score_manifest.json') != expected_manifest_sha256:
        raise RuntimeError('STOP: score manifest hash mismatch')
    man = json.loads((month_dir / 'score_manifest.json').read_text())
    if sha(month_dir / 'scores.parquet') != man['score_file_sha256'] or sha(month_dir / 'features.parquet') != man['feature_file_sha256']:
        raise RuntimeError('STOP: score/feature file hash mismatch')
    s = pd.read_parquet(month_dir / 'scores.parquet')
    if frame_sha(s) != man['score_frame_sha256']:
        raise RuntimeError('STOP: score frame hash mismatch')
    return s.set_index('timestamp')[['symbol', magnitude.PREDICTION, 'return_168h_rank']]
