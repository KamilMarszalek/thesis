"""FORWARD-MONTHLY-SCORE-BUILDER-0 phase driver (INFRASTRUCTURE / REPRODUCIBILITY; consumed data through 2026-09-30 only).
   cd C:/Users/kamil/thesis && python <worktree>/forward/monthly_scores/phase.py {init|synthetic|september}"""
# ruff: noqa: E402, E501
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
MAIN = Path('C:/Users/kamil/thesis')
sys.path = [str(MAIN)] + [p for p in sys.path if Path(p or '.').resolve() not in (WT.resolve(), HERE.resolve(), (WT / 'forward').resolve())] + [str(WT)]

OUT = WT / 'artifacts/forward_monthly_score_builder0'
PHASE = 'FORWARD-MONTHLY-SCORE-BUILDER-0'
OWNER = f'{PHASE}:claude'
REPAIR = WT / 'artifacts/forward_append_only_semantics_repair0'
REPAIR_CONTRACT = 'FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0:d7a59b77d6feb6449df5e110c6610393a0e49d3db23eed37ed1681b57d6b6c3b'
S_AUG = ('forward_state/states/2026-08', '26f500e9cab0b816e4a3b89463f38ab76b77afb0fc22c27e0465eedb99480af7')
S_SEP = ('forward_state/states/2026-09', '99c670d72d6010f0a50ecaf84d4f58729cdbfbdd68157712a0e281e4c683516e')
F1 = WT / 'artifacts/forward1'
HOURLY = [MAIN / 'data/raw/xsec1/spot_1h', MAIN / 'data/raw/holdout1/spot_1h', MAIN / 'data/raw/forward1/2026-09/spot_1h']
DAILY = [MAIN / 'data/raw/xsec0/spot_1d', MAIN / 'data/raw/holdout1/spot_1d', MAIN / 'data/raw/forward1/2026-09/spot_1d']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.now(UTC).isoformat()


def write(name, value):
    p = OUT / name
    if name != 'owner.json':
        assert json.loads((OUT / 'owner.json').read_text())['owner'] == OWNER
    assert not (OUT / 'artifact_hashes.json').exists(), 'STOP frozen'
    with p.open('x', encoding='utf-8', newline='\n') as fh:
        fh.write(value if isinstance(value, str) else json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def init():
    from forward.append_only.core import load_state
    from forward.monthly_scores.builder import WARM_HOURS, DERIVED_MIN_LOOKBACK_HOURS, model_identity
    OUT.mkdir(parents=True, exist_ok=False)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WT, text=True).strip()
    write('owner.json', dict(owner=OWNER, phase=PHASE, created_utc=utc(), git_HEAD=head, classification='INFRASTRUCTURE / REPRODUCIBILITY',
                             authorization='Autoryzuję: FORWARD-MONTHLY-SCORE-BUILDER-0 (human, pasted in session 2026-10-07)', latest_allowed_raw_timestamp='2026-09-30T23:59:59.999Z'))
    pf = json.loads((WT / 'artifacts/product_design0/freeze.json').read_text())
    write('product_binding.json', dict(contract=pf['contract'], exact=pf['contract'] == 'PRODUCT-DESIGN-0:c4f013eebbd2ea2e' and all(sha(WT / k) == v for k, v in pf['sha256'].items())))
    rf = json.loads((REPAIR / 'repair_freeze.json').read_text())
    payload_ok = hashlib.sha256(json.dumps(rf['canonical_payload'], sort_keys=True, separators=(',', ':')).encode()).hexdigest() == REPAIR_CONTRACT.split(':')[1]
    files_ok = all(sha(REPAIR / k) == v for k, v in rf['canonical_payload']['artifacts'].items())
    code_ok = all(sha(WT / k) == v for k, v in rf['canonical_payload']['code'].items())
    aug = load_state(REPAIR / S_AUG[0], S_AUG[1])
    sep = load_state(REPAIR / S_SEP[0], S_SEP[1])
    write('append_only_repair_binding.json', dict(contract=rf['contract'], expected=REPAIR_CONTRACT, payload_recomputed=payload_ok, artifacts_unchanged=files_ok, code_unchanged=code_ok,
                                                  august_state=dict(hash=S_AUG[1], reloads=True, a_last_hour=aug.meta['a_last_hour']),
                                                  september_state=dict(hash=S_SEP[1], reloads=True, a_last_hour=sep.meta['a_last_hour']),
                                                  exact=bool(rf['contract'] == REPAIR_CONTRACT and payload_ok and files_ok and code_ok)))
    ident, model = model_identity()
    write('model_binding.json', dict(identity=ident, exact=ident['exact'], refit=False, reserialized=False, checkpoint='artifacts/final0/final_model.json (the only FINAL-0 deployment model)',
                                     final0_contract_sha256=model['contract_sha256']))
    fi = json.loads((MAIN / 'artifacts/final0/final_candidate_identity.json').read_text())['fields']
    write('feature_binding.json', dict(ordered_features=ident['ordered_features'], ordered_feature_list_sha256=ident['ordered_feature_list_sha256'], feature_list_sha256=ident['feature_list_sha256'],
                                       final0_feature_order=fi['feature_order'], equals_final0_order=ident['ordered_features'] == fi['feature_order'],
                                       optional_columns='NONE', dropped_columns='NONE', imputed_columns='NONE', panel_columns='13 ranked features (float32) + symbol + n_assets + n_usable'))
    write('universe_binding.json', dict(rule_sha256=fi['universe_rule_sha256'], parameters=fi['universe_parameters'], implementation='research.xsec.holdout.universe_members (frozen functions, dates explicit)',
                                        development_digest_check='required on every real build (XSEC-1 universe_freeze)'))
    write('score_builder_contract.json', dict(input=['FORWARD_STATE_(M-1) directory + hash (re-verified)', 'raw hourly + daily archives through the end of M', 'frozen FINAL-0 model + feature list'],
                                              output=['scores/<M>/features.parquet (canonical (timestamp, symbol))', 'scores/<M>/scores.parquet', 'score_manifest.json', 'score_provenance.json'],
                                              does_not=['produce portfolio decisions', 'trigger execution', 'refit or reserialize the model', 'regenerate or replace previously frozen scores'],
                                              stages='score build and portfolio execution are separate: execution reads only validated scores (load_scores) via runner.run_month(scored_new=...)'))
    write('history_tail_contract.json', dict(feature_tail_hours=WARM_HOURS, source='frozen HOLDOUT-1/FORWARD-1 warm-up (build_holdout1_panel WARM_START offset)',
                                             derived_minimum_full_window_hours=DERIVED_MIN_LOOKBACK_HOURS,
                                             derivation='idiosyncratic_volatility_168h = 168 h rolling std of residuals own - beta*factor, beta from 720 h rolling moments of 1 h returns (+1 bar) -> 889 h; other features need <= 721 h (720 h volume z-scores, 720 h beta, 168 h returns/high)',
                                             empirical=dict(tail_1464h='September features bitwise equal to the authoritative Jan-start build (36 432 rows)', tail_792h='30 cells of idiosyncratic_volatility_168h_rank differ (insufficient)'),
                                             universe_tail='daily archive since listing (MIN_HISTORY_DAYS 90, trailing 30 d, reset-after-gap 2 d, decision lag 1 d): the frozen rule needs each symbol\'s daily history; consumed and immutable',
                                             model_state='none (stateless linear model on per-timestamp ranks); no scaler state', persistence_state='carried by FORWARD_STATE (71 h ranks/centred) for the execution stage, not by the score builder'))
    write('causality_contract.json', dict(score_row_t='features use hourly bars with open_time <= t (closes <= C_t); cross-sectional ranks over rows of timestamp t only; universe from daily bars <= day(t) - 1',
                                          forbidden=['future bar', 'future membership', 'future liquidity', 'future funding (not a feature input)', 'month-end information leaking backward'],
                                          raw_boundary='latest raw timestamp read: 2026-09-30 23:00 open_time (close 2026-09-30 23:59:59.999)'))
    write('monthly_score_artifact_contract.json', dict(files=['scores.parquet', 'features.parquet', 'score_manifest.json', 'score_provenance.json'],
                                                       manifest_fields=['month', 'previous_state_hash', 'raw_input_files_digest', 'ordered_feature_list_sha256', 'model_file_sha256', 'coefficient_sha256', 'scaler',
                                                                        'score_file_sha256', 'feature_file_sha256', 'score_rows', 'first_timestamp', 'last_timestamp', 'symbol_count', 'code_sha256'],
                                                       overwrite='refused (FileExistsError); no --force; corrections need a new adjudication namespace',
                                                       authorization='months after 2026-09 refused (Refused) before any raw path is touched unless authorized_new_forward_month=True'))
    print('init done')


def synthetic():
    import forward.monthly_scores.synthetic as S
    root = OUT / 'synthetic_runs'
    root.mkdir(parents=True, exist_ok=False)
    a, s, r1 = S.test_append_and_symbols(root)
    write('synthetic_append_invariance.json', a)
    write('synthetic_symbol_append_test.json', s)
    write('synthetic_row_order_test.json', S.test_row_order(root, r1))
    write('synthetic_history_tail_test.json', S.test_history_tail(root))
    (OUT / '_integration_synthetic.json').write_text(json.dumps(S.test_runner_integration(root, r1), indent=2, default=str))
    print('synthetic done')


class Firewall:
    """Counts every file open / directory scan / parquet read / socket connection, and flags any October or network touch."""

    def __init__(self):
        self.events = {'open': 0, 'scandir': 0, 'read_parquet': 0, 'socket': 0}
        self.october = []
        self.network = []
        self.active = False

    def hook(self, event, args):
        if not self.active:
            return
        if event in ('open', 'os.scandir', 'os.listdir'):
            self.events['open' if event == 'open' else 'scandir'] += 1
            path = str(args[0]) if args else ''
            if '2026-10' in path or 'forward1\\2026-1' in path.replace('/', '\\') and '2026-09' not in path:
                self.october.append(path)
        elif event.startswith('socket.') or event.startswith('urllib'):
            self.events['socket'] += 1
            self.network.append(event)


def september():
    import pandas as pd

    import forward.monthly_scores.builder as B
    from forward.append_only.core import load_state
    from research.xsec import holdout, persistence, sizing
    from research.xsec.magnitude import PREDICTION
    fw = Firewall()
    sys.addaudithook(fw.hook)
    orig = pd.read_parquet

    def logged(path, *a, **k):
        if fw.active:
            fw.events['read_parquet'] += 1
            if '2026-10' in str(path):
                fw.october.append(str(path))
        return orig(path, *a, **k)
    pd.read_parquet = logged
    holdout.pd.read_parquet = logged
    SEPT, OCT = pd.Timestamp('2026-09-01', tz='UTC'), pd.Timestamp('2026-10-01', tz='UTC')
    fw.active = True
    r = B.build_month_scores('2026-09', prev_state_dir=REPAIR / S_AUG[0], prev_state_hash=S_AUG[1], hourly_dirs=HOURLY, daily_dirs=DAILY, out_root=OUT, load_state=load_state)
    fw.active = False
    ident, model = B.model_identity()
    auth_panel = pd.read_parquet(F1 / 'panel_2026-10-01.parquet')
    auth_feats = B.canonical(auth_panel[(auth_panel.index >= SEPT) & (auth_panel.index < OCT)])
    mine = r['features']
    same_keys = bool(len(mine) == len(auth_feats) and (mine.timestamp.values == auth_feats.timestamp.values).all() and (mine.symbol.values == auth_feats.symbol.values).all())
    cols_equal = list(mine.columns) == list(auth_feats.columns)
    per_col = {c: dict(values_bitwise=bool(mine[c].equals(auth_feats[c])), null_mask_equal=bool((mine[c].isna() == auth_feats[c].isna()).all()),
                       finite_mask_equal=bool((pd.to_numeric(mine[c], errors='coerce').notna() == pd.to_numeric(auth_feats[c], errors='coerce').notna()).all()))
               for c in mine.columns if c not in ('timestamp', 'symbol')} if same_keys else {}
    feat_bitwise = bool(same_keys and cols_equal and mine.equals(auth_feats))
    write('september_feature_reproduction.json', dict(rows=[int(len(mine)), int(len(auth_feats))], keys_exact=same_keys, columns_and_order_exact=cols_equal, per_column=per_col,
                                                      bitwise_after_canonical_alignment=feat_bitwise, authoritative_source='artifacts/forward1/panel_2026-10-01.parquet (FORWARD-1 build, Jan-1464 h start)',
                                                      authoritative_sha256=sha(F1 / 'panel_2026-10-01.parquet'), feature_frame_sha256=r['manifest']['feature_frame_sha256']))
    auth_scored = B.score_rows(auth_panel, model, ident['ordered_features'])
    auth_s = B.canonical(auth_scored[(auth_scored.index >= SEPT) & (auth_scored.index < OCT)][['symbol', PREDICTION, 'return_168h_rank']])[B.SCORE_COLUMNS]
    ms = r['scores']
    s_keys = bool(len(ms) == len(auth_s) and (ms.timestamp.values == auth_s.timestamp.values).all() and (ms.symbol.values == auth_s.symbol.values).all())
    s_bit = bool(s_keys and ms.equals(auth_s))
    maxdiff = float((ms[PREDICTION] - auth_s[PREDICTION]).abs().max()) if s_keys else None
    # cross-check against FORWARD-1's own persisted intermediates (computed from the scores it actually used)
    late_aug = B.canonical(auth_scored[(auth_scored.index >= SEPT - pd.Timedelta(hours=96)) & (auth_scored.index < SEPT)][['symbol', PREDICTION, 'return_168h_rank']])[B.SCORE_COLUMNS]
    joined = pd.concat([late_aug, ms]).set_index('timestamp')
    strength = sizing.persistent_strength(joined, PREDICTION)
    dbg_strength = pd.read_parquet(F1 / 'debug/strength.parquet')
    st_cmp = strength.loc[SEPT:OCT - pd.Timedelta(hours=1)]
    db = dbg_strength.loc[SEPT:OCT - pd.Timedelta(hours=1)].reindex(columns=st_cmp.columns)
    strength_bitwise = bool(st_cmp.shape == db.shape and ((st_cmp.to_numpy() == db.to_numpy()) | (st_cmp.isna().to_numpy() & db.isna().to_numpy())).all())
    pm = persistence.long_form(persistence.persistent_score(persistence.wide_ranks(joined, PREDICTION)), 'p_mag').dropna(subset=['p_mag'])
    pm = pm[pm.timestamp >= SEPT].sort_values(['timestamp', 'symbol']).reset_index(drop=True)
    dp = pd.read_parquet(F1 / 'debug/persistent.parquet').reset_index()
    dp = dp[(dp.timestamp >= SEPT) & (dp.timestamp < OCT)][['timestamp', 'symbol', 'p_mag']].sort_values(['timestamp', 'symbol']).reset_index(drop=True)
    mm = pm.merge(dp, on=['timestamp', 'symbol'], how='inner', suffixes=('_b', '_f'))
    pmag_bitwise = bool(len(mm) == len(dp) and (mm.p_mag_b.to_numpy() == mm.p_mag_f.to_numpy()).all())
    write('september_score_reproduction.json', dict(rows=[int(len(ms)), int(len(auth_s))], keys_exact=s_keys, bitwise_after_canonical_alignment=s_bit, max_abs_score_difference=maxdiff,
                                                    model_identity_exact=ident['exact'], model_file_sha256=ident['model_file_sha256'], input_feature_frame_sha256=r['manifest']['feature_frame_sha256'],
                                                    authoritative_scores='frozen scoring (score_eligible + FINAL-0 Ridge) of the authoritative FORWARD-1 panel, exactly as run_forward.sleeve_a',
                                                    cross_check_vs_forward1_strength_bitwise=strength_bitwise, cross_check_vs_forward1_p_mag_bitwise=pmag_bitwise, p_mag_rows_compared=int(len(mm)),
                                                    time_range=[r['manifest']['first_timestamp'], r['manifest']['last_timestamp']], score_manifest_sha256=r['manifest_sha256'],
                                                    classification='BITWISE PASS' if s_bit else 'STOP: classify before proceeding',
                                                    invariant='the PRODUCT-DESIGN-0 tie-break defect lives downstream of scores (portfolio construction) and grants NO tolerance at score level'))
    # month boundary
    last_aug = auth_panel[(auth_panel.index < SEPT)].index.max()
    hours = sorted(ms.timestamp.unique())
    gaps = [str(a) for a, b in zip(hours[:-1], hours[1:], strict=True) if b - a != pd.Timedelta(hours=1)]
    write('aug_sep_boundary_test.json', dict(last_historical_input_hour=str(last_aug), first_september_score_hour=str(hours[0]), continuous_after_boundary=bool(hours[0] - last_aug == pd.Timedelta(hours=1)),
                                             duplicate_keys=int(ms.duplicated(['timestamp', 'symbol']).sum()), hourly_gaps_in_september=gaps,
                                             sep1_0000_rows_bitwise=bool(ms[ms.timestamp == SEPT].reset_index(drop=True).equals(auth_s[auth_s.timestamp == SEPT].reset_index(drop=True))),
                                             passed=bool(hours[0] - last_aug == pd.Timedelta(hours=1) and not ms.duplicated(['timestamp', 'symbol']).any() and s_bit)))
    # right edge + causality prefix: a build truncated mid-month must agree on every earlier row
    cut = pd.Timestamp('2026-09-15 12:00', tz='UTC')
    members = holdout.universe_members(DAILY, OCT)
    membership = {s: set(p.date) for s, p in members.groupby('symbol')}
    liquidity = {s: dict(zip(p.date, p.median_quote_volume_30d, strict=True)) for s, p in members.groupby('symbol')}
    available = {p.stem for d in HOURLY for p in d.glob('*.parquet')}
    syms = sorted(set(membership) & available)
    trunc, _ = holdout.build_panel(syms, membership, liquidity, HOURLY, start=SEPT - pd.Timedelta(hours=B.WARM_HOURS), end=cut + pd.Timedelta(hours=1))
    tr = B.canonical(trunc[trunc.index >= SEPT])
    pre = mine[mine.timestamp <= cut].reset_index(drop=True)
    prefix_ok = bool(tr.equals(pre))
    uni = {}
    for d in ('2026-09-01', '2026-09-15', '2026-09-30'):
        day = pd.Timestamp(d, tz='UTC')
        m_d = holdout.universe_members(DAILY, day + pd.Timedelta(days=1))
        a = sorted(m_d[m_d.date == day].symbol)
        b = sorted(members[members.date == day].symbol)
        uni[d] = dict(members_with_data_to_day=len(a), members_with_data_to_month_end=len(b), equal=a == b)
    edge = pd.Timestamp('2026-09-30 23:00', tz='UTC')
    write('sep_right_edge_test.json', dict(last_score_hour=r['manifest']['last_timestamp'], edge_rows=int((ms.timestamp == edge).sum()),
                                           edge_rows_bitwise=bool(ms[ms.timestamp == edge].reset_index(drop=True).equals(auth_s[auth_s.timestamp == edge].reset_index(drop=True))),
                                           october_needed_to_score_september=False, pending_order_handled_downstream='FORWARD_STATE_2026-09 a_pending (57 rows at 2026-09-30 23:00)',
                                           causality_prefix_test=dict(cut=str(cut), rows_compared=int(len(pre)), bitwise=prefix_ok),
                                           universe_causality=uni, passed=bool(prefix_ok and all(v['equal'] for v in uni.values()) and (ms.timestamp == edge).any())))
    write('october_firewall.json', dict(instrumentation='sys.addaudithook (open, os.scandir, os.listdir, socket.*, urllib*) + pandas.read_parquet wrapper, active during the September build',
                                        events_during_build=fw.events, october_files_read=len(fw.october), october_paths=fw.october[:5], network_events=len(fw.network),
                                        october_metadata_queries=0 if not fw.october else len(fw.october), october_downloads=0,
                                        local_forward_dirs=sorted(p.name for p in (MAIN / 'data/raw/forward1').iterdir()),
                                        note='no code path in forward/monthly_scores references an October directory, archive listing or URL'))
    integ = json.loads((OUT / '_integration_synthetic.json').read_text())
    from forward.monthly_scores.builder import load_scores
    loaded = load_scores(r['dir'], r['manifest_sha256'])
    write('forward_runner_integration.json', dict(synthetic_end_to_end=integ, real_september_scores_loadable_by_runner=bool(set(loaded.columns) == {'symbol', PREDICTION, 'return_168h_rank'}
                                                  and str(loaded.index.dtype).startswith('datetime64') and loaded.index.tz is not None),
                                                  real_execution_run=False, reason='September decisions are already consumed and frozen (BOOTSTRAP-INGEST); no new economics in this phase',
                                                  stages_separate=True))
    (OUT / '_integration_synthetic.json').unlink()
    print('september: features', feat_bitwise, 'scores', s_bit, 'strength', strength_bitwise, 'p_mag', pmag_bitwise, 'prefix', prefix_ok, 'october', len(fw.october), 'net', len(fw.network))


if __name__ == '__main__':
    if sys.argv[1] != 'adjudicate':
        {'init': init, 'synthetic': synthetic, 'september': september}[sys.argv[1]]()


def adjudicate():
    """Section 12: classify the September score difference and prove (or refute) numerical equivalence independently."""
    import numpy as np
    import pandas as pd

    import forward.monthly_scores.builder as B
    from research.xsec import persistence, sizing
    from research.xsec.magnitude import PREDICTION
    SEPT = pd.Timestamp('2026-09-01', tz='UTC')
    ident, model = B.model_identity()
    ranked = ident['ordered_features']
    ap = pd.read_parquet(F1 / 'panel_2026-10-01.parquet')
    h1warm = pd.read_parquet(MAIN / 'data/processed/holdout1/warmup_features.parquet')
    h1 = pd.read_parquet(MAIN / 'data/processed/holdout1/features.parquet')
    anchored = pd.concat([h1warm, h1, ap[ap.index >= SEPT]]).sort_index()     # the exact matrix FORWARD-1 (history-anchored run) scored
    asc = B.score_rows(anchored, model, ranked)
    ds = pd.read_parquet(F1 / 'debug/strength.parquet')
    sa = sizing.persistent_strength(asc, PREDICTION).reindex(index=ds.index, columns=ds.columns)
    true_ref_ok = bool(((sa.to_numpy() == ds.to_numpy()) | (sa.isna().to_numpy() & ds.isna().to_numpy())).all())
    a = B.canonical(asc[asc.index >= SEPT][['symbol', PREDICTION, 'return_168h_rank']])[B.SCORE_COLUMNS]
    mine = pd.read_parquet(OUT / 'scores/2026-09/scores.parquet')
    keys = bool(len(a) == len(mine) and (a.timestamp.values == mine.timestamp.values).all() and (a.symbol.values == mine.symbol.values).all())
    d = mine[PREDICTION].to_numpy() - a[PREDICTION].to_numpy()
    idx = np.flatnonzero(d != 0)
    ulps = (np.abs(d[idx]) / np.spacing(np.abs(a[PREDICTION].to_numpy()[idx]))).tolist()
    ranks_equal = bool((mine.groupby('timestamp')[PREDICTION].rank().to_numpy() == a.groupby('timestamp')[PREDICTION].rank().to_numpy()).all())
    pre = asc[asc.index < SEPT][['symbol', PREDICTION, 'return_168h_rank']]
    joined = pd.concat([pre, mine.set_index('timestamp')]).sort_index(kind='stable')
    pm = persistence.long_form(persistence.persistent_score(persistence.wide_ranks(joined, PREDICTION)), 'p_mag').dropna(subset=['p_mag'])
    pm = pm[pm.timestamp >= SEPT]
    dp = pd.read_parquet(F1 / 'debug/persistent.parquet').reset_index()
    dp = dp[dp.timestamp >= SEPT]
    mm = pm.merge(dp[['timestamp', 'symbol', 'p_mag']], on=['timestamp', 'symbol'], suffixes=('_b', '_f'))
    pmag_ok = bool(len(mm) == len(dp) and (mm.p_mag_b.to_numpy() == mm.p_mag_f.to_numpy()).all())
    st = sizing.persistent_strength(joined, PREDICTION).loc[SEPT:]
    dss = ds.loc[SEPT:].reindex(columns=st.columns)
    neq = ~((st.to_numpy() == dss.to_numpy()) | (st.isna().to_numpy() & dss.isna().to_numpy()))
    X = pd.read_parquet(OUT / 'scores/2026-09/features.parquet')[ranked].to_numpy(dtype='float64')
    c = np.asarray(model['coefficients'], dtype='float64')
    perm = np.random.default_rng(0).permutation(len(X))
    s1 = X @ c
    s2 = np.empty_like(s1)
    s2[perm] = X[perm] @ c
    position_dependent = int((s1 != s2).sum())
    feat = json.loads((OUT / 'september_feature_reproduction.json').read_text())
    proofs = dict(keys_identical=keys, features_bitwise_identical=feat['bitwise_after_canonical_alignment'], model_identity_identical=ident['exact'],
                  within_hour_score_ordering_identical=ranks_equal, downstream_p_mag_bitwise_identical=pmag_ok)
    cls = 'FLOATING-POINT EXECUTION ORDER' if (all(proofs.values()) and position_dependent > 0) else 'UNRESOLVED'
    verdict = 'NUMERICALLY-ADJUDICATED PASS' if cls == 'FLOATING-POINT EXECUTION ORDER' else 'BLOCKED'
    write('september_score_adjudication.json', dict(
        true_authoritative_reference='scores of the history-anchored matrix FORWARD-1 actually scored (HOLDOUT-1 warm-up + HOLDOUT-1 features + September rows, sort_index)',
        true_reference_reproduces_forward1_persisted_strength_bitwise=true_ref_ok,
        rows_differing=int(len(idx)), of_rows=int(len(d)), max_abs_difference=float(np.abs(d).max()), ulps=ulps,
        differing_rows=[dict(timestamp=str(mine.timestamp.iloc[i]), symbol=mine.symbol.iloc[i], diff=float(d[i])) for i in idx],
        cause='the frozen inference arithmetic (BLAS matrix-vector product X @ coef) is row-position dependent at ULP level: permuting the rows of the September matrix changes '
              f'{position_dependent} of {len(X)} results; FORWARD-1 scored a Jan-Sep matrix, the builder a September-only matrix',
        classification=cls, proofs=proofs,
        downstream_magnitude_effect=dict(strength_cells_differing=int(neq.sum()), of_cells=int(neq.size), max_abs=float(np.nanmax(np.abs(np.nan_to_num(st.to_numpy()) - np.nan_to_num(dss.to_numpy())))),
                                         symbols=sorted(set(st.columns[np.where(neq)[1]]))),
        verdict=verdict,
        correction_of_september_score_reproduction_json='its cross-checks used a 96 h rolling start and the non-anchored panel as reference; both are corrected here (full-history rolling start; anchored reference)',
        implication='bitwise score identity across different matrix compositions is impossible with the frozen inference code; append-only freezing of SCORES_M makes it harmless going forward. '
                    'FUTURE PRODUCT VERSION RECOMMENDATION: a position-invariant per-row dot product (fixed accumulation order) - not applied to PRODUCT-DESIGN-0.',
        tie_break_exception_used=False))
    print('adjudication:', cls, verdict, proofs, 'strength cells', int(neq.sum()))


if __name__ == '__main__' and sys.argv[1] == 'adjudicate':
    adjudicate()
