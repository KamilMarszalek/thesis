"""TCN_L24_FINAL_2026 adapter, stage P: 22-channel source rows, scheduled origins, exact repaired 24-slot windows, supervision.

Pipeline = prepare_tcn_inputs.py (replication) + historical_inputs.py (causal sequence repair), unchanged semantics:
  base 13 = stored xsec1 panel features (2022..2025) and, for 2026, the frozen holdout.build_panel features already produced by
           HOLDOUT-1 (Jan-Aug), FORWARD-1 (Sep) and SCORES_2026-10 (Oct);
  regime 9 = exact row u-48h from the bit-verified extended regime file (no fill);
  windows = verified sequences.build_windows (sha 06ae2670…); input_ready = VALID & >=20 per timestamp.
Gate G1: for every origin of the replication (2019-07..2025-06) that falls in this adapter's span, input_ready flags and the full
         24x22 float32 tensors must equal the replication's own arrays BIT FOR BIT.
"""
# ruff: noqa: E501
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = Path('C:/Users/kamil/thesis')
sys.path.insert(0, str(MAIN))
from research.xsec import holdout  # noqa: E402

OUT = MAIN / 'artifacts/tcn_l24_final_2026_equity1'
DATA = MAIN / 'data/processed/tcn_l24_final'
WT = Path('C:/Users/kamil/.codex/worktrees/50b8/thesis')
REPL = Path('C:/Users/kamil/.codex/visualizations/2026/10/20/01a15b5d-ce29-7d10-ad04-48aa7d145c3c/XSEC-TCN-L24-CONTROL-COMPLETION-AND-FROZEN-REPLICATION-1/artifacts/xsec_tcn_l24_control_completion_replication1')
REPAIR = Path('C:/Users/kamil/.codex/worktrees/xsec-tcn-l24-causal-sequence-repair1/thesis')
SEQ = REPAIR / 'research/xsec_tcn_l24_causal_sequence_repair1/sequences.py'
FEATURES = json.loads((REPAIR / 'artifacts/xsec_tcn_l24_causal_sequence_repair1/repair_contract.json').read_text())['features']
BASE, MACRO = FEATURES[:13], FEATURES[13:]
SPAN0 = pd.Timestamp('2023-01-01', tz='UTC')           # first training origin of the final window
SRC0 = SPAN0 - pd.Timedelta(hours=23)                   # earliest slot any origin can reference
END = pd.Timestamp('2026-11-01', tz='UTC')
TRAIN_END = pd.Timestamp('2025-12-28 23:00', tz='UTC')  # = 2026-01-01 - 73 h purge (window pattern)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_seq():
    assert sha(SEQ) == '06ae267002363660428e8d09379ffdced8eab2e549e3c98b3d1226e322602ee1'
    spec = importlib.util.spec_from_file_location('verified_sequences', SEQ)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def base_rows():
    parts = []
    for y in (2022, 2023, 2024, 2025):
        f = pd.read_parquet(MAIN / f'data/processed/xsec1/xsec1-{y}.parquet', columns=['symbol', *BASE]).reset_index()
        parts.append(f[(f.timestamp >= SRC0) & (f.timestamp < pd.Timestamp('2026-01-01', tz='UTC'))])
    h1 = pd.read_parquet(MAIN / 'data/processed/holdout1/features.parquet', columns=['symbol', *BASE]).reset_index()
    sep = pd.read_parquet(WT / 'artifacts/forward1/panel_2026-10-01.parquet', columns=['symbol', *BASE]).reset_index()
    sep = sep[(sep.timestamp >= pd.Timestamp('2026-09-01', tz='UTC')) & (sep.timestamp < pd.Timestamp('2026-10-01', tz='UTC'))]
    oc = pd.read_parquet(WT / 'artifacts/forward_monthly_score_builder0/scores/2026-10/features.parquet', columns=['timestamp', 'symbol', *BASE])
    srcs = {'xsec1_2022_2025': sum(len(p) for p in parts), 'holdout1_features_jan_aug': len(h1), 'forward1_panel_sep': len(sep), 'scores_2026_10_features_oct': len(oc)}
    s = pd.concat(parts + [h1, sep, oc], ignore_index=True)
    s['timestamp'] = pd.to_datetime(s.timestamp, utc=True).dt.as_unit('ns')
    assert not s.duplicated(['timestamp', 'symbol']).any()
    assert s.timestamp.max() < END
    return s.sort_values(['timestamp', 'symbol'], kind='mergesort').reset_index(drop=True), srcs


def members():
    a = pd.read_parquet(MAIN / 'artifacts/xsec1/universe_members.parquet', columns=['date', 'symbol'])
    daily = [MAIN / 'data/raw/xsec0/spot_1d', MAIN / 'data/raw/holdout1/spot_1d', MAIN / 'data/raw/forward1/2026-09/spot_1d', MAIN / 'data/raw/forward1/2026-10/spot_1d']
    b = holdout.universe_members(daily, END)[['date', 'symbol']]
    a26 = b[b.date >= pd.Timestamp('2026-01-01', tz='UTC')]
    ov = (pd.Timestamp('2023-01-01', tz='UTC'), pd.Timestamp('2026-01-01', tz='UTC'))
    x = a[(a.date >= ov[0]) & (a.date < ov[1])].sort_values(['date', 'symbol']).reset_index(drop=True)
    y = b[(b.date >= ov[0]) & (b.date < ov[1])].sort_values(['date', 'symbol']).reset_index(drop=True)
    eq = bool(len(x) == len(y) and (x.date.values == y.date.values).all() and (x.symbol.values == y.symbol.values).all())
    m = pd.concat([a[(a.date >= SPAN0.floor('D')) & (a.date < pd.Timestamp('2026-01-01', tz='UTC'))], a26], ignore_index=True)
    return m, dict(xsec1_artifact_vs_holdout_rule_2023_2025_equal=eq, rows_2023_2025=len(x), rows_2026=len(a26))


def main():
    seq = load_seq()
    rep = {}
    src, rep['base_sources'] = base_rows()
    regime = pd.read_parquet(DATA / 'market_regime_features_2020_2026.parquet')
    rep['regime_sha256'] = sha(DATA / 'market_regime_features_2020_2026.parquet')
    keys = pd.DataFrame({'timestamp': pd.DatetimeIndex(src.timestamp) - pd.Timedelta(hours=48)})
    lag = keys.merge(regime[['timestamp', *MACRO]], on='timestamp', how='left', sort=False, validate='many_to_one')[MACRO]
    for c in MACRO:
        src[c] = lag[c].to_numpy(dtype=np.float32)
    src['available_at'] = src.timestamp + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    src['source_valid'] = np.isfinite(src[FEATURES].to_numpy(dtype=np.float32)).all(axis=1)
    mem, rep['members'] = members()
    mem = mem.assign(date=pd.to_datetime(mem.date, utc=True).dt.as_unit('ns'))  # members artifact is datetime64[us]
    stamps = np.repeat(mem.date.astype('int64').to_numpy(), 24) + np.tile(np.arange(24, dtype=np.int64) * 3_600_000_000_000, len(mem))
    origins = pd.DataFrame({'timestamp': pd.to_datetime(stamps, utc=True), 'symbol': np.repeat(mem.symbol.to_numpy(), 24)})
    origins = origins[(origins.timestamp >= SPAN0) & (origins.timestamp < END)].sort_values(['timestamp', 'symbol']).reset_index(drop=True)
    values = np.ascontiguousarray(src[FEATURES].to_numpy(dtype='<f4'))
    idx = np.full((len(origins), 24), -1, dtype=np.int64)
    reasons = np.full(len(origins), 'UNVISITED', dtype='U40')
    by = src.groupby('symbol', sort=False).indices
    for sym, oi in origins.groupby('symbol', sort=False).indices.items():
        si = np.asarray(by.get(sym, []), dtype=np.int64)
        plan = seq.build_windows(src.iloc[si], origins.iloc[oi], FEATURES)
        good = plan.eligible
        idx[np.asarray(oi)[good]] = si[plan.indices[good]]
        reasons[oi] = plan.reasons
    assert not (reasons == 'UNVISITED').any()
    origins['temporal_reason'] = reasons
    origins['lag48_temporal_eligible'] = reasons == 'VALID'
    origins['input_ready'] = origins.lag48_temporal_eligible & (origins.groupby('timestamp').lag48_temporal_eligible.transform('sum') >= 20)
    # supervision (training span only; 2026 origins never see labels)
    lab = pd.read_parquet(DATA / 'label_rows_2019_2025.parquet', columns=['timestamp', 'symbol', 'feature_valid', 'exec_train_valid', 'exec_train_raw'])
    lab = lab[lab.timestamp >= SPAN0]
    rows = origins.merge(lab, on=['timestamp', 'symbol'], how='left', validate='one_to_one', sort=False)
    assert rows[['timestamp', 'symbol']].equals(origins[['timestamp', 'symbol']])
    for c in ['feature_valid', 'exec_train_valid']:
        rows[c] = rows[c].fillna(False).astype(bool)
    rows['origin_index'] = np.arange(len(rows), dtype=np.int64)
    assert not rows.loc[rows.timestamp >= pd.Timestamp('2026-01-01', tz='UTC'), 'exec_train_valid'].any()
    # training mask (prepare_tcn_inputs, window 6)
    m = (rows.timestamp >= SPAN0) & (rows.timestamp < TRAIN_END) & rows.input_ready & rows.feature_valid & rows.exec_train_valid & np.isfinite(rows.exec_train_raw)
    m &= m.groupby(rows.timestamp).transform('sum') >= 20
    train_idx = np.flatnonzero(m.to_numpy())
    _tmax = rows.timestamp.iloc[train_idx].max(); print("TRAIN MAX", _tmax, rows.timestamp.dtype, len(train_idx), flush=True)
    assert _tmax + pd.Timedelta(hours=72) < pd.Timestamp("2026-01-01", tz="UTC")
    infer = (rows.timestamp >= TRAIN_END) & rows.input_ready
    infer_idx = np.flatnonzero(infer.to_numpy())
    # winsor support (design0 rule: label rows in window, feature_valid & exec_train_valid, >=20 per timestamp)
    labw = pd.read_parquet(DATA / 'label_rows_2019_2025.parquet', columns=['timestamp', 'symbol', 'feature_valid', 'exec_train_valid', 'exec_train_raw'])
    sys.path.insert(0, str(MAIN))
    from research.xsec import magnitude

    def wbounds(a, b):
        f = labw[(labw.timestamp >= a) & (labw.timestamp < b)]
        k = f.feature_valid & f.exec_train_valid
        k &= k.groupby(f.timestamp).transform('sum') >= 20
        return magnitude.winsor_bounds(f.loc[k, 'exec_train_raw'].to_numpy()), int(k.sum())
    b5, n5 = wbounds(pd.Timestamp('2022-01-01', tz='UTC'), pd.Timestamp('2024-12-28 23:00', tz='UTC'))
    rec5 = json.loads((MAIN / 'artifacts/xsec_execution_aware_target_design0/execution_winsor_contract.json').read_text())['windows'][5]
    rep['winsor_rule_check_w5'] = dict(recomputed=b5, recorded=rec5['bounds'], rows=[n5, rec5['rows']], exact=bool(list(b5) == rec5['bounds'] and n5 == rec5['rows']))
    b6, n6 = wbounds(SPAN0, TRAIN_END)
    rep['winsor_w6'] = dict(bounds=list(b6), rows=n6)
    # ---- gate G1: reproduce replication inputs bit for bit on the overlapping span
    rv = np.load(REPL / 'tcn_source_values.npy', mmap_mode='r')
    ri = np.load(REPL / 'tcn_window_indices.npy', mmap_mode='r')
    rr = pd.read_parquet(REPL / 'tcn_eligibility_and_supervision.parquet', columns=['timestamp', 'symbol', 'input_ready', 'lag48_temporal_eligible'])
    rr['ri'] = np.arange(len(rr))
    ov = rr[(rr.timestamp >= SPAN0) & (rr.timestamp < pd.Timestamp('2025-07-01', tz='UTC'))]
    j = ov.merge(rows[['timestamp', 'symbol', 'input_ready', 'lag48_temporal_eligible', 'origin_index']], on=['timestamp', 'symbol'], how='outer', suffixes=('_r', '_n'), indicator=True)
    j_ov = j[(j.timestamp < pd.Timestamp('2025-07-01', tz='UTC'))]
    g = dict(overlap_keys=j_ov._merge.value_counts().to_dict())
    both = j_ov[j_ov._merge == 'both']
    g['temporal_eligible_equal'] = bool((both.lag48_temporal_eligible_r.astype(bool) == both.lag48_temporal_eligible_n.astype(bool)).all())
    g['input_ready_equal'] = bool((both.input_ready_r.astype(bool) == both.input_ready_n.astype(bool)).all())
    ok = both[both.input_ready_n.astype(bool)]
    mism = 0
    for s0 in range(0, len(ok), 200_000):
        chunk = ok.iloc[s0:s0 + 200_000]
        a = np.asarray(rv[np.asarray(ri[chunk.ri.to_numpy().astype(np.int64)])])
        bb = values[idx[chunk.origin_index.to_numpy().astype(np.int64)]]
        mism += int((a.view(np.uint32) != bb.view(np.uint32)).any(axis=(1, 2)).sum())
    g['tensors_compared'] = int(len(ok))
    g['tensor_mismatches'] = mism
    g['passed'] = bool(set(g['overlap_keys']) == {'both'} and g['temporal_eligible_equal'] and g['input_ready_equal'] and mism == 0)
    rep['gate_G1_replication_inputs_bitwise'] = g
    # persist
    DATA.mkdir(parents=True, exist_ok=True)
    np.save(DATA / 'final_source_values.npy', values, allow_pickle=False)
    np.save(DATA / 'final_window_indices.npy', idx.astype('<i4'), allow_pickle=False)
    rows.to_parquet(DATA / 'final_rows.parquet', index=False)
    np.save(DATA / 'final_train_idx.npy', train_idx.astype('<i8'), allow_pickle=False)
    np.save(DATA / 'final_infer_idx.npy', infer_idx.astype('<i8'), allow_pickle=False)
    src[['timestamp', 'symbol', 'source_valid']].to_parquet(DATA / 'final_source_keys.parquet', index=False)
    rep['files'] = {p.name: sha(p) for p in sorted(DATA.glob('final_*'))}
    rep['counts'] = dict(source_rows=len(src), origins=len(rows), input_ready=int(rows.input_ready.sum()), train_rows=len(train_idx),
                         train_timestamps=int(rows.timestamp.iloc[train_idx].nunique()), train_first=str(rows.timestamp.iloc[train_idx].min()), train_last=str(rows.timestamp.iloc[train_idx].max()),
                         infer_rows=len(infer_idx), infer_first=str(rows.timestamp.iloc[infer_idx].min()), infer_last=str(rows.timestamp.iloc[infer_idx].max()))
    o26 = rows[rows.timestamp >= pd.Timestamp('2026-01-01', tz='UTC')]
    rep['coverage_2026'] = dict(scheduled_member_origins=len(o26), temporal_eligible=int(o26.lag48_temporal_eligible.sum()), input_ready=int(o26.input_ready.sum()),
                                reasons=o26.temporal_reason.value_counts().astype(int).to_dict(), hours_with_input_ready=int(o26[o26.input_ready].timestamp.nunique()),
                                calendar_hours=int((END - pd.Timestamp('2026-01-01', tz='UTC')) / pd.Timedelta(hours=1)),
                                by_month=o26.assign(m=o26.timestamp.dt.strftime('%Y-%m')).groupby('m').agg(scheduled=('input_ready', 'size'), ready=('input_ready', 'sum')).astype(int).to_dict('index'))
    (OUT / '_work/prepare.json').write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != 'files'}, indent=1, default=str))


if __name__ == '__main__':
    main()
