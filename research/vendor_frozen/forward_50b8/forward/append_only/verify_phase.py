"""Independent verification + freeze for FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0.
   cd C:/Users/kamil/thesis && python <worktree>/forward/append_only/verify_phase.py {verify|finalize}"""
# ruff: noqa: E402, E501
import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
MAIN = Path('C:/Users/kamil/thesis')
sys.path = [str(MAIN)] + [p for p in sys.path if Path(p or '.').resolve() not in (WT.resolve(), HERE.resolve(), (WT / 'forward').resolve())] + [str(WT)]
import pandas as pd

OUT = WT / 'artifacts/forward_append_only_semantics_repair0'
PHASE = 'FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(n):
    return json.loads((OUT / n).read_text(encoding='utf-8'))


def write(name, value):
    p = OUT / name
    assert not (OUT / 'artifact_hashes.json').exists()
    with p.open('x', encoding='utf-8', newline='\n') as fh:
        fh.write(value if isinstance(value, str) else json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def defined_and_called(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    imports = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    return defs, imports


def verify():
    from forward.append_only.core import StateMismatch, frame_digest, load_state
    checks = []

    def check(n, name, fn):
        try:
            ok = bool(fn())
        except Exception as e:
            ok, name = False, f'{name} [exception {e!r}]'
        checks.append(dict(n=n, check=name, passed=ok))

    pb, fb = J('product_binding.json'), J('forward1_binding.json')
    pf = json.loads((WT / 'artifacts/product_design0/freeze.json').read_text())
    proto = json.loads((WT / 'artifacts/product_design0/protocol.json').read_text())
    rep = J('september_reproduction.json')
    term = J('september_terminal_state.json')
    syn = {k: J(f'synthetic_{k}_test.json') for k in ('future_append', 'multi_month', 'pending_order', 'trend_state')}
    s_sep_dir, s_sep_hash = WT / term['state']['state_dir'], term['state']['state_hash']
    s_aug = rep['bootstrap_state_2026_08']
    core = (HERE / 'core.py').read_text(encoding='utf-8')
    runner = (HERE / 'runner.py').read_text(encoding='utf-8')
    allsrc = '\n'.join(p.read_text(encoding='utf-8') for p in HERE.glob('*.py') if p.name != 'verify_phase.py')
    owner_t = datetime.fromisoformat(J('owner.json')['created_utc'])
    pinned = json.loads((MAIN / 'artifacts/final0/source_hashes.json').read_text())['artifacts']
    from research.scripts.freeze_final0 import SOURCES

    check(1, 'PRODUCT-DESIGN-0 exact', lambda: pf['contract'] == 'PRODUCT-DESIGN-0:c4f013eebbd2ea2e' and all(sha(WT / k) == v for k, v in pf['sha256'].items()) and pb['exact'])
    check(2, 'FORWARD-1 record exact (byte manifest unchanged)', lambda: all(sha(WT / k) == v for k, v in fb['files'].items()))
    check(3, 'September authoritative result unchanged', lambda: rep['september_product_total']['abs_diff'] == 0.0 and rep['september_product_total']['authoritative'] == fb['september_authoritative']['product_canonical_total']
          and rep['september_sleeveA_total']['append_only'] == fb['september_authoritative']['sleeve_A_total'] and rep['september_sleeveB_total']['append_only'] == fb['september_authoritative']['sleeve_B_total'])
    check(4, 'no strategy rule changed (FINAL-0 pinned sources unchanged; no frozen function redefined)', lambda: all(sha(MAIN / SOURCES[k]) == v for k, v in pinned.items())
          and not ({'legs', 'build_weights', 'size_legs', 'persistent_score', 'cross_sectional_rank', 'centred', 'blend_signal_weights', 'desired_portfolio'} & defined_and_called(HERE / 'core.py')[0]))
    check(5, 'no weight changed', lambda: load_state(s_sep_dir, s_sep_hash).meta['weights'] == {'w_A': proto['weights']['w_A'], 'w_B': proto['weights']['w_B']})
    check(6, 'no cost assumption changed (CommonEngine default 15 bps; TrendParams cost 15 bps)', lambda: __import__('research.xsec.tracking', fromlist=['x']).COST_ONE_WAY == 0.0015
          and 'cost_one_way' not in core.split('def engine_continue')[1].split('def ')[0] and __import__('forward.append_only.wt', fromlist=['x']).trend_module().TrendParams().cost == 0.0015)
    check(7, 'no signal changed (persistence/sizing/selection imported from frozen modules)', lambda: {'build_weights'} <= defined_and_called(HERE / 'core.py')[1] and 'from research.xsec import blend, persistence, sizing, slow' in core)
    check(8, 'no universe rule changed (trend continuation bitwise = frozen run_trend; Sleeve A universe from frozen panel/executable)', lambda: syn['trend_state']['monthly_continuation_bitwise_equals_frozen_run_trend']
          and rep['september_trend_bitwise_vs_run_trend'] and rep['trend_jan_aug_continuation_bitwise_vs_run_trend'])
    check(9, 'no stable-sort repair applied to the frozen product', lambda: sha(MAIN / 'research/xsec/economics.py') == pinned['economics_module']
          and 'legs' not in defined_and_called(HERE / 'core.py')[0] and J('defect_description.json')['treatment'].startswith('NOT patched'))
    check(10, 'prior states immutable (both frozen states reload with their hashes)', lambda: load_state(WT / s_aug['state_dir'], s_aug['state_hash']) is not None and load_state(s_sep_dir, s_sep_hash) is not None)
    check(11, 'append-only semantics enforced (exclusive-create segments and states)', lambda: "path.open('xb')" in core and 'mkdir(parents=True, exist_ok=False)' in core and syn['multi_month']['overwrite_of_existing_month_refused'])
    check(12, 'previous-state hash required and verified before new data', lambda: runner.index('load_state(prev_dir, prev_hash)') < runner.index('decide(') and syn['multi_month']['wrong_previous_hash_stops'])
    check(13, 'historical ledger overwrite impossible', lambda: syn['multi_month']['files_unchanged_after_refused_overwrite'] and syn['future_append']['month1_files_unchanged_after_month2'])
    check(14, 'month-end pending decisions persisted', lambda: term['state']['pending_rows'] > 0 and len(load_state(s_sep_dir, s_sep_hash).frames['a_pending']) == term['state']['pending_rows']
          and rep['aug31_2300_pending_execution']['bitwise'] and syn['pending_order']['passed'])
    check(15, 'synthetic append test PASS', lambda: syn['future_append']['passed'])
    check(16, 'synthetic 3-month test PASS', lambda: syn['multi_month']['passed'] and len(syn['multi_month']['state_hashes']) == 3)
    check(17, 'Sleeve A state persistence PASS (Jan-Aug engine + September continuation bitwise)', lambda: rep['jan_aug_engine_bitwise_vs_authoritative'] and all(rep['september_sleeveA_ledger_bitwise'].values()))
    check(18, 'Sleeve B state persistence PASS', lambda: syn['trend_state']['passed'] and rep['september_trend_bitwise_vs_run_trend'])
    check(19, 'September reproduction PASS', lambda: rep['passed'])
    check(20, 'no October data read', lambda: '2026-10/' not in allsrc and "forward1/2026-10" not in allsrc and all('2026-09' in str(p) for p in (MAIN / 'data/raw/forward1').iterdir()))
    check(21, 'no new forward data downloaded (no network code; only the 2026-09 manifest exists)', lambda: not any(w in allsrc for w in ('requests', 'session(', 'urlopen', 'binance.vision/data'))
          and sorted(p.name for p in (WT / 'artifacts/forward1').glob('download_manifest_*.json')) == ['download_manifest_2026-09.json'])
    check(22, 'no H1/H2 execution', lambda: not any(w in allsrc.lower() for w in ('horizon-aligned', 'beta-neutral', 'h1 ', 'h2 ')))
    check(23, 'no new alpha hypothesis (no new scoring or selection function)', lambda: not ({'score', 'signal', 'alpha'} & defined_and_called(HERE / 'core.py')[0]))
    check(24, 'no commits; HEAD unchanged; nothing staged', lambda: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WT, text=True).strip() == J('owner.json')['git_HEAD']
          and subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=WT).returncode == 0)
    # extras
    check(25, 'state chain link: S_2026-09.previous_state_hash == S_2026-08 hash', lambda: load_state(s_sep_dir, s_sep_hash).meta['previous_state_hash'] == s_aug['state_hash'])
    check(26, 'segment digests recomputed from files equal the state record', lambda: all(frame_digest(pd.read_parquet(WT / 'artifacts/forward_append_only_semantics_repair0/forward_state/segments' / f'{k}_2026-09.parquet')) == v
                                                                                       for k, v in term['state']['segments'].items()))
    check(27, 'tampered terminal state STOPs', lambda: _tamper(s_sep_dir, s_sep_hash, StateMismatch, load_state))
    check(28, 'forward look dates and risk halt unchanged', lambda: proto['looks'] == ['2027-03-01', '2027-09-01', '2028-03-01', '2028-09-01'] and load_state(s_sep_dir, s_sep_hash).meta['risk_halt_level'] == proto['risk_halt_additive_drawdown'])
    check(29, 'synthetic: the retired batch path rewrites history, append-only does not', lambda: syn['future_append']['batch_defect_demonstrated']['january_rows_changed_by_appending_february'] > 0
          and syn['future_append']['batch_defect_demonstrated']['membership_changes_only_tied_names'] and syn['future_append']['month1_files_unchanged_after_month2'])
    check(30, 'September bootstrap is deterministic (independent re-execution: identical frame digests and meta; code map differs only by verify_phase.py, added after the freeze)',
          lambda: _rerun_equivalent(s_sep_dir, s_sep_hash, load_state))
    check(31, 'frozen trend module not modified during this phase', lambda: datetime.fromtimestamp((WT / 'research/carry/trend.py').stat().st_mtime, UTC) < owner_t)
    check(32, 'runner refuses an unauthorized new month before reading data', lambda: _refuses_october())
    passed = sum(c['passed'] for c in checks)
    run1 = J('verification_run1.json') if (OUT / 'verification_run1.json').exists() else None
    write('verification.json', dict(created_utc=datetime.now(UTC).isoformat(), checks=checks, passed=passed, total=len(checks), pass_=passed == len(checks),
                                    run_history=dict(run1=f"{run1['passed']}/{run1['total']}" if run1 else None, run1_failure='check 30 compared a full state hash that binds the code map; '
                                                     'verify_phase.py was added after the September state was frozen, so a re-execution necessarily carries a different code map. Repaired to compare frames + meta excluding the code map, and to require that the code difference is exactly verify_phase.py.')))
    for c in checks:
        if not c['passed']:
            print('FAIL', c)
    print(f'{passed}/{len(checks)}')


def _tamper(d, h, exc, load_state):
    import shutil
    t = Path(tempfile.mkdtemp(prefix='ao_tamper_')) / 's'
    shutil.copytree(d, t)
    f = pd.read_parquet(t / 'b_weights.parquet')
    f.loc[f.index[0], 'w'] = f.loc[f.index[0], 'w'] + 1e-15
    f.to_parquet(t / 'b_weights.parquet')
    try:
        load_state(t, h)
        return False
    except exc:
        return True


def _rerun_equivalent(d, h, load_state):
    import forward.append_only.september as SEP
    proto = json.loads((WT / 'artifacts/product_design0/protocol.json').read_text())
    tmp = Path(tempfile.mkdtemp(prefix='ao_rerun_'))
    rep, st_new = SEP.main(tmp, dict(weights=dict(w_A=proto['weights']['w_A'], w_B=proto['weights']['w_B']), risk_halt_additive_drawdown=proto['risk_halt_additive_drawdown']))
    st_old = load_state(d, h)
    meta_old = json.loads((Path(d) / 'state.json').read_text())
    meta_new = json.loads((tmp / 'states' / '2026-09' / 'state.json').read_text())
    skip = {'code_sha256', 'state_hash', 'previous_state_hash'}
    same_meta = {k: v for k, v in meta_old.items() if k not in skip} == {k: v for k, v in meta_new.items() if k not in skip}
    code_diff = {k for k in set(meta_old['code_sha256']) | set(meta_new['code_sha256']) if meta_old['code_sha256'].get(k) != meta_new['code_sha256'].get(k)}
    boot_old = json.loads((WT / 'artifacts/forward_append_only_semantics_repair0/forward_state/states/2026-08/state.json').read_text())
    boot_new = json.loads((tmp / 'states' / '2026-08' / 'state.json').read_text())
    return bool(same_meta and st_old.digests() == meta_new['frame_digests'] and code_diff == {'verify_phase.py'}
                and boot_old['frame_digests'] == boot_new['frame_digests'] and boot_old['state_hash'] == boot_new['state_hash'])


def _rerun_hash():
    import forward.append_only.september as SEP
    proto = json.loads((WT / 'artifacts/product_design0/protocol.json').read_text())
    rep, _ = SEP.main(Path(tempfile.mkdtemp(prefix='ao_rerun_')), dict(weights=dict(w_A=proto['weights']['w_A'], w_B=proto['weights']['w_B']),
                                                                       risk_halt_additive_drawdown=proto['risk_halt_additive_drawdown']))
    return rep['september_terminal_state']['state_hash']


def _refuses_october():
    from forward.append_only.runner import Refused, run_month
    term = J('september_terminal_state.json')
    try:   # every data argument is None: a refusal must happen before any of them is touched
        run_month(WT / term['state']['state_dir'], term['state']['state_hash'], '2026-10', scored_new=None, market=None, events=None, price_frame_fn=None, daily=None,
                  trend_params=None, budget=None, out_root=Path(tempfile.mkdtemp(prefix='ao_refuse_')))
        return False
    except Refused:
        return True


def finalize():
    v = J('verification.json')
    assert v['pass_'], 'STOP: verification not passing'
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    code = sorted(HERE.glob('*.py'))
    payload = dict(phase=PHASE, status='VALID', artifacts={p.relative_to(OUT).as_posix(): sha(p) for p in files}, code={p.relative_to(WT).as_posix(): sha(p) for p in code})
    contract = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write('repair_freeze.json', dict(phase=PHASE, status='VALID', contract=f'{PHASE}:{contract}', canonical_payload=payload, verification=f"{v['passed']}/{v['total']}",
                                     frozen_utc=datetime.now(UTC).isoformat()))
    files = sorted((p for p in OUT.rglob('*') if p.is_file()), key=lambda p: p.stat().st_mtime_ns)
    write('provenance_order.json', dict(order=[dict(n=i, file=p.relative_to(OUT).as_posix(), sha256=sha(p)) for i, p in enumerate(files)]))
    rep, term, fb = J('september_reproduction.json'), J('september_terminal_state.json'), J('forward1_binding.json')
    rows = [(PHASE, '**VALID**'), ('CONTRACT', f'{PHASE}:{contract}'), ('VERIFICATION', f"{v['passed']}/{v['total']}"),
            ('CLASSIFICATION', 'INFRASTRUCTURE / REPRODUCIBILITY REPAIR'), ('SCIENTIFIC PRODUCT', 'UNCHANGED'), ('PRODUCT-DESIGN-0', 'PRODUCT-DESIGN-0:c4f013eebbd2ea2e (exact)'),
            ('KNOWN TIE-BREAK DEFECT', 'PRESERVED / DOCUMENTED (not patched; neutralized by never recomputing history; stable (score, symbol) tie-break recommended for a future product version only)'),
            ('APPEND-ONLY FORWARD SEMANTICS', 'ENFORCED'),
            ('SEPTEMBER AUTHORITATIVE RESULT', f"UNCHANGED (product {fb['september_authoritative']['product_canonical_total']:+.6f}, A {fb['september_authoritative']['sleeve_A_total']:+.6f}, B {fb['september_authoritative']['sleeve_B_total']:+.6f}, halt NO)"),
            ('SEPTEMBER REPRODUCTION', 'bitwise: Sleeve A ledger 720/720 hours all columns, Aug-31 23:00 pending execution, trend; product total diff 0.0'),
            ('SEPTEMBER TERMINAL STATE', 'FROZEN'), ('SEPTEMBER STATE HASH', term['state']['state_hash']),
            ('BOOTSTRAP STATE 2026-08 HASH', rep['bootstrap_state_2026_08']['state_hash']),
            ('HISTORICAL LEDGER IMMUTABILITY', 'PASS'), ('MONTH-END PENDING ORDERS', f"SUPPORTED ({term['state']['pending_rows']} pending rows frozen at 2026-09-30 23:00)"),
            ('MULTI-MONTH SYNTHETIC APPEND TEST', 'PASS'), ('OCTOBER DATA', 'NOT ACCESSED'), ('NEW SCIENTIFIC RESULT', 'NONE'), ('NEW STRATEGY', 'NONE'),
            ('H1/H2', 'NOT STARTED'), ('COMMITS', 'NONE'),
            ('NEXT', 'October forward update only after human authorization (runner LIVE mode from FORWARD_STATE_2026-09), or a separately authorized new research programme')]
    lines = [f'# {PHASE}', '', '| Field | Value |', '|---|---|'] + [f'| {k} | {x} |' for k, x in rows] + ['',
             'Finding recorded during the repair: besides quantile tie-breaking, frozen size_legs sums positive strengths in input-row order, so the batch path can also '
             'differ at ULP level when row order changes. Both are row-order effects, not look-ahead; append-only execution freezes realized values and removes the '
             'possibility that a later append rewrites them.', '',
             'Disclosure: FORWARD-1 had no frozen manifest of its own; forward1_binding.json records the first byte-level manifest of that record as found on disk.', '', 'STOP.']
    write('final_report.md', '\n'.join(lines) + '\n')
    mf = {p.relative_to(WT).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file()}
    mf.update({p.relative_to(WT).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size) for p in code})
    write('artifact_hashes.json', dict(phase=PHASE, status='VALID', files=mf, excludes_only_itself=True, contract=f'{PHASE}:{contract}', commits='NONE'))
    print(f'{PHASE}:{contract}')


if __name__ == '__main__':
    {'verify': verify, 'finalize': finalize}[sys.argv[1]]()
