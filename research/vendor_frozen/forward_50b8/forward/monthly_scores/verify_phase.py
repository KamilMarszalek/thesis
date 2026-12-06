"""Independent verification + freeze for FORWARD-MONTHLY-SCORE-BUILDER-0.
   cd C:/Users/kamil/thesis && python <worktree>/forward/monthly_scores/verify_phase.py {verify|finalize}"""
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

OUT = WT / 'artifacts/forward_monthly_score_builder0'
PHASE = 'FORWARD-MONTHLY-SCORE-BUILDER-0'
REPAIR = WT / 'artifacts/forward_append_only_semantics_repair0'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(n):
    return json.loads((OUT / n).read_text(encoding='utf-8'))


def write(name, value):
    assert not (OUT / 'artifact_hashes.json').exists()
    with (OUT / name).open('x', encoding='utf-8', newline='\n') as fh:
        fh.write(value if isinstance(value, str) else json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def calls(path):
    t = ast.parse(Path(path).read_text(encoding='utf-8'))
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else '')
    return out


def verify():
    from forward.append_only.core import load_state
    import forward.monthly_scores.builder as B
    checks = []

    def check(n, name, fn):
        try:
            ok = bool(fn())
        except Exception as e:
            ok, name = False, f'{name} [exception {e!r}]'
        checks.append(dict(n=n, check=name, passed=ok))

    builder_src = (HERE / 'builder.py').read_text(encoding='utf-8')
    allsrc = '\n'.join(p.read_text(encoding='utf-8') for p in HERE.glob('*.py') if p.name != 'verify_phase.py')
    feat, score, adj = J('september_feature_reproduction.json'), J('september_score_reproduction.json'), J('september_score_adjudication.json')
    man = json.loads((OUT / 'scores/2026-09/score_manifest.json').read_text())
    fw = J('october_firewall.json')
    syn = {k: J(f'synthetic_{k}.json') for k in ('append_invariance', 'symbol_append_test', 'row_order_test', 'history_tail_test')}
    ident, model = B.model_identity()
    pinned = json.loads((MAIN / 'artifacts/final0/source_hashes.json').read_text())['artifacts']
    from research.scripts.freeze_final0 import SOURCES

    check(1, 'PRODUCT-DESIGN-0 exact', lambda: J('product_binding.json')['exact'] and all(sha(WT / k) == v for k, v in json.loads((WT / 'artifacts/product_design0/freeze.json').read_text())['sha256'].items()))
    check(2, 'append-only repair exact', lambda: J('append_only_repair_binding.json')['exact'] and all(sha(REPAIR / k) == v for k, v in json.loads((REPAIR / 'repair_freeze.json').read_text())['canonical_payload']['artifacts'].items()))
    check(3, 'August state exact', lambda: load_state(REPAIR / 'forward_state/states/2026-08', '26f500e9cab0b816e4a3b89463f38ab76b77afb0fc22c27e0465eedb99480af7') is not None)
    check(4, 'September state exact', lambda: load_state(REPAIR / 'forward_state/states/2026-09', '99c670d72d6010f0a50ecaf84d4f58729cdbfbdd68157712a0e281e4c683516e') is not None)
    check(5, 'frozen model exact (coefficient + feature hashes recomputed)', lambda: ident['exact'] and man['model_file_sha256'] == sha(MAIN / 'artifacts/final0/final_model.json'))
    check(6, 'feature list exact (ordered, = FINAL-0 order)', lambda: J('feature_binding.json')['equals_final0_order'] and man['ordered_feature_list_sha256'] == ident['ordered_feature_list_sha256'])
    check(7, 'scaler exact (none exists; rank normalisation inside the frozen panel)', lambda: man['scaler'].startswith('NONE'))
    check(8, 'no model refit', lambda: not ({'fit', 'Ridge'} & calls(HERE / 'builder.py')) and 'sklearn' not in allsrc)
    check(9, 'no feature change (frozen holdout.build_panel; FINAL-0 pinned feature/panel/deployment sources unchanged)', lambda: all(sha(MAIN / SOURCES[k]) == pinned[k] for k in ('features_module', 'panel_module', 'deployment_module', 'universe_module'))
          and 'build_panel' in calls(HERE / 'builder.py'))
    check(10, 'no universe change (frozen universe_members; development digest reproduced)', lambda: man['universe']['development_digest_reproduces'] and 'universe_members' in calls(HERE / 'builder.py'))
    check(11, 'causal timestamp semantics (prefix-truncated build bitwise; universe causal on sample days)', lambda: J('sep_right_edge_test.json')['causality_prefix_test']['bitwise']
          and all(v['equal'] for v in J('sep_right_edge_test.json')['universe_causality'].values()))
    check(12, 'canonical (timestamp, symbol) alignment', lambda: "sort_values(['timestamp', 'symbol'], kind='stable')" in builder_src and feat['keys_exact'] and score['keys_exact'])
    check(13, 'September feature keys exact', lambda: feat['keys_exact'] and feat['rows'][0] == feat['rows'][1])
    check(14, 'September features bitwise exact', lambda: feat['bitwise_after_canonical_alignment'] and feat['columns_and_order_exact'])
    check(15, 'September scores: bitwise or section-12 adjudicated (FLOATING-POINT EXECUTION ORDER with all five proofs)', lambda: score['bitwise_after_canonical_alignment']
          or (adj['classification'] == 'FLOATING-POINT EXECUTION ORDER' and all(adj['proofs'].values()) and adj['verdict'] == 'NUMERICALLY-ADJUDICATED PASS'))
    check(16, 'September model identity exact', lambda: score['model_identity_exact'])
    check(17, 'no tie-break exception applied to the score mismatch', lambda: adj['tie_break_exception_used'] is False and 'NO tolerance' in score['invariant'])
    check(18, 'month-boundary test PASS', lambda: J('aug_sep_boundary_test.json')['continuous_after_boundary'] and J('aug_sep_boundary_test.json')['duplicate_keys'] == 0 and not J('aug_sep_boundary_test.json')['hourly_gaps_in_september'])
    check(19, 'right-edge test PASS', lambda: J('sep_right_edge_test.json')['edge_rows'] > 0 and not J('sep_right_edge_test.json')['october_needed_to_score_september'])
    check(20, 'synthetic append invariance PASS', lambda: syn['append_invariance']['passed'])
    check(21, 'symbol-append invariance PASS', lambda: syn['symbol_append_test']['passed'])
    check(22, 'row-order invariance PASS', lambda: syn['row_order_test']['passed'])
    check(23, 'history-tail equivalence PASS', lambda: syn['history_tail_test']['passed'])
    check(24, 'immutable monthly score artifacts (hashes reproduce)', lambda: sha(OUT / 'scores/2026-09/scores.parquet') == man['score_file_sha256'] and sha(OUT / 'scores/2026-09/features.parquet') == man['feature_file_sha256']
          and B.load_scores(OUT / 'scores/2026-09', sha(OUT / 'scores/2026-09/score_manifest.json')) is not None)
    check(25, 'overwrite impossible (exclusive create; re-build of 2026-09 refused)', lambda: _overwrite_refused(B))
    check(26, 'score / execution stages separate', lambda: 'run_month' not in calls(HERE / 'builder.py') and J('forward_runner_integration.json')['stages_separate'])
    check(27, 'human authorization required for a pristine month (refused before any raw path is touched)', lambda: _october_refused(B))
    check(28, 'no economic recomputation (no ledger / PnL / Sharpe in builder or phase)', lambda: not ({'run_month', 'CommonEngine', 'TrackedBook'} & (calls(HERE / 'builder.py') | calls(HERE / 'phase.py')))
          and J('forward_runner_integration.json')['real_execution_run'] is False)
    check(29, 'no October read', lambda: fw['october_files_read'] == 0 and fw['local_forward_dirs'] == ['2026-09'])
    check(30, 'no October metadata query', lambda: fw['october_metadata_queries'] == 0 and '2026-10/' not in allsrc and 'data.binance.vision' not in allsrc)
    check(31, 'no October download / network', lambda: fw['network_events'] == 0 and fw['october_downloads'] == 0 and not any(w in allsrc for w in ('requests', 'urlopen', 'session(')))
    check(32, 'H1/H2 not started', lambda: not any(w in allsrc.lower() for w in ('horizon-aligned', 'beta-neutral')))
    check(33, 'no new strategy', lambda: not ({'decide', 'execute_rows', 'build_weights', 'size_legs'} & calls(HERE / 'builder.py')))
    check(34, 'no commits; HEAD unchanged; nothing staged', lambda: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WT, text=True).strip() == J('owner.json')['git_HEAD']
          and subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=WT).returncode == 0)
    # extras
    check(35, 'true authoritative reference reproduces FORWARD-1 persisted strength bitwise', lambda: adj['true_reference_reproduces_forward1_persisted_strength_bitwise'])
    check(36, 'downstream p_mag (membership input) bitwise identical from builder scores', lambda: adj['proofs']['downstream_p_mag_bitwise_identical'])
    check(37, 'score difference bounded and fully enumerated (7 rows, <= 8 ULP)', lambda: adj['rows_differing'] == len(adj['differing_rows']) and max(adj['ulps']) <= 8)
    check(38, 'score manifest binds the August state hash as previous state', lambda: man['previous_state_hash'] == '26f500e9cab0b816e4a3b89463f38ab76b77afb0fc22c27e0465eedb99480af7')
    check(39, 'score time range = September exactly', lambda: man['first_timestamp'].startswith('2026-09-01 00:00') and man['last_timestamp'].startswith('2026-09-30 23:00'))
    check(40, 'append-only repair code unchanged by this phase', lambda: all(sha(WT / k) == v for k, v in json.loads((REPAIR / 'repair_freeze.json').read_text())['canonical_payload']['code'].items()))
    passed = sum(c['passed'] for c in checks)
    write('verification.json', dict(created_utc=datetime.now(UTC).isoformat(), checks=checks, passed=passed, total=len(checks), pass_=passed == len(checks)))
    for c in checks:
        if not c['passed']:
            print('FAIL', c)
    print(f'{passed}/{len(checks)}')


def _overwrite_refused(B):
    try:
        B.build_month_scores('2026-09', prev_state_dir=None, prev_state_hash=None, hourly_dirs=[], daily_dirs=[], out_root=OUT)
        return False
    except FileExistsError:
        return True


def _october_refused(B):
    try:   # every data argument is invalid: a refusal must happen before any of them is used
        B.build_month_scores('2026-10', prev_state_dir=None, prev_state_hash=None, hourly_dirs=None, daily_dirs=None, out_root=Path(tempfile.mkdtemp(prefix='ms_refuse_')))
        return False
    except B.Refused:
        return True


def finalize():
    v = J('verification.json')
    assert v['pass_']
    code = sorted(HERE.glob('*.py'))
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    payload = dict(phase=PHASE, status='VALID', artifacts={p.relative_to(OUT).as_posix(): sha(p) for p in files}, code={p.relative_to(WT).as_posix(): sha(p) for p in code})
    contract = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write('builder_freeze.json', dict(phase=PHASE, status='VALID', contract=f'{PHASE}:{contract}', canonical_payload=payload, verification=f"{v['passed']}/{v['total']}", frozen_utc=datetime.now(UTC).isoformat()))
    files = sorted((p for p in OUT.rglob('*') if p.is_file()), key=lambda p: p.stat().st_mtime_ns)
    write('provenance_order.json', dict(order=[dict(n=i, file=p.relative_to(OUT).as_posix(), sha256=sha(p)) for i, p in enumerate(files)]))
    adj, man = J('september_score_adjudication.json'), json.loads((OUT / 'scores/2026-09/score_manifest.json').read_text())
    rows = [(PHASE, '**VALID**'), ('CONTRACT', f'{PHASE}:{contract}'), ('VERIFICATION', f"{v['passed']}/{v['total']}"), ('CLASSIFICATION', 'INFRASTRUCTURE / REPRODUCIBILITY'),
            ('PRODUCT-DESIGN-0', 'PRODUCT-DESIGN-0:c4f013eebbd2ea2e (exact, unchanged)'), ('APPEND-ONLY REPAIR', 'FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0:d7a59b77d6feb644… (exact)'),
            ('FROZEN MODEL', f"FINAL-0 Ridge, final_model.json {man['model_file_sha256'][:16]}…, coefficients {man['coefficient_sha256'][:16]}…, features {man['feature_list_sha256'][:16]}…, no scaler"),
            ('AUGUST STATE', '26f500e9cab0b816e4a3b89463f38ab76b77afb0fc22c27e0465eedb99480af7 (exact)'), ('SEPTEMBER STATE', '99c670d72d6010f0a50ecaf84d4f58729cdbfbdd68157712a0e281e4c683516e (exact)'),
            ('SEPTEMBER FEATURE REPRODUCTION', 'BITWISE PASS (36 432 rows, keys, columns, order, null/finite masks, values)'),
            ('SEPTEMBER SCORE REPRODUCTION', f"NUMERICALLY-ADJUDICATED PASS (bitwise FAILED on {adj['rows_differing']} of {adj['of_rows']} rows; classification {adj['classification']})"),
            ('MAX SCORE DIFFERENCE', f"{adj['max_abs_difference']:.3e} (<= {int(max(adj['ulps']))} ULP); within-hour ranks identical; downstream p_mag bitwise identical; strength differs in {adj['downstream_magnitude_effect']['strength_cells_differing']} of {adj['downstream_magnitude_effect']['of_cells']} cells at <= {adj['downstream_magnitude_effect']['max_abs']:.1e}"),
            ('ROW-ORDER INVARIANCE', 'PASS'), ('FUTURE-APPEND INVARIANCE', 'PASS'), ('MINIMAL HISTORY-TAIL CONTINUATION', 'PASS (1464 h tail = full history; 792 h insufficient, 889 h derived minimum)'),
            ('MONTHLY SCORE ARTIFACT', 'READY'), ('OVERWRITE PROTECTION', 'PASS'), ('LIVE HUMAN AUTHORIZATION GATE', 'PASS'), ('OCTOBER DATA', 'NOT ACCESSED (0 files, 0 metadata, 0 network, 0 downloads)'),
            ('NEW SCIENTIFIC RESULT', 'NONE'), ('NEW STRATEGY', 'NONE'), ('H1/H2', 'NOT STARTED'), ('COMMITS', 'NONE'),
            ('NEXT', 'October score build + forward execution only after explicit human authorization once October is available')]
    lines = [f'# {PHASE}', '', '| Field | Value |', '|---|---|'] + [f'| {k} | {x} |' for k, x in rows] + ['',
             'Finding: the frozen FINAL-0 inference arithmetic (BLAS matrix-vector product) is row-position dependent at ULP level (permuting the September matrix changes '
             'roughly half of all results). Scores of the same row therefore differ by a few ULP when computed inside different matrices (FORWARD-1: anchored Jan-Sep matrix; '
             'builder: September-only matrix). Bitwise score identity across matrix compositions is impossible with the frozen code; it is harmless because SCORES_M is computed '
             'once and frozen, and ranks/p_mag are identical. Recommended for a future product version only: a position-invariant per-row dot product.', '',
             "Disclosure: september_score_reproduction.json is kept as first written; its two cross-checks used a 96 h rolling start and the non-anchored panel as reference. "
             'Both are corrected in september_score_adjudication.json, which identifies the true authoritative reference (it reproduces FORWARD-1 persisted strength bitwise).', '', 'STOP.']
    write('final_report.md', '\n'.join(lines) + '\n')
    mf = {p.relative_to(WT).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file()}
    mf.update({p.relative_to(WT).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size) for p in code})
    write('artifact_hashes.json', dict(phase=PHASE, status='VALID', files=mf, excludes_only_itself=True, contract=f'{PHASE}:{contract}', commits='NONE'))
    print(f'{PHASE}:{contract}')


if __name__ == '__main__':
    {'verify': verify, 'finalize': finalize}[sys.argv[1]]()
