"""FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0 phase driver (INFRASTRUCTURE / REPRODUCIBILITY REPAIR; no strategy, no new forward data).

   cd C:/Users/kamil/thesis && python <worktree>/forward/append_only/phase.py {init|synthetic|september}
"""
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

OUT = WT / 'artifacts/forward_append_only_semantics_repair0'
PHASE = 'FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0'
OWNER = f'{PHASE}:claude'
PRODUCT = WT / 'artifacts/product_design0'
F1 = WT / 'artifacts/forward1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.now(UTC).isoformat()


def write(name, value):
    p = OUT / name
    if name != 'owner.json':
        assert json.loads((OUT / 'owner.json').read_text())['owner'] == OWNER
    assert not (OUT / 'artifact_hashes.json').exists(), 'STOP frozen'
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8', newline='\n') as fh:
        fh.write(value if isinstance(value, str) else json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def init():
    OUT.mkdir(parents=True, exist_ok=False)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WT, text=True).strip()
    write('owner.json', dict(owner=OWNER, phase=PHASE, created_utc=utc(), git_HEAD=head, classification='INFRASTRUCTURE / REPRODUCIBILITY REPAIR',
                             authorization='Autoryzuję: FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0 (human, pasted in session 2026-10-07)'))
    pf = json.loads((PRODUCT / 'freeze.json').read_text())
    write('product_binding.json', dict(contract=pf['contract'], expected='PRODUCT-DESIGN-0:c4f013eebbd2ea2e',
                                       files={k: dict(recorded=v, now=sha(WT / k), equal=sha(WT / k) == v) for k, v in pf['sha256'].items()},
                                       exact=pf['contract'] == 'PRODUCT-DESIGN-0:c4f013eebbd2ea2e' and all(sha(WT / k) == v for k, v in pf['sha256'].items()),
                                       product_unchanged=True, weights=json.loads((PRODUCT / 'protocol.json').read_text())['weights']))
    rep = json.loads((F1 / 'product_report_2026-09.json').read_text())
    files = sorted(p for p in F1.rglob('*') if p.is_file())
    write('forward1_binding.json', dict(note='FORWARD-1 was never frozen with its own manifest; this phase records the first byte-level manifest of the authoritative FORWARD-1 record as found on disk',
                                        files={p.relative_to(WT).as_posix(): sha(p) for p in files},
                                        september_authoritative=dict(product_canonical_total=rep['forward']['product']['total_additive'], product_frozen_funding_total=rep['forward']['product_frozen_funding']['total_additive'],
                                                                     sleeve_A_total=rep['forward']['A']['total_additive'], sleeve_B_total=rep['forward']['B']['total_additive'],
                                                                     product_sharpe_30d=rep['forward']['product']['sharpe'], max_dd=rep['forward']['product']['max_dd_additive'],
                                                                     risk_halt=rep['risk_halt_triggered']),
                                        sleeveA_log=json.loads((F1 / 'sleeveA_log.json').read_text())))
    write('defect_description.json', dict(
        defect='frozen economics.legs() selects quantile legs with pandas sort_values (default quicksort, unstable); ties in p_mag at the cut-off are broken by input row order, '
               'and row order comes from an unstable sort_index over the whole array; frozen sizing.size_legs also sums positive strengths in input-row order (ULP-level)',
        consequence='recomputing history over an appended dataframe can change historical desired weights: FORWARD-1 observed 31 175 pre-September desired-weight rows change, ledger effect <= 9.5e-6/h',
        is_lookahead=False, why_not_lookahead='no future price, funding or score value enters any decision; only the row order of contemporaneous inputs changes',
        treatment='NOT patched in PRODUCT-DESIGN-0 (would change the frozen model); neutralized operationally: each decision is computed once at its live time and frozen; history is never recomputed',
        future_product_version_recommendation='stable (score, symbol) tie-breaking in legs() and a fixed (symbol) summation order in size_legs; only in a NEW product version with its own forward clock'))
    contracts = {
        'append_only_contract.json': dict(rule='ONCE A FORWARD DECISION HAS BEEN EXECUTED AND FROZEN, NO LATER DATA APPEND MAY CHANGE IT',
                                          transition='state_{M+1} = transition(state_M, data of month M+1); ledger(<=M) is never recomputed',
                                          immutability=['segments/{A_decisions,A_ledger,B_ledger,P_ledger}_<YYYY-MM>.parquet: exclusive create, never replaced',
                                                        'states/<YYYY-MM>/: exclusive create; state.json carries frame digests and the content hash'],
                                          full_history_recomputation='DIAGNOSTIC ONLY; never written to segments or states',
                                          cumulative_ledger='concatenation of monthly segments in month order'),
        'monthly_state_schema.json': dict(name='FORWARD_STATE_M', hash='sha256 over canonical meta (without timestamps) + per-frame content digests (column names, dtypes, pandas hash of values incl. index), computed after the parquet round trip',
                                          frames={'a_engine': 'Sleeve A CommonEngine state after the last hour of M: symbol (column order), quantity, last mark',
                                                  'a_cum_tail': f'last {14} hours of the desired-book cumulative sums (frozen tracking.desired_portfolio arithmetic, continued sequentially)',
                                                  'a_pending': 'persistent rows (symbol, p_mag, return_168h_rank) of decision hours whose entry bar lies in M+1, in their frozen row order',
                                                  'a_pending_strength': 'strength rows of the pending hours', 'a_ranks_tail': '71 h exact within-hour percentile ranks (persistence input)',
                                                  'a_centred_tail': '71 h exact centred predictions (strength input)', 'a_decisions_tail': 'decisions of the last 15 hours (audit)',
                                                  'b_weights': 'Sleeve B weights (fractions of NAV) after the last fill of M', 'b_members': 'Sleeve B universe members after the last reconstitution'},
                                          meta=['label', 'month', 'mode', 'previous_state_hash', 'a_last_hour', 'b_last_day', 'weights', 'risk_halt_level', 'product (cum, peak, max_dd, halted, days)',
                                                'segment_digests', 'provenance', 'code_sha256', 'pending_hours', 'product_contract']),
        'pending_order_contract.json': dict(rule='a decision stamped t whose execution bar (t + ENTRY_OFFSET_HOURS = t+1) lies in month M+1 is frozen in FORWARD_STATE_M as its inputs (persistent rows + strength) and executed, never recomputed, when M+1 data exists',
                                            scope='with ENTRY_OFFSET_HOURS = 1 only the last hour of a month can be pending (asserted in desired_continue)',
                                            sleeve_B='no pending orders: a day-D decision uses closes <= D-1 and fills at the close of bar D, inside the month'),
        'event_time_contract.json': dict(sleeve_A=dict(decision_timestamp='t (bar open), information cutoff C_t = t + 1h - 1 ms', persistent_inputs='72 h trailing means of exact ranks / centred predictions, hours t-71..t',
                                                       executable='perp close at t and at t+1 exist', desired='target[u] = mean of decisions stamped u-13 .. u-2',
                                                       execution='CommonEngine step u trades toward target[u] at perp close C_u', funding_ownership='settlements in (C_{u-1}, C_u] on the notional carried into u at the previous mark',
                                                       position_before='state quantity carried into step u', position_after='quantity after the capped trade at C_u',
                                                       month_boundary='first hour of M+1: previous mark and quantity come from FORWARD_STATE_M; its funding interval (C_{last of M}, C_{first of M+1}] includes the 00:00:00.001 settlement'),
                                         sleeve_B=dict(decision_day='D, information cutoff close of bar D-1', fill='close of bar D', reconstitution='first day of each month on bars <= D-1'),
                                         product=dict(day='UTC day', A='sum of hourly net returns of the day', B='trend net of the day', combination='w_A*A + w_B*B, fixed weights')),
        'monthly_runner_contract.json': dict(entry_point='forward/append_only/runner.py: run_month(prev_state_dir, prev_hash, YYYY-MM, ...)',
                                             requires=['previous frozen state directory', 'previous state hash (re-verified before any new data is processed)', "new month's raw data only",
                                                       'explicit human authorization for any month after 2026-09 (authorized_new_forward_month=True)'],
                                             produces=['A_decisions/A_ledger/B_ledger/P_ledger segments for the month', 'FORWARD_STATE_<YYYY-MM> and its hash', 'cumulative ledger = segments in order',
                                                       'monthly descriptive report (descriptive only before 2027-03-01)'],
                                             modes={'LIVE': 'decisions computed once from state tails + the month (all future months)',
                                                    'BOOTSTRAP-INGEST': 'already-consumed months only (2026-09): authoritative decisions ingested, never recomputed'},
                                             provenance_per_month=['download timestamp', 'source files', 'file hashes', 'date range', 'previous-state hash', 'new-state hash', 'code hash', 'PRODUCT-DESIGN-0 contract']),
        'failure_semantics.json': dict(previous_state_hash_mismatch='STOP (StateMismatch); no rebuild, no regeneration of history; explicit adjudication required',
                                       existing_segment_or_state='STOP (FileExistsError); never overwrite', previous_state_not_ending_at_month_start='STOP (assert)',
                                       pending_inside_carried_tail_other_than_last_hour='STOP (assert)', unauthorized_new_month='Refused before any data is read'),
    }
    for k, v in contracts.items():
        write(k, v)
    print('init done')


def synthetic():
    import tempfile

    import forward.append_only.synthetic as S
    root = OUT / 'synthetic_runs'
    root.mkdir(parents=True, exist_ok=False)
    res = {'synthetic_trend_state_test.json': S.test_trend_state(), 'synthetic_future_append_test.json': S.test_future_append(root / 'future'),
           'synthetic_multi_month_test.json': S.test_multi_month(root / 'multi'), 'synthetic_pending_order_test.json': S.test_pending(root / 'pending')}
    del tempfile
    for k, v in res.items():
        write(k, v)
        print(k, v['passed'])


def september():
    import forward.append_only.september as SEP
    proto = json.loads((PRODUCT / 'protocol.json').read_text())
    proto_slim = dict(weights=dict(w_A=proto['weights']['w_A'], w_B=proto['weights']['w_B']), risk_halt_additive_drawdown=proto['risk_halt_additive_drawdown'])
    report, st = SEP.main(OUT / 'forward_state', proto_slim)
    write('september_reproduction.json', {k: v for k, v in report.items() if k not in ('september_terminal_state', 'september_terminal_state_meta')})
    write('september_terminal_state.json', dict(state=report['september_terminal_state'], meta=report['september_terminal_state_meta'],
                                                frames={k: dict(rows=int(len(f)), columns=int(f.shape[1])) for k, f in st.frames.items()},
                                                is_unique_starting_state_for_october=True))
    print('september passed:', report['passed'], report['september_terminal_state']['state_hash'])


if __name__ == '__main__':
    {'init': init, 'synthetic': synthetic, 'september': september}[sys.argv[1]]()
