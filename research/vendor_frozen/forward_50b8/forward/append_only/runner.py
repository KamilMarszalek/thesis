"""Monthly append-only runner contract (FORWARD-APPEND-ONLY-SEMANTICS-REPAIR-0).

run_month(prev_state, prev_hash, month inputs) -> (new state, immutable ledger segments, month report).

* the previous frozen state is loaded and re-hashed first; a mismatch STOPs (StateMismatch), nothing is rebuilt;
* only the new month's decisions are computed (live mode) or, for already-consumed months only, ingested from the authoritative
  record (bootstrap mode);
* historical rows are never recomputed or rewritten; segments and states are exclusive-create files;
* a month later than the last consumed month refuses to run unless the caller passes authorized_new_forward_month=True.
"""
# ruff: noqa: E501
import hashlib
from pathlib import Path

import pandas as pd

from forward.append_only.core import (CUM_TAIL, RANK_TAIL, State, decide, desired_continue, engine_continue, execute_rows, frame_digest, load_state,
                                      product_update, save_state, trend_continue, write_segment)

H = pd.Timedelta(hours=1)
LAST_CONSUMED_MONTH = '2026-09'


class Refused(RuntimeError):
    pass


def code_hashes():
    here = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(here.glob('*.py'))}


def month_bounds(month):
    start = pd.Timestamp(month + '-01', tz='UTC')
    return start, start + pd.offsets.MonthBegin(1)


def run_month(prev_dir, prev_hash, month, *, scored_new, market, events, price_frame_fn, daily, trend_params, budget, out_root,
              authoritative_decisions=None, bootstrap_tails=None, provenance=None, authorized_new_forward_month=False, synthetic=False):
    if not synthetic and month > LAST_CONSUMED_MONTH and not authorized_new_forward_month:
        raise Refused(f'{month} is new pristine forward data: requires explicit human authorization')
    if not synthetic and authoritative_decisions is not None and month > LAST_CONSUMED_MONTH:
        raise Refused('bootstrap ingestion is only for already-consumed months')
    prev = load_state(prev_dir, prev_hash)                      # STOP on any mismatch
    m0, m1 = month_bounds(month)
    assert pd.Timestamp(prev.meta['a_last_hour']) == m0 - H, 'STOP: previous state does not end at the hour before this month'
    out_root = Path(out_root)
    grid = pd.date_range(m0, m1 - H, freq='h', tz='UTC')
    f = prev.frames
    if authoritative_decisions is None:
        decisions, pend, pend_s, r_tail, c_tail, _ = decide(scored_new, f['a_ranks_tail'], f['a_centred_tail'], f['a_pending'], f['a_pending_strength'], market, m0, m1)
        mode = 'LIVE'
    else:
        executed = execute_rows(f['a_pending'], f['a_pending_strength'], market)
        decisions = pd.concat([executed, authoritative_decisions], ignore_index=True)
        pend, pend_s, r_tail, c_tail = (bootstrap_tails[k] for k in ('pending', 'pending_strength', 'ranks_tail', 'centred_tail'))
        mode = 'BOOTSTRAP-INGEST (already-consumed month)'
    target, cum_tail = desired_continue(f['a_cum_tail'], decisions, grid)
    engine_symbols = list(f['a_engine'].symbol) + sorted(set(target.columns) - set(f['a_engine'].symbol))
    ledger, eng = engine_continue(f['a_engine'], target, price_frame_fn(engine_symbols, grid), events, budget)
    w0 = dict(zip(f['b_weights'].symbol, f['b_weights'].w))
    b, w_new, members = trend_continue(daily, trend_params, w0, m0, m1)
    prod, pstate = product_update(ledger, b.net, prev.meta['weights']['w_A'], prev.meta['weights']['w_B'], prev.meta['product'], prev.meta['risk_halt_level'])
    seg = {}
    tag = month
    seg['A_decisions'] = write_segment(decisions.sort_values(['timestamp', 'symbol'], kind='stable').reset_index(drop=True), out_root / 'segments' / f'A_decisions_{tag}.parquet')
    seg['A_ledger'] = write_segment(ledger, out_root / 'segments' / f'A_ledger_{tag}.parquet')
    seg['B_ledger'] = write_segment(b, out_root / 'segments' / f'B_ledger_{tag}.parquet')
    seg['P_ledger'] = write_segment(prod, out_root / 'segments' / f'P_ledger_{tag}.parquet')
    meta = dict(prev.meta)
    meta.update(label=f'FORWARD_STATE_{tag}', month=month, mode=mode, previous_state_hash=prev_hash, a_last_hour=str(m1 - H), b_last_day=str(m1 - pd.Timedelta(days=1)),
                product=pstate, segment_digests=seg, provenance=provenance or {}, code_sha256=code_hashes(),
                pending_hours=[str(t) for t in sorted(set(pend.index))], decision_rows=int(len(decisions)), ledger_rows=int(len(ledger)))
    frames = {'a_engine': eng, 'a_cum_tail': cum_tail, 'a_pending': pend, 'a_pending_strength': pend_s, 'a_ranks_tail': r_tail.iloc[-RANK_TAIL:],
              'a_centred_tail': c_tail.iloc[-RANK_TAIL:], 'a_decisions_tail': decisions[pd.DatetimeIndex(decisions.timestamp) > m1 - H * (CUM_TAIL + 1)].reset_index(drop=True) if len(decisions) else decisions,
              'b_weights': pd.DataFrame({'symbol': list(w_new), 'w': list(w_new.values())}),
              'b_members': pd.DataFrame({'symbol': sorted(members)})}
    new_hash = save_state(State(meta=meta, frames=frames), out_root / 'states' / tag)
    return dict(state_hash=new_hash, state_dir=str(out_root / 'states' / tag), segments=seg, decisions=decisions, ledger=ledger, trend=b, product=prod,
                pstate=pstate, mode=mode, pending=pend)


def initial_state(start, weights, halt_level, product_contract, out_dir, engine=None, cum_tail=None, b_weights=None, a_last_hour=None, b_last_day=None, extra_meta=None,
                  pending=None, pending_strength=None, ranks_tail=None, centred_tail=None, product=None):
    """S_0 for a fresh synthetic world, or a bootstrap state built from an authoritative record."""
    start = pd.Timestamp(start)
    empty_tail = pd.DataFrame(index=pd.date_range(start - H * RANK_TAIL, start - H, freq='h', tz='UTC'))
    frames = {'a_engine': engine if engine is not None else pd.DataFrame({'symbol': pd.Series([], dtype=str), 'quantity': pd.Series([], dtype=float), 'last': pd.Series([], dtype=float)}),
              'a_cum_tail': cum_tail if cum_tail is not None else pd.DataFrame(index=pd.date_range(start - H * CUM_TAIL, start - H, freq='h', tz='UTC')),
              'a_pending': pending if pending is not None else pd.DataFrame({'symbol': pd.Series([], dtype=str), 'p_mag': pd.Series([], dtype=float), 'return_168h_rank': pd.Series([], dtype=float)},
                                                                          index=pd.DatetimeIndex([], tz='UTC', name='timestamp')),
              'a_pending_strength': pending_strength if pending_strength is not None else pd.DataFrame(index=pd.DatetimeIndex([], tz='UTC')),
              'a_ranks_tail': ranks_tail if ranks_tail is not None else empty_tail.copy(), 'a_centred_tail': centred_tail if centred_tail is not None else empty_tail.copy(),
              'a_decisions_tail': pd.DataFrame(columns=['timestamp', 'symbol', 'w_x7', 'w_b3', 'weight']),
              'b_weights': b_weights if b_weights is not None else pd.DataFrame({'symbol': pd.Series([], dtype=str), 'w': pd.Series([], dtype=float)}),
              'b_members': pd.DataFrame({'symbol': pd.Series([], dtype=str)})}
    meta = dict(label='FORWARD_STATE_INITIAL', month=None, mode='INITIAL', previous_state_hash=None, a_last_hour=str(a_last_hour or start - H), b_last_day=str(b_last_day or start - pd.Timedelta(days=1)),
                weights=weights, risk_halt_level=halt_level, product_contract=product_contract,
                product=product or dict(cum=0.0, peak=0.0, max_dd=0.0, halted=False, days=0))
    meta.update(extra_meta or {})
    return save_state(State(meta=meta, frames=frames), out_dir)


__all__ = ['run_month', 'initial_state', 'Refused', 'month_bounds', 'frame_digest']
