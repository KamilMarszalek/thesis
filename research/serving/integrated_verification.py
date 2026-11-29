"""Integrated C16 checks over authenticated inputs and actual financial evidence.

The financial verifier replays the accepted execution engine for full evidence and
policy matching, then checks independent exact position, funding, sizing, and
account arithmetic. It does not modify the accepted replay engine.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from math import exp, expm1, isclose, isfinite, log, log1p

import numpy as np
import pandas as pd

from crypto_quant.accounting.capital_account import AccountInstrument, AccountState, RiskPolicy
from crypto_quant.execution.capital_replay import (
    CapitalReplay,
    CapitalTarget,
    HistoricalScenario,
    replay_capital_account,
)
from crypto_quant.execution.fill_replay import ExecutionPolicy, Side
from crypto_quant.execution.instruments import CatalogRecord, InstrumentIdentity
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
    provenance_id,
)
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerCheckpoint
from crypto_quant.verification.contracts import (
    Check,
    FoldScope,
    VerificationReport,
    VerificationScope,
)
from research.serving.inference import HOUR, LoadedLSTM, LSTMPrediction, checkpoint_sha256
from research.serving.model_capital import BandedLongFlatPolicy, ModelCapitalRun
from research.serving.pit import prepare_verified_technical_lstm_input, scaler_sha256
from research.serving.sp550_scenario import (
    CATALOG,
    Reference,
    ScenarioCost,
    ScenarioEvidence,
    ScenarioTerms,
)
from research.serving.tcn_capital import (
    UNCAPPED_DIAGNOSTIC,
    LoadedTCN,
    TCNCapitalRun,
    TCNScore,
    XSECTargetBook,
    build_xsec_capital_targets,
    require_unhooked,
    tcn_state_sha256,
)
from research.serving.tcn_features import TCNFeatureSources, prepare_tcn_inputs

ZERO = Fraction(0)


@dataclass(frozen=True)
class FinancialEvidence:
    ledger: CaptureLedger
    checkpoint: LedgerCheckpoint
    roster: Mapping[str, AccountInstrument]
    catalog_source_id: str
    catalog_records: tuple[CatalogRecord, ...]
    execution_policy: ExecutionPolicy
    risk_policy: RiskPolicy
    book_scope_id: str
    valuation_times: tuple[pd.Timestamp, ...]
    funding_edges: tuple[pd.Timestamp, ...]
    scenario: HistoricalScenario | None = None

    @property
    def conditional(self) -> bool:
        return self.scenario is not None and self.scenario.assume_unobserved_funding_zero

    def replay(self, targets: tuple[CapitalTarget, ...]) -> CapitalReplay:
        return replay_capital_account(
            self.ledger,
            self.checkpoint,
            instruments=self.roster,
            targets=targets,
            catalog_source_id=self.catalog_source_id,
            catalog_records=self.catalog_records,
            execution_policy=self.execution_policy,
            risk_policy=self.risk_policy,
            book_scope_id=self.book_scope_id,
            valuation_times=self.valuation_times,
            funding_edges=self.funding_edges,
            scenario=self.scenario,
        )


def _check(name: str, valid: bool, compared: int = 0, detail: str = "") -> Check:
    return Check(name, "PASS" if valid else "FAIL", detail=detail, compared=compared)


def _report(
    evidence: FinancialEvidence,
    route: str,
    model_id: str,
    checks: tuple[Check, ...],
    replay: CapitalReplay,
) -> VerificationReport:
    start = evidence.valuation_times[0].floor("h").value
    end = max(start + HOUR.value, evidence.valuation_times[-1].ceil("h").value)
    scope = VerificationScope(
        "W9_5B",
        model_id,
        route,
        None,
        (FoldScope(0, start, end),),
        "AUTHENTICATED_LEDGER_AND_DECLARED_MODEL_ASSUMPTIONS",
    )
    pins = (("ledger_head", evidence.checkpoint.head_sha256),)
    return VerificationReport(
        "W9_6B_INTEGRATED_C16_V1",
        scope,
        pins,
        pins,
        None,
        None,
        checks,
        (
            ("checks", len(checks)),
            ("fills", len(replay.execution.fills)),
            ("sizing", len(replay.sizing)),
        ),
        "UNKNOWN_EXPOSED" if replay.reconciled_funding.unresolved else "COVERED_OR_FLAT",
        "PASS" if all(check.status == "PASS" for check in checks) else "FAIL",
        limitations=(
            "Replayed evidence and modeled execution policies are trusted declared inputs.",
            "Evidence authentication does not establish original market availability, real fills "
            "or venue risk fidelity.",
            "This integrated verifier does not alter the historical C13/C16 receipt-window "
            "contract.",
        ),
    )


def _trade(
    old: Fraction, basis: Fraction, signed: Fraction, price: Fraction
) -> tuple[Fraction, Fraction, Fraction]:
    new = old + signed
    if not old:
        return new, price, ZERO
    if old * signed > 0:
        return new, (old * basis + signed * price) / new, ZERO
    closed = min(abs(old), abs(signed)) * (1 if old > 0 else -1)
    return new, basis if new * old > 0 else (price if new else ZERO), closed * (price - basis)


def _fill_checks(replay: CapitalReplay) -> tuple[Check, ...]:
    from crypto_quant.execution.executable_market import execution_context

    attached = {row.fill.fill_id: row for row in replay.execution.orders if row.fill is not None}
    prior: dict[InstrumentIdentity, tuple[Fraction, str]] = {}
    consumption: dict[tuple[str, Side], Fraction] = defaultdict(Fraction)
    seen: set[str] = set()
    timing = limits = cash = chain = True
    last_at = replay.execution.history.start_at
    with execution_context():
        for change in replay.execution.history.changes:
            fill = change.fill
            order = fill.admission.order
            side = order.side
            row = attached.get(fill.fill_id)
            if side is None or row is None:
                chain = False
                continue
            quantity = Fraction(fill.quantity)
            buy = side == Side.BUY
            sign = 1 if buy else -1
            touch = Fraction(fill.quote.ask if buy else fill.quote.bid)
            depth = Fraction(fill.quote.ask_size if buy else fill.quote.bid_size)
            prior_depth = consumption[(fill.quote.observation.binding_id, side)]
            step = Fraction(fill.admission.terms.quantity_step)
            allowed = min(
                Fraction(fill.admission.admitted_quantity), max(ZERO, depth - prior_depth)
            )
            expected = (allowed // step) * step
            tick = Fraction(fill.admission.terms.tick_size)
            slipped = touch * (1 + sign * Fraction(order.policy.adverse_slippage_bps) / 10000)
            rounded = (slipped // tick) * tick
            if buy and rounded < slipped:
                rounded += tick
            mid = (Fraction(fill.quote.bid) + Fraction(fill.quote.ask)) / 2
            notional = quantity * rounded
            quote_clock = fill.quote.observation.strictly_available_at
            timing &= (
                order.target.finalized_at
                <= order.target.submitted_at
                <= order.earliest_execution_at
                <= fill.quote.observation.key.event_at
                <= fill.executed_at
                == order.attempt_at
                == row.completed_at
                and quote_clock is not None
                and quote_clock <= fill.executed_at
                and last_at <= fill.executed_at
            )
            limits &= (
                0 < quantity == expected <= Fraction(order.requested_quantity)
                and prior_depth + quantity <= depth
            )
            cash &= (
                Fraction(fill.price) == rounded
                and Fraction(fill.notional) == notional
                and Fraction(fill.fee)
                == notional * Fraction(order.policy.synthetic_fee_bps) / 10000
                and Fraction(fill.reference_midpoint) == mid
                and Fraction(fill.spread_cost) == sign * (touch - mid) * quantity
                and Fraction(fill.additional_slippage_cost) == sign * (rounded - touch) * quantity
                and Fraction(fill.execution_shortfall) == sign * (rounded - mid) * quantity
            )
            old, old_id = prior.get(change.instrument, (ZERO, change.pre_position_id))
            chain &= (
                fill.fill_id not in seen
                and row.fill == fill
                and row.order == order
                and old == Fraction(change.pre_quantity)
                and old_id == change.pre_position_id
                and Fraction(change.signed_filled_quantity) == sign * quantity
                and Fraction(change.post_quantity) == old + sign * quantity
            )
            prior[change.instrument] = Fraction(change.post_quantity), change.post_position_id
            consumption[(fill.quote.observation.binding_id, side)] += quantity
            seen.add(fill.fill_id)
            last_at = fill.executed_at
    n = len(replay.execution.history.changes)
    return (
        _check("fill.timing", timing, n),
        _check("fill.liquidity_and_quantity", limits, n),
        _check("fill.price_notional_and_fees", cash, n),
        _check("inventory.one_transition_per_fill", chain and len(seen) == len(attached) == n, n),
    )


@dataclass
class _History:
    times: list[pd.Timestamp]
    cash: list[Fraction]
    fees: list[Fraction]
    positions: dict[InstrumentIdentity, list[tuple[pd.Timestamp, Fraction, Fraction, str]]]


def _arithmetic_history(replay: CapitalReplay) -> _History:
    history = _History([], [ZERO], [ZERO], defaultdict(list))
    for change in replay.execution.history.changes:
        fill = change.fill
        rows = history.positions[change.instrument]
        old, basis = (rows[-1][1], rows[-1][2]) if rows else (ZERO, ZERO)
        new, basis, realized = _trade(
            old, basis, Fraction(change.signed_filled_quantity), Fraction(fill.price)
        )
        history.times.append(fill.executed_at)
        history.cash.append(history.cash[-1] + realized)
        history.fees.append(history.fees[-1] + Fraction(fill.fee))
        rows.append((fill.executed_at, new, basis, change.post_position_id))
    return history


def _position(
    history: _History, instrument: InstrumentIdentity, stamp: pd.Timestamp, *, inclusive: bool
) -> tuple[Fraction, Fraction, str | None]:
    rows = history.positions.get(instrument, [])
    lookup = bisect_right if inclusive else bisect_left
    index = lookup(rows, stamp, key=lambda row: row[0])
    return rows[index - 1][1:] if index else (ZERO, ZERO, None)


def _funding_checks(
    replay: CapitalReplay, history: _History
) -> tuple[Check, list[pd.Timestamp], list[Fraction]]:
    seen: dict[tuple[str, str], Fraction] = {}
    recognition_clocks: list[pd.Timestamp] = []
    cash = [ZERO]
    valid = True
    for row in replay.funding_recognition:
        settlement = row.settlement
        event = settlement.event
        qty, _, position_id = _position(
            history, settlement.ownership.instrument, event.settlement_at, inclusive=False
        )
        amount = -qty * Fraction(repr(event.settlement_price)) * Fraction(repr(event.rate))
        key = (settlement.ownership.instrument.instrument_id, event.event_id)
        previous = seen.get(key)
        valid &= (
            settlement.ownership.quantity == qty
            and (position_id is None or position_id == settlement.ownership.position_id)
            and settlement.amount == amount
            and row.previous_amount == previous
            and row.cash_delta == amount - (previous or ZERO)
            and settlement.receipt.strictly_available_at is not None
            and settlement.receipt.strictly_available_at <= row.recognized_at
            and (not recognition_clocks or recognition_clocks[-1] <= row.recognized_at)
        )
        recognition_clocks.append(row.recognized_at)
        cash.append(cash[-1] + row.cash_delta)
        seen[key] = amount
    valid &= cash[-1] == replay.reconciled_funding.observed_cash
    return (
        _check("funding.pre_fill_ownership_and_revision_deltas", valid, len(seen)),
        recognition_clocks,
        cash,
    )


def _state_at(
    state: AccountState,
    history: _History,
    funding_amount: Fraction,
    *,
    inclusive: bool,
    evidence: FinancialEvidence,
) -> bool:
    lookup = bisect_right if inclusive else bisect_left
    index = lookup(history.times, state.cutoff)
    pnl, fees = history.cash[index], history.fees[index]
    wallet = Fraction(evidence.risk_policy.initial_capital) + pnl - fees + funding_amount
    if (state.wallet, state.realized_pnl, state.fees, state.observed_funding) != (
        wallet,
        pnl,
        fees,
        funding_amount,
    ):
        return False
    unrealized = gross = net = ZERO
    complete_marks = True
    for hold in state.holdings:
        qty, basis, pos_id = _position(history, hold.instrument, state.cutoff, inclusive=inclusive)
        if (
            qty != hold.lot.quantity
            or hold.lot.entry_price != (basis if qty else None)
            or (pos_id is not None and pos_id != hold.position_id)
        ):
            return False
        if not qty:
            continue
        if hold.mark is None:
            complete_marks = False
            continue
        gross += abs(qty * hold.mark.price)
        net += qty * hold.mark.price
        unrealized += qty * (hold.mark.price - basis)
    expected = (
        (wallet + unrealized, unrealized, gross, net)
        if complete_marks
        else (None, None, None, None)
    )
    if (state.observed_equity, state.unrealized_pnl, state.gross, state.net) != expected:
        return False
    unknown = "UNKNOWN_EXPOSED_FUNDING" in state.flags
    if ("CONDITIONAL_OBSERVED_FUNDING_ONLY" in state.flags) != (unknown and evidence.conditional):
        return False
    if state.equity != (None if unknown and not evidence.conditional else expected[0]):
        return False
    used = (
        gross * Fraction(evidence.risk_policy.initial_margin_fraction) if complete_marks else None
    )
    reserved = sum((row.margin + row.fee for row in state.reservations), ZERO)
    return state.used_margin == used and state.available_margin == (
        state.equity - used - reserved if state.equity is not None and used is not None else None
    )


def _account_checks(replay: CapitalReplay, evidence: FinancialEvidence) -> tuple[Check, ...]:
    history = _arithmetic_history(replay)
    funding, clocks, known_cash = _funding_checks(replay, history)
    sizing = True
    state_ok = True
    for row in replay.sizing:
        account = row.account
        funding_at = known_cash[bisect_right(clocks, account.cutoff)]
        state_ok &= _state_at(account, history, funding_at, inclusive=False, evidence=evidence)
        equity = account.equity if account.equity is not None else account.observed_equity
        if row.requested_quantity is not None:
            mark = row.sizing_mark
            sizing &= row.target.decision_at == account.cutoff and (
                row.requested_quantity == 0
                if not row.target.weight
                else mark is not None
                and equity is not None
                and row.requested_quantity == row.target.weight * max(equity, ZERO) / mark.price
            )
    for state in replay.valuations:
        at = known_cash[bisect_right(clocks, state.cutoff)]
        state_ok &= _state_at(state, history, at, inclusive=True, evidence=evidence)
    reconciled = _reconciled_checks(replay, history, evidence)
    terminal = replay.reconciled[-1] if replay.reconciled else None
    complete = not replay.reconciled_funding.unresolved
    perf = replay.performance
    performance = bool(
        terminal is not None
        and terminal.wallet == replay.valuations[-1].wallet
        and terminal.funding == known_cash[-1]
    )
    if not complete and not evidence.conditional:
        performance &= all(
            value is None
            for value in (
                perf.complete_funding,
                perf.final_equity,
                perf.total_return,
                perf.cagr,
                perf.sharpe,
            )
        )
    if evidence.conditional:
        # A conditional scenario never claims verified complete funding.
        performance &= perf.complete_funding is None and (
            replay.decision_time_performance.complete_funding is None
        )
    return (
        funding,
        _check(
            "account.exact_lots_cash_equity_and_margin",
            state_ok,
            len(replay.sizing) + len(replay.valuations),
        ),
        _check("sizing.decision_time_capital", sizing, len(replay.sizing)),
        reconciled,
        _check("performance.missing_evidence_domain", performance),
        _metric_checks(replay),
    )


def _reconciled_checks(
    replay: CapitalReplay, history: _History, evidence: FinancialEvidence
) -> Check:
    """Recompute terminal-evidence states from fills, settlements and valuation-clock marks."""
    settlements = sorted(
        (row.event.settlement_at, row.amount) for row in replay.reconciled_funding.cashflows
    )
    valid = len(replay.reconciled) == len(replay.valuations) == len(evidence.valuation_times)
    for sample, state in zip(replay.reconciled, replay.valuations, strict=False):
        stamp = sample.timestamp
        index = bisect_right(history.times, stamp)
        pnl, fees = history.cash[index], history.fees[index]
        funding = sum((amount for at, amount in settlements if at <= stamp), ZERO)
        wallet = Fraction(evidence.risk_policy.initial_capital) + pnl - fees + funding
        marks = {hold.instrument: hold.mark for hold in state.holdings}
        unrealized = gross = net = ZERO
        complete_marks = True
        quantities = []
        for instrument in history.positions:
            qty, basis, _ = _position(history, instrument, stamp, inclusive=True)
            if not qty:
                continue
            quantities.append((instrument.instrument_id, qty))
            mark = marks.get(instrument)
            if mark is None:
                complete_marks = False
                continue
            unrealized += qty * (mark.price - basis)
            gross += abs(qty * mark.price)
            net += qty * mark.price
        unknown = "UNKNOWN_EXPOSED_FUNDING" in sample.flags
        equity = (
            None
            if not complete_marks or (unknown and not evidence.conditional)
            else wallet + unrealized
        )
        valid &= (
            stamp == state.cutoff
            and (sample.wallet, sample.realized_pnl, sample.fees, sample.funding)
            == (wallet, pnl, fees, funding)
            and sample.equity == equity
            and sorted(sample.open_quantities) == sorted(quantities)
            and (not complete_marks or (sample.gross, sample.net) == (gross, net))
            and ("CONDITIONAL_OBSERVED_FUNDING_ONLY" in sample.flags)
            == (unknown and evidence.conditional)
        )
    return _check(
        "reconciled.terminal_evidence_cash_lots_and_equity", valid, len(replay.reconciled)
    )


def independent_cagr(total: Fraction, years: Fraction) -> float | None:
    """Compound annual growth of an exact total return over a positive number of years."""
    scale = 1 / years
    try:
        # ln(1 + r) from the exact total: r * scale below double resolution, log1p near
        # zero (no cancellation), and the exact numerator/denominator logs elsewhere.
        if abs(total) < Fraction(1, 10**16):
            exponent = float(total * scale)
        elif abs(total) <= Fraction(1, 2):
            exponent = log1p(float(total)) * float(scale)
        else:
            ratio = total + 1
            exponent = (log(ratio.numerator) - log(ratio.denominator)) * float(scale)
        annual = expm1(exponent)
    except OverflowError:
        annual = float("inf")
    except ValueError:  # total return of -100 %: log(0)
        return None
    # The accepted CAGR domain: finite and above -100 %, otherwise undefined.
    return annual if isfinite(annual) and annual > -1.0 else None


def _metric_checks(replay: CapitalReplay) -> Check:
    """Independently reduce the reconciled equity path and actual executions to metrics."""
    perf = replay.performance
    fills = replay.execution.fills
    turnover = sum((Fraction(fill.notional) for fill in fills), ZERO)
    fees = sum((Fraction(fill.fee) for fill in fills), ZERO)
    valid = perf.turnover_notional == turnover and perf.fees == fees
    equities = [row.equity for row in replay.reconciled]
    times = [row.timestamp for row in replay.reconciled]
    if perf.final_equity is None:
        return _check("performance.independent_metrics", valid and perf.total_return is None)
    if any(value is None for value in equities):
        return _check("performance.independent_metrics", False, detail="metrics without equity")
    path = [Fraction(value) for value in equities if value is not None]
    if any(value <= 0 for value in path):
        return _check("performance.independent_metrics", valid and perf.total_return is None)
    total = path[-1] / path[0] - 1
    peak, drawdown = path[0], ZERO
    for value in path[1:]:
        peak = max(peak, value)
        drawdown = min(drawdown, value / peak - 1)
    returns = [right / left - 1 for left, right in zip(path, path[1:], strict=False)]
    elapsed = (times[-1] - times[0]).total_seconds()
    year = 365 * 86400
    cagr = independent_cagr(total, Fraction(elapsed) / year) if elapsed > 0 else None
    valid &= (
        perf.initial_equity == path[0]
        and perf.final_equity == path[-1]
        and perf.total_return == total
        and perf.max_drawdown == drawdown
        and tuple(perf.periodic_returns or ()) == tuple(returns)
        and (
            (cagr is None) == (perf.cagr is None)
            and (cagr is None or perf.cagr is None or isclose(perf.cagr, cagr, rel_tol=1e-9))
        )
    )
    gaps = {(right - left).total_seconds() for left, right in zip(times, times[1:], strict=False)}
    if len(returns) >= 2 and len(gaps) == 1:
        floats = np.array([float(value) for value in returns])
        sd = float(floats.std(ddof=1))
        scale = (year / gaps.pop()) ** 0.5
        if sd > 0:
            valid &= perf.sharpe is not None and isclose(
                perf.sharpe, float(floats.mean()) / sd * scale, rel_tol=1e-6, abs_tol=1e-9
            )
            valid &= perf.annualized_volatility is not None and isclose(
                perf.annualized_volatility, sd * scale, rel_tol=1e-6
            )
    return _check("performance.independent_metrics", valid, len(path))


def _verified_finance(
    replay: CapitalReplay, targets: tuple[CapitalTarget, ...], evidence: FinancialEvidence
) -> tuple[Check, ...]:
    try:
        expected = evidence.replay(targets)
    except (ValueError, ArithmeticError) as error:
        return (_check("evidence.authenticated_reconstruction", False, detail=str(error)),)
    checks = tuple(
        _check(f"reconstruction.{name}", getattr(replay, name) == getattr(expected, name))
        for name in (
            "sizing",
            "execution",
            "timeline",
            "valuations",
            "funding_recognition",
            "reconciled_funding",
            "reconciled",
            "performance",
            "decision_time_performance",
        )
    )
    try:
        return (*checks, *_fill_checks(replay), *_account_checks(replay, evidence))
    except (AttributeError, IndexError, KeyError, ValueError, ArithmeticError) as error:
        return (*checks, _check("independent.valid_output_domain", False, detail=str(error)))


def verify_financial_route(
    replay: CapitalReplay,
    *,
    targets: tuple[CapitalTarget, ...],
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    roster: Mapping[str, AccountInstrument],
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    execution_policy: ExecutionPolicy,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
    scenario: HistoricalScenario | None = None,
) -> VerificationReport:
    """Verify signed execution, funding and account results against the declared evidence."""
    evidence = FinancialEvidence(
        ledger,
        checkpoint,
        roster,
        catalog_source_id,
        catalog_records,
        execution_policy,
        risk_policy,
        book_scope_id,
        valuation_times,
        funding_edges,
        scenario,
    )
    return _report(evidence, "FINANCE", "n/a", _verified_finance(replay, targets, evidence), replay)


def _numpy_lstm(model: LoadedLSTM, batch: np.ndarray) -> float:
    # Independent gate-by-gate float64 oracle based on the sealed W9.6A review.
    state = {
        name: tensor.detach().numpy().astype(np.float64)
        for name, tensor in model._model.state_dict().items()
    }
    sequence = batch.astype(np.float64)[0]
    for k in range(model.binding.num_layers):
        w_ih = state[f"lstm.weight_ih_l{k}"]
        w_hh = state[f"lstm.weight_hh_l{k}"]
        b = state[f"lstm.bias_ih_l{k}"] + state[f"lstm.bias_hh_l{k}"]
        hidden = np.zeros(w_hh.shape[1])
        cell = np.zeros_like(hidden)
        rows = []
        for value in sequence:
            i, f, g, o = np.split(w_ih @ value + w_hh @ hidden + b, 4)
            i, f, o = (1 / (1 + np.exp(-val)) for val in (i, f, o))
            cell = f * cell + i * np.tanh(g)
            hidden = o * np.tanh(cell)
            rows.append(hidden)
        sequence = np.stack(rows)
    return float((state["fc.weight"] @ sequence[-1] + state["fc.bias"])[0])


def _lstmprediction(
    pred: LSTMPrediction,
    model: LoadedLSTM,
    origin: pd.Timestamp,
    cutoff: pd.Timestamp,
    instrument_id: str,
    evidence: FinancialEvidence,
) -> bool:
    binding = model.binding
    ledger, checkpoint = evidence.ledger, evidence.checkpoint
    snapshot = ledger.open_snapshot(checkpoint)
    activation = snapshot.require_observation(binding.activation_key, cutoff)
    if activation.value != binding.activation_value or origin + HOUR > cutoff:
        return False
    start = origin - (binding.history_bars - 1) * HOUR
    batch = prepare_verified_technical_lstm_input(
        ledger=ledger,
        checkpoint=checkpoint,
        source_id=binding.source_id,
        instrument_id=instrument_id,
        history_start=start,
        origin=origin,
        cutoff=cutoff,
        bundle=model.scaler,
        expected_scaler_sha256=binding.scaler_sha256,
        sequence_length=binding.sequence_length,
    )
    sources = tuple(
        snapshot.require_observation(ObservationKey(binding.source_id, instrument_id, slot), cutoff)
        for slot in pd.date_range(start, origin, freq=HOUR)
    )
    clocks = [row.strictly_available_at for row in (*sources, activation)]
    if any(clock is None or clock > cutoff for clock in clocks):
        return False
    actual = _numpy_lstm(model, batch.batch)
    if not isclose(actual, pred.logit, abs_tol=2e-6, rel_tol=2e-7):
        return False
    p = 1 / (1 + exp(-pred.logit)) if pred.logit >= -700 else 0.0
    availability = cutoff + pd.Timedelta(binding.inference_latency_ns, unit="ns")
    reconstructed = LSTMPrediction(
        binding.binding_id,
        binding.checkpoint_sha256,
        activation.binding_id,
        instrument_id,
        origin,
        cutoff,
        max(clock for clock in clocks if clock is not None),
        availability,
        batch.binding_id,
        batch.temporal_binding_id,
        batch.tensor_sha256,
        batch.features_sha256,
        checkpoint.position,
        checkpoint.head_sha256,
        provenance_id({"sources": [row.binding_id for row in sources]}),
        len(sources),
        binding.output_semantics,
        pred.logit,
        p,
    )
    return reconstructed == pred


def verify_lstm_pipeline(
    result: ModelCapitalRun,
    *,
    model: LoadedLSTM,
    policy: BandedLongFlatPolicy,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    origins: tuple[pd.Timestamp, ...],
    roster: Mapping[str, AccountInstrument],
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    execution_policy: ExecutionPolicy,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
) -> VerificationReport:
    """Authenticate and recompute the W9.6A input, inference, allocation and financial path."""
    evidence = FinancialEvidence(
        ledger,
        checkpoint,
        roster,
        catalog_source_id,
        catalog_records,
        execution_policy,
        risk_policy,
        book_scope_id,
        valuation_times,
        funding_edges,
    )
    checks: list[Check] = []
    capital: list[CapitalTarget] = []
    try:
        binding = model.binding
        identity = (
            result.model_binding_id == binding.binding_id
            and result.policy_id == policy.policy_id
            and result.runtime_receipt == model.runtime.receipt()
            and scaler_sha256(model.scaler) == binding.scaler_sha256
            and checkpoint_sha256(
                binding.architecture, binding.input_size, model._model.state_dict()
            )
            == binding.checkpoint_sha256
        )
        checks.append(_check("lstm.model_runtime_and_checkpoint", identity))
        expected = [(stamp, symbol) for stamp in origins for symbol in sorted(roster)]
        population = len(expected) == len(result.predictions) == len(result.targets)
        checks.append(_check("lstm.population", population, len(expected)))
        previous: dict[str, tuple[bool, str]] = {}
        for (origin, symbol), prediction, target in zip(
            expected, result.predictions, result.targets, strict=False
        ):
            route = roster[symbol].route
            cutoff = origin + HOUR + pd.Timedelta(policy.cutoff_delay_ns, unit="ns")
            valid = _lstmprediction(
                prediction, model, origin, cutoff, route.signal.instrument_id, evidence
            )
            checks.append(
                _check("lstm.verified_input_and_numpy_forward", valid, 1, f"{symbol} {origin}")
            )
            signal = (
                "ENTER"
                if prediction.probability >= policy.p_hi
                else ("EXIT" if prediction.probability <= policy.p_lo else "HOLD")
            )
            prior = previous.get(symbol)
            held = signal == "ENTER" or (signal == "HOLD" and prior is not None and prior[0])
            weight = policy.long_weight if held else ZERO
            executable = (route.execution or route.signal).instrument_id
            selected = (
                target.prediction == prediction
                and target.symbol == symbol
                and target.execution_instrument_id == executable
                and target.signal.value == signal
                and target.long == held
                and target.weight == weight
                and target.policy_id == policy.policy_id
                and target.previous_target_id == (prior[1] if prior is not None else None)
            )
            checks.append(_check("lstm.signal_and_target", selected, 1, f"{symbol} {origin}"))
            stamp = prediction.available_at
            capital.append(CapitalTarget(target.target_id, symbol, stamp, stamp, weight))
            previous[symbol] = held, target.target_id
        if population:
            checks.extend(_verified_finance(result.replay, tuple(capital), evidence))
    except (AttributeError, KeyError, ValueError, ArithmeticError) as error:
        checks.append(_check("lstm.valid_evidence_and_output", False, detail=str(error)))
    return _report(evidence, "LSTM", model.binding.model_id, tuple(checks), result.replay)


def _functional_tcn(model: LoadedTCN, values: np.ndarray) -> np.ndarray:
    """Independent graph over the bound tensors, without calling the model's forward."""
    import torch
    from torch.nn import functional as fn

    weights = model._model.state_dict()
    with torch.inference_mode():
        x = fn.gelu(
            fn.conv1d(
                torch.from_numpy(values.copy()),
                weights["input_conv.weight"],
                weights["input_conv.bias"],
            )
        )
        for n, dilation in enumerate((1, 2, 4)):
            residual = x
            for c in (1, 2):
                prefix = f"blocks.{n}.conv{c}"
                x = fn.gelu(
                    fn.conv1d(
                        fn.pad(x, (2 * dilation, 0)),
                        weights[prefix + ".weight"],
                        weights[prefix + ".bias"],
                        dilation=dilation,
                    )
                )
            x = residual + x
        x = fn.gelu(fn.linear(x[:, :, -1], weights["head.0.weight"], weights["head.0.bias"]))
        return fn.linear(x, weights["head.3.weight"], weights["head.3.bias"])[:, 0].numpy()


def _independent_sleeves(scores: pd.DataFrame, closes: pd.DataFrame, book: XSECTargetBook) -> bool:
    """Recompute tie ranks, H72 filtering, signed strengths and 12 staggered allocations."""
    ranks = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    strengths = ranks.copy()
    for stamp, row in scores.iterrows():
        finite = {str(name): float(value) for name, value in row.items() if np.isfinite(value)}
        if len(finite) < 20:
            continue
        median = float(np.median(tuple(finite.values())))
        sorted_scores = sorted(finite.values())
        for name, value in finite.items():
            avg = (bisect_left(sorted_scores, value) + bisect_right(sorted_scores, value) + 1) / 2
            ranks.loc[stamp, name] = avg / len(finite)
            strengths.loc[stamp, name] = value - median
    expected_sleeves: dict[tuple[pd.Timestamp, str], float] = {}
    for i, stamp in enumerate(ranks.index):
        if i < 71:
            continue
        rs = ranks.iloc[i - 71 : i + 1]
        vs = strengths.iloc[i - 71 : i + 1]
        admitted = {
            name
            for name in rs.columns
            if rs[name].notna().all()
            and name in closes.columns
            and stamp in closes.index
            and stamp + HOUR in closes.index
            and all(
                np.isfinite(closes.loc[hour, name]) and closes.loc[hour, name] > 0
                for hour in (stamp, stamp + HOUR)
            )
        }
        if stamp not in book.support.members.index:
            continue
        actual = {name for name, flag in book.support.members.loc[stamp].items() if flag}
        if admitted != actual:
            return False
        means = {name: float(rs[name].mean()) for name in admitted}
        incumbent = {name: float(book.support.ranks.loc[stamp, name]) for name in admitted}
        if any(
            not isclose(means[name], incumbent[name], rel_tol=0, abs_tol=1e-14) for name in admitted
        ):
            return False
        # The canonical rolling implementation can differ from a naive sum by an ULP on a
        # mathematical tie. Compare its rank arithmetic above and apply exact numeric ties.
        k = len(admitted) // 5 if len(admitted) >= 20 else 0
        signed: dict[str, float] = defaultdict(float)
        for sign in (1, -1):
            selected = sorted(admitted, key=lambda name: (-sign * incumbent[name], name))[:k]
            values = {name: max(0.0, sign * float(vs[name].mean())) for name in sorted(selected)}
            divisor = sum(values.values())
            if divisor:
                for name, value in values.items():
                    signed[name] += sign * 0.5 * value / divisor
        for name, value in signed.items():
            if value:
                expected_sleeves[stamp, name] = value
    published = book.sleeves.weights.to_dict()
    if any(
        not isclose(
            published.get(key, 0.0), expected_sleeves.get(key, 0.0), abs_tol=2e-14, rel_tol=0
        )
        for key in published.keys() | expected_sleeves.keys()
    ):
        return False
    return all(
        isclose(
            float(value),
            sum(
                expected_sleeves.get((pd.Timestamp(str(stamp)) - j * HOUR, str(name)), 0.0)
                for j in range(2, 14)
            )
            / 12,
            abs_tol=2e-14,
            rel_tol=0,
        )
        for stamp, row in book.desired.iterrows()
        for name, value in row.items()
    )


def verify_tcn_pipeline(
    result: TCNCapitalRun,
    *,
    model: LoadedTCN,
    sources: TCNFeatureSources,
    schedule: FoldSchedule,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    roster: Mapping[str, AccountInstrument],
    admission_source: str,
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    execution_policy: ExecutionPolicy,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    decision_clocks: tuple[pd.Timestamp, ...],
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
    turnover_policy: str = UNCAPPED_DIAGNOSTIC,
) -> VerificationReport:
    """Verify actual TCN forward results, causal cross-sectional allocation and finance."""
    evidence = FinancialEvidence(
        ledger,
        checkpoint,
        roster,
        catalog_source_id,
        catalog_records,
        execution_policy,
        risk_policy,
        book_scope_id,
        valuation_times,
        funding_edges,
    )
    checks: list[Check] = []
    try:
        snapshot = ledger.open_snapshot(checkpoint)
        binding = model.binding
        model._runtime.validate()
        runtime_id = provenance_id(model._runtime.receipt())
        require_unhooked(model)
        valid_model = (
            binding.feature_source_id == sources.source_id
            and model._runtime.device.type == "cpu"
            and tcn_state_sha256(model._model.state_dict()) == binding.state_sha256
            and all(not module.training for module in model._model.modules())
        )
        checks.append(_check("tcn.bound_model_and_runtime", valid_model))
        grid = schedule.grid
        origins = tuple(grid[(grid + 2 * HOUR <= max(decision_clocks)) & (grid < grid[-2])])
        batches = prepare_tcn_inputs(
            snapshot,
            sources,
            origins,
            {name: row.route.signal.instrument_id for name, row in roster.items()},
        )
        inputs_match = len(result.inputs) == len(batches) and all(
            actual.tensor_id == expected.tensor_id
            and np.array_equal(actual.values, expected.values)
            for actual, expected in zip(result.inputs, batches, strict=False)
        )
        checks.append(
            _check("tcn.authenticated_input_tensor_and_roster", inputs_match, len(batches))
        )
        published = {(row.origin, row.symbol): row for row in result.predictions}
        seen = set()
        valid_outputs = len(published) == len(result.predictions)
        scores = pd.DataFrame(np.nan, index=pd.DatetimeIndex(origins), columns=sorted(roster))
        for batch in batches:
            activation = snapshot.require_observation(binding.activation_key, batch.cutoff)
            stamp = batch.cutoff + pd.Timedelta(binding.inference_latency_ns, unit="ns")
            valid_outputs &= (
                activation.value == binding.activation_value
                and activation.measurement_kind is MeasurementKind.POINT
                and stamp <= batch.origin + 2 * HOUR
            )
            if len(batch.symbols) < 20:
                continue
            for symbol, score in zip(
                batch.symbols, _functional_tcn(model, batch.values), strict=True
            ):
                key = (batch.origin, symbol)
                seen.add(key)
                claimed = published.get(key)
                if claimed is None:
                    valid_outputs = False
                    continue
                expected = TCNScore(
                    batch.origin,
                    batch.cutoff,
                    stamp,
                    symbol,
                    claimed.score,
                    batch.tensor_id,
                    batch.members,
                    batch.symbols,
                    activation.binding_id,
                    binding.binding_id,
                    runtime_id,
                )
                # Same float32 graph on the same tensor: any claimed-score difference is a FAIL.
                valid_outputs &= claimed == expected and claimed.score == float(score)
                scores.loc[key] = claimed.score
        checks.append(
            _check(
                "tcn.functional_forward_and_activation",
                valid_outputs and seen == published.keys(),
                len(seen),
            )
        )
        closes = pd.DataFrame(
            np.nan, index=pd.DatetimeIndex((*origins, origins[-1] + HOUR)), columns=sorted(roster)
        )
        admission = {}
        for timestamp in closes.index:
            for symbol, account in roster.items():
                key = ObservationKey(admission_source, account.instrument.instrument_id, timestamp)
                selection = snapshot.select(key, timestamp + HOUR)
                row = selection.observation
                if selection.status is not ObservationStatus.AVAILABLE or row is None:
                    continue
                if (
                    row.measurement_kind is not MeasurementKind.COMPLETED_PERIOD
                    or row.period_start != timestamp
                    or row.period_end != timestamp + HOUR
                    or type(row.value) is not float
                ):
                    raise ValueError("Invalid completed perpetual admission receipt")
                closes.loc[timestamp, symbol] = row.value
                admission[timestamp, symbol] = row.binding_id
        book = result.target_book
        book_checks = verify_xsec_book(
            book,
            scores,
            closes,
            schedule,
            clocks=decision_clocks,
            prediction_ids={key: row.prediction_id for key, row in published.items()},
            strategy_id=binding.binding_id,
            archive_available=dict.fromkeys(roster, schedule.start),
            admission_ids=admission,
            turnover_policy=turnover_policy,
        )
        checks.extend(book_checks)
        # Finance replays the targets the verifier rebuilt, never the producer's claimed ones.
        expected_targets = build_xsec_capital_targets(
            scores,
            schedule,
            closes,
            dict.fromkeys(roster, schedule.start),
            prediction_ids={key: row.prediction_id for key, row in published.items()},
            strategy_id=binding.binding_id,
            clocks=decision_clocks,
            admission_ids=admission,
            turnover_policy=turnover_policy,
        ).capital_targets
        checks.extend(_verified_finance(result.replay, expected_targets, evidence))
    except (
        AttributeError,
        IndexError,
        KeyError,
        ValueError,
        ArithmeticError,
        RuntimeError,
    ) as error:
        checks.append(_check("tcn.valid_evidence_and_output", False, detail=str(error)))
    return _report(evidence, "TCN_XSEC", model.binding.model_id, tuple(checks), result.replay)


def _independent_tracker(desired: pd.DataFrame, closes: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Per-symbol dictionary restatement of the W8.3 unit-capital hour step."""
    held: dict[str, float] = {}
    marks: dict[str, float] = {}
    rows = {}
    for stamp, wanted_row in desired.iterrows():
        prices = {
            name: float(closes.loc[stamp, name])
            for name in desired.columns
            if stamp in closes.index
            and name in closes.columns
            and np.isfinite(closes.loc[stamp, name])
            and closes.loc[stamp, name] > 0
        }
        for name in list(held):
            if name not in prices:
                held[name] = 0.0  # Forced exit outside the discretionary cap.
        marks.update(prices)
        gaps = {
            name: float(wanted_row[name]) - held.get(name, 0.0) * prices[name] for name in prices
        }
        total = sum(abs(gap) for gap in gaps.values())
        alpha = 1.0 if total <= cap else cap / total
        for name, gap in gaps.items():
            held[name] = held.get(name, 0.0) + alpha * gap / prices[name]
        rows[stamp] = {name: held.get(name, 0.0) * marks.get(name, 0.0) for name in desired.columns}
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=desired.columns)


def verify_xsec_book(
    book: XSECTargetBook,
    scores: pd.DataFrame,
    closes: pd.DataFrame,
    schedule: FoldSchedule,
    *,
    clocks: tuple[pd.Timestamp, ...],
    prediction_ids: Mapping[tuple[pd.Timestamp, str], str],
    strategy_id: str,
    archive_available: Mapping[str, pd.Timestamp],
    admission_ids: Mapping[tuple[pd.Timestamp, str], str] | None,
    turnover_policy: str,
) -> tuple[Check, ...]:
    """Rebuild and independently restate C12 sleeves, aggregation and the turnover tracker."""
    from research.serving.tcn_capital import SP550_TRACKER, SP550_TURNOVER_CAP

    expected = build_xsec_capital_targets(
        scores,
        schedule,
        closes,
        archive_available,
        prediction_ids=prediction_ids,
        strategy_id=strategy_id,
        clocks=clocks,
        admission_ids=admission_ids,
        turnover_policy=turnover_policy,
    )
    rebuilt = (
        expected.capital_targets == book.capital_targets
        and expected.turnover_policy == book.turnover_policy == turnover_policy
        and expected.support.members.equals(book.support.members)
        and expected.support.ranks.equals(book.support.ranks)
        and expected.support.strength.equals(book.support.strength)
        and expected.sleeves.weights.equals(book.sleeves.weights)
        and expected.desired.equals(book.desired)
    )
    sleeves = _independent_sleeves(scores, closes, book)
    submitted = book.desired
    if turnover_policy == SP550_TRACKER:
        independent = _independent_tracker(book.desired, closes, SP550_TURNOVER_CAP)
        submitted = independent
        tracked = book.tracked is not None and np.allclose(
            book.tracked.to_numpy(), independent.to_numpy(), rtol=0, atol=1e-12
        )
    else:
        tracked = book.tracked is None
    used = all(
        isclose(
            float(row.weight), float(submitted.loc[row.finalized_at, row.symbol]), abs_tol=1e-12
        )
        and row.decision_at == row.finalized_at + HOUR
        for row in book.capital_targets
    ) and {row.decision_at for row in book.capital_targets} == set(clocks)
    return (
        _check("xsec.members_ranks_target_bindings_and_timing", rebuilt, len(book.capital_targets)),
        _check(
            "xsec.independent_quintiles_and_sleeve_aggregation",
            sleeves,
            len(book.sleeves.weights),
        ),
        _check("xsec.independent_turnover_tracker", tracked, len(book.desired)),
        _check("xsec.capital_targets_use_tracked_book_at_close", used, len(book.capital_targets)),
    )


def _quote_checks(
    replay: CapitalReplay,
    references: Mapping[tuple[pd.Timestamp, str], Reference],
    cost: ScenarioCost,
    terms: ScenarioTerms,
) -> Check:
    """Independently derive every filled modeled quote from its completed reference bar."""
    half = Fraction(str(cost.spread_bps)) / 20000
    depth = Fraction(str(cost.per_side_quote_notional))
    tick = Fraction(str(terms.price_tick))
    step = Fraction(str(terms.quantity_step))
    valid = True
    for fill in replay.execution.fills:
        symbol = fill.admission.order.target.executable.symbol
        quote_at = fill.quote.observation.key.event_at
        reference = references.get((quote_at.floor("h") - HOUR, symbol))
        if reference is None:
            return _check("scenario.modeled_quotes_from_completed_references", False)
        close = Fraction(str(reference.close))
        bid = (close * (1 - half) // tick) * tick
        raw_ask = close * (1 + half) / tick
        ask = (raw_ask.numerator // raw_ask.denominator + (raw_ask.denominator != 1)) * tick
        size = (depth / ask // step) * step
        valid &= (
            reference.available_at <= quote_at
            and (Fraction(fill.quote.bid), Fraction(fill.quote.ask)) == (bid, ask)
            and Fraction(fill.quote.bid_size) == Fraction(fill.quote.ask_size) == size
        )
    return _check(
        "scenario.modeled_quotes_from_completed_references", valid, len(replay.execution.fills)
    )


def verify_scenario_route(
    replay: CapitalReplay,
    *,
    targets: tuple[CapitalTarget, ...],
    evidence: ScenarioEvidence,
    scenario: HistoricalScenario,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
    references: Mapping[tuple[pd.Timestamp, str], Reference],
    cost: ScenarioCost,
    terms: ScenarioTerms,
) -> VerificationReport:
    """Verify a modeled historical scenario replay without promoting it to observed execution."""
    if type(evidence) is not ScenarioEvidence or type(scenario) is not HistoricalScenario:
        raise ValueError("Expected typed scenario evidence and assumptions")
    financial = FinancialEvidence(
        evidence.ledger,
        evidence.checkpoint,
        evidence.instruments,
        CATALOG,
        evidence.records,
        evidence.execution,
        risk_policy,
        book_scope_id,
        valuation_times,
        funding_edges,
        scenario,
    )
    checks = (
        *_verified_finance(replay, targets, financial),
        _quote_checks(replay, references, cost, terms),
        _check(
            "scenario.no_verified_complete_funding_claim",
            replay.performance.complete_funding is None or not replay.reconciled_funding.unresolved,
        ),
    )
    report = _report(financial, "HISTORICAL_SCENARIO", "archived-predictions", checks, replay)
    return replace(
        report,
        limitations=(
            *report.limitations,
            "Modeled quotes, liquidity, latency, fees and funding valuation are assumptions.",
        ),
    )


def report_summary(report: VerificationReport) -> dict[str, object]:
    """Deterministic, compact rendering of a verifier report for evidence files."""
    return {
        "disposition": report.disposition,
        "route": report.scope.arm_id,
        "funding": report.funding,
        "checks": [[check.name, check.status, check.compared] for check in report.checks],
        "failed": [check.name for check in report.checks if check.status != "PASS"],
    }
