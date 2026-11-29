"""Coordinated C12 sizing, W9.5A IOC fills, funding recognition and account valuation."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction

import pandas as pd

from crypto_quant.accounting.capital_account import (
    AccountInstrument,
    AccountState,
    Holding,
    Lot,
    MarkEvidence,
    ReferenceMark,
    Reservation,
    RiskPolicy,
    fits_limits,
    limit_breaches,
    opening_quantity,
    valuation,
)
from crypto_quant.accounting.funding.actual_funding import (
    ActualFunding,
    ActualSettlement,
    FundingView,
    exposed_between,
)
from crypto_quant.accounting.funding.verified_funding import CoverageState
from crypto_quant.evaluation.account_equity import (
    AccountPerformance,
    EquitySample,
    summarize_account_equity,
)
from crypto_quant.execution.book_replay import DesiredRow, desired_stream_sha256
from crypto_quant.execution.executable_market import ZERO, execution_context
from crypto_quant.execution.fill_replay import (
    ActualFillReplay,
    ActualPositionHistory,
    ExecutionPolicy,
    PositionChange,
    Side,
    SimulatedFill,
    TargetPositionIntent,
    _ActualBook,
    _Execution,
    _shift,
)
from crypto_quant.execution.instruments import (
    CatalogRecord,
    InstrumentCatalog,
    InstrumentDecision,
    InstrumentIdentity,
)
from crypto_quant.provenance.observations import (
    provenance_id,
    require_identifier,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerCheckpoint

_F0 = Fraction(0)


@dataclass(frozen=True, slots=True)
class HistoricalScenario:
    """Explicit opt-in to modeled quote evidence and optional observed-funding-only economics."""

    scenario_id: str
    assume_unobserved_funding_zero: bool = False

    def __post_init__(self) -> None:
        require_identifier(self.scenario_id)
        if type(self.assume_unobserved_funding_zero) is not bool:
            raise ValueError("Expected an explicit missing-funding assumption")


@dataclass(frozen=True, slots=True)
class CapitalTarget:
    source_target_id: str
    symbol: str
    finalized_at: pd.Timestamp
    decision_at: pd.Timestamp
    weight: Fraction
    forced_exit: bool = False

    def __post_init__(self) -> None:
        require_identifier(self.source_target_id)
        require_identifier(self.symbol)
        for name in ("finalized_at", "decision_at"):
            object.__setattr__(self, name, utc_timestamp(getattr(self, name)))
        if self.finalized_at > self.decision_at or type(self.weight) is not Fraction:
            raise ValueError("Invalid causal capital target clock or exact weight")
        if type(self.forced_exit) is not bool or (self.forced_exit and self.weight != 0):
            raise ValueError("Forced exits must target zero weight")


def targets_from_c12(
    rows: Iterable[DesiredRow], *, expected_desired_sha256: str
) -> tuple[CapitalTarget, ...]:
    """Use C12 joint causal DesiredRows at their existing use clock and bind each row digest."""
    stream = tuple(rows)
    if desired_stream_sha256(stream) != expected_desired_sha256:
        raise ValueError("C12 desired stream digest differs from the caller pin")
    return tuple(
        CapitalTarget(
            desired_stream_sha256((row,)),
            row.symbol,
            row.finalized_at,
            row.use_at,
            Fraction(str(float(row.weight))),
        )
        for row in stream
    )


@dataclass(frozen=True, slots=True)
class SizingDecision:
    target: CapitalTarget
    account: AccountState
    classification: InstrumentDecision | None
    sizing_mark: ReferenceMark | None
    requested_quantity: Fraction | None
    admitted_target_quantity: Decimal | None
    reason: str

    @property
    def sizing_id(self) -> str:
        return provenance_id(
            {
                "schema": "W9_5B_SIZING_V1",
                "source_target_id": self.target.source_target_id,
                "symbol": self.target.symbol,
                "weight": str(self.target.weight),
                "finalized_ns": self.target.finalized_at.value,
                "cutoff_ns": self.target.decision_at.value,
                "forced_exit": self.target.forced_exit,
                "account_state": self.account.state_id,
                "classification": None
                if self.classification is None
                else self.classification.decision_id,
                "mark": None if self.sizing_mark is None else self.sizing_mark.receipt.binding_id,
                "requested": str(self.requested_quantity),
                "admitted": str(self.admitted_target_quantity),
                "reason": self.reason,
            }
        )


@dataclass(frozen=True, slots=True)
class FundingRecognition:
    recognized_at: pd.Timestamp
    settlement: ActualSettlement
    previous_amount: Fraction | None
    cash_delta: Fraction


@dataclass(frozen=True, slots=True)
class ReconciledSample:
    """Economic account state at one valuation clock, using the terminal evidence prefix.

    Fills, fees and reference marks are those usable at ``timestamp``. Funding cash is every
    terminally recognized settlement whose economic settlement clock is at or before
    ``timestamp``. This is a retrospective reconciliation, never decision-time knowledge.
    """

    timestamp: pd.Timestamp
    wallet: Fraction
    realized_pnl: Fraction
    fees: Fraction
    funding: Fraction
    unrealized_pnl: Fraction | None
    equity: Fraction | None
    gross: Fraction | None
    net: Fraction | None
    leverage: Fraction | None
    open_quantities: tuple[tuple[str, Fraction], ...]
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CapitalReplay:
    """Decision-time states stay as they were known; reconciliation is reported separately."""

    execution: ActualFillReplay
    sizing: tuple[SizingDecision, ...]
    timeline: tuple[AccountState, ...]
    valuations: tuple[AccountState, ...]
    funding_recognition: tuple[FundingRecognition, ...]
    reconciled_funding: FundingView
    reconciled: tuple[ReconciledSample, ...]
    decision_time_performance: AccountPerformance
    performance: AccountPerformance


class _Capital:
    def __init__(
        self,
        account_id: str,
        policy: RiskPolicy,
        execution: ExecutionPolicy,
        marks: MarkEvidence,
        instruments: tuple[AccountInstrument, ...],
        conditional_funding: bool = False,
    ) -> None:
        self.account_id = account_id
        self.policy = policy
        self.execution = execution
        self.marks = marks
        self.instruments = instruments
        self.conditional_funding = conditional_funding
        self.lots: dict[InstrumentIdentity, Lot] = {}
        self.wallet = Fraction(policy.initial_capital)
        self.realized = self.fees = self.observed_funding = _F0
        self.fill_head = account_id
        self.seen_fills: set[str] = set()
        self.funding_recognition: list[FundingRecognition] = []
        self.settlements: dict[str, ActualSettlement] = {}
        self.reservations: dict[InstrumentIdentity, Reservation] = {}

    def recognize(self, view: FundingView, cutoff: pd.Timestamp) -> None:
        current = {x.event.event_id: x for x in view.cashflows}
        if len(current) != len(view.cashflows) or not self.settlements.keys() <= current.keys():
            raise ValueError("Duplicate or disappearing funding cash event")
        for event_id, settlement in current.items():
            previous = self.settlements.get(event_id)
            if previous == settlement:
                continue
            if previous is not None and previous.ownership != settlement.ownership:
                raise ValueError("Funding correction cannot change actual economic ownership")
            before = None if previous is None else previous.amount
            self.funding_recognition.append(
                FundingRecognition(cutoff, settlement, before, settlement.amount - (before or _F0))
            )
        self.wallet += view.observed_cash - self.observed_funding
        self.observed_funding = view.observed_cash
        self.settlements = current

    def apply(self, change: PositionChange) -> None:
        fill = change.fill
        if fill.fill_id in self.seen_fills:
            raise ValueError("Duplicate actual fill")
        self.seen_fills.add(fill.fill_id)
        old = self.lots.get(change.instrument, Lot.flat())
        new, pnl = old.trade(Fraction(change.signed_filled_quantity), Fraction(fill.price))
        fee = Fraction(fill.fee)
        if (
            old.quantity != Fraction(change.pre_quantity)
            or new.quantity != Fraction(change.post_quantity)
            or fee < 0
            or fill.execution_classification.execution.record.settlement_asset
            != self.execution.settlement_asset
            or fill.execution_classification.execution.record.identity != change.instrument
        ):
            raise ValueError("Actual fill does not reconcile with account ownership or currency")
        self.lots[change.instrument] = new
        self.realized += pnl
        self.fees += fee
        self.wallet += pnl - fee
        self.fill_head = provenance_id({"previous": self.fill_head, "fill": fill.fill_id})

    def state(self, cutoff: pd.Timestamp, book: _ActualBook, funding: FundingView) -> AccountState:
        if (
            self.wallet
            != Fraction(self.policy.initial_capital)
            + self.realized
            + self.observed_funding
            - self.fees
        ):
            raise ValueError("Account cash conservation failed")
        holdings = tuple(
            Holding(
                row.instrument,
                lot,
                book.current(row.instrument)[1],
                self.marks.at(row, cutoff) if lot.quantity else None,
            )
            for row in self.instruments
            for lot in (self.lots.get(row.instrument, Lot.flat()),)
        )
        measured = valuation(holdings)
        observed = None if measured is None else self.wallet + measured[0]
        equity = None if funding.unresolved and not self.conditional_funding else observed
        gross, net = (None, None) if measured is None else measured[1:]
        used = None if gross is None else gross * Fraction(self.policy.initial_margin_fraction)
        reserves = tuple(sorted(self.reservations.values(), key=lambda row: row.target_id))
        reserved = sum((x.margin + x.fee for x in reserves), _F0)
        available = None if equity is None or used is None else equity - used - reserved
        leverage = None if equity is None or equity <= 0 or gross is None else gross / equity
        flags = []
        if funding.unresolved:
            flags.append("UNKNOWN_EXPOSED_FUNDING")
            if self.conditional_funding:
                flags.append("CONDITIONAL_OBSERVED_FUNDING_ONLY")
        if measured is None:
            flags.append("MISSING_MARK")
        if equity is not None and gross is not None and net is not None:
            if equity <= 0:
                flags.append("INSOLVENT")
            elif not fits_limits(equity, gross, net, self.policy):
                flags.append("MARGIN_BREACH")
            elif not fits_limits(equity, gross, net, self.policy, reserves):
                flags.append("RESERVATION_SHORTFALL")
        state_id = provenance_id(
            {
                "schema": "W9_5B_ACCOUNT_STATE_V1",
                "account": self.account_id,
                "cutoff_ns": cutoff.value,
                "fill_head": self.fill_head,
                "holdings": [
                    (
                        x.position_id,
                        str(x.lot.entry_price),
                        x.mark.receipt.binding_id if x.mark else None,
                    )
                    for x in holdings
                ],
                "funding": [
                    (x.receipt.binding_id, x.ownership.position_id, str(x.amount))
                    for x in funding.cashflows
                ],
                "coverage": [
                    (
                        x.scope.scope_id,
                        x.start_exclusive.value,
                        x.end_inclusive.value,
                        x.coverage.value,
                        x.exposed,
                        None if x.witness_receipt is None else x.witness_receipt.binding_id,
                    )
                    for x in funding.coverage
                ],
                "wallet": str(self.wallet),
                "reserves": [
                    (
                        x.target_id,
                        str(x.signed_notional),
                        str(x.gross_notional),
                        str(x.margin),
                        str(x.fee),
                    )
                    for x in reserves
                ],
            }
        )
        return AccountState(
            self.account_id,
            state_id,
            cutoff,
            self.execution.settlement_asset,
            Fraction(self.policy.initial_capital),
            holdings,
            self.wallet,
            self.realized,
            None if measured is None else measured[0],
            self.observed_funding,
            self.fees,
            observed,
            equity,
            gross,
            net,
            used,
            available,
            leverage,
            reserves,
            tuple(flags),
        )

    def risk_breaches(
        self,
        account: AccountState,
        binding: AccountInstrument,
        signed: Fraction,
        price: Fraction,
        fee: Fraction,
        mark: ReferenceMark | None,
    ) -> tuple[str, ...]:
        """Empty when the signed change is admissible against the shared account state.

        A strictly exposure-reducing change is always admissible, even when funding,
        valuation or solvency is unresolved. Any change that opens or increases exposure,
        including the opening leg of a reversal, needs resolved equity, a usable mark and
        every portfolio-wide limit after the change and the other outstanding reservations.
        """
        hold = next(x for x in account.holdings if x.instrument == binding.instrument)
        if hold.lot.quantity * signed <= 0 and abs(signed) <= abs(hold.lot.quantity):
            return ()
        if account.equity is None or account.gross is None or account.net is None:
            return ("UNRESOLVED_ACCOUNT_STATE",)
        blocking = tuple(x for x in account.flags if x in ("INSOLVENT", "MARGIN_BREACH"))
        if blocking:
            return blocking
        new, pnl = hold.lot.trade(signed, price)
        after = valuation(
            replace(x, lot=new, mark=mark) if x == hold else x for x in account.holdings
        )
        if after is None:
            return ("MISSING_MARK",)
        unrealized, gross, net = after
        return limit_breaches(
            account.wallet + pnl - fee + unrealized, gross, net, self.policy, account.reservations
        )


def _size(
    target: CapitalTarget,
    account: AccountState,
    binding: AccountInstrument,
    engine: _Execution,
    capital: _Capital,
) -> tuple[SizingDecision, Reservation | None]:
    now = target.decision_at
    classification = None
    terms = None
    mark = capital.marks.at(binding, now)
    try:
        classification = engine.catalog.resolve(binding.route, now, now)
        terms = engine._terms(classification, capital.execution)
    except ValueError:
        pass

    def row(reason: str, raw: Fraction | None = None, admitted: Decimal | None = None):
        return SizingDecision(target, account, classification, mark, raw, admitted, reason)

    if target.weight == 0:
        return row("submitted", _F0, ZERO), None
    # Weight targets size from complete decision-time equity. When only the observed
    # (known-cash) equity exists, the same rule may admit a pure reduction but never risk.
    reduction_only = account.equity is None
    equity = account.observed_equity if reduction_only else account.equity
    if equity is None:
        return row("unresolved_equity"), None
    if mark is None:
        return row("sizing_mark_unavailable"), None
    if terms is None:
        return row("instrument_or_constraints_unavailable"), None
    raw = target.weight * max(_F0, equity) / mark.price
    if equity <= 0:
        return row("nonpositive_equity", raw), None
    if abs(raw) >= 10**18:
        return row("target_outside_quantity_domain", raw), None
    # Round toward zero: rounding can never add exposure beyond the requested quantity.
    units = abs(raw) // Fraction(terms.quantity_step)
    quantity = Decimal(units if raw >= 0 else -units) * terms.quantity_step
    old = next(x.lot.quantity for x in account.holdings if x.instrument == binding.instrument)
    if reduction_only and not (Fraction(quantity) * old >= 0 and abs(quantity) <= abs(old)):
        return row("unresolved_equity", raw), None
    delta = Fraction(quantity) - old
    submitted = "submitted_reduction_only" if reduction_only else "submitted"
    if not delta:
        return row(submitted, raw, quantity), None
    fee = abs(delta) * mark.price * Fraction(capital.execution.synthetic_fee_bps) / 10000
    breaches = capital.risk_breaches(account, binding, delta, mark.price, fee, mark)
    if breaches:
        return row("risk_at_sizing:" + "+".join(breaches), raw), None
    result = row(submitted, raw, quantity)
    opening = opening_quantity(old, Fraction(quantity))
    if not opening:
        return result, None
    # The IOC closes carried exposure before any opposite exposure exists, so only the gross
    # increase at full execution needs margin; the net move is reserved in full.
    gross_increase = max(_F0, abs(Fraction(quantity)) - abs(old)) * mark.price
    margin = gross_increase * Fraction(capital.policy.initial_margin_fraction)
    reserve = Reservation(result.sizing_id, delta * mark.price, gross_increase, margin, fee)
    assert account.equity is not None and account.gross is not None and account.net is not None
    # The reservation must fit beside every other outstanding order on the current holdings.
    breaches = limit_breaches(
        account.equity, account.gross, account.net, capital.policy, (*account.reservations, reserve)
    )
    if breaches:
        return row("insufficient_reservable_margin:" + "+".join(breaches), raw), None
    return result, reserve


def _ordered_targets(
    targets: Iterable[CapitalTarget],
    instruments: Mapping[str, AccountInstrument],
    start: pd.Timestamp,
    end: pd.Timestamp,
    execution: ExecutionPolicy,
) -> dict[pd.Timestamp, list[CapitalTarget]]:
    groups: dict[pd.Timestamp, list[CapitalTarget]] = defaultdict(list)
    seen: set[str] = set()
    last: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    rows = tuple(targets)
    if any(type(x) is not CapitalTarget for x in rows):
        raise ValueError("Expected typed capital target rows")
    for target in sorted(rows, key=lambda x: (x.decision_at, x.symbol, x.source_target_id)):
        pair = last.get(target.symbol)
        if (
            target.symbol not in instruments
            or target.source_target_id in seen
            or target.finalized_at < start
            or _shift(target.decision_at, execution.latency_ns + execution.quote_wait_ns) > end
            or (
                pair is not None
                and (target.finalized_at <= pair[0] or target.decision_at == pair[1])
            )
        ):
            raise ValueError("Conflicting or out-of-range capital target")
        seen.add(target.source_target_id)
        last[target.symbol] = target.finalized_at, target.decision_at
        groups[target.decision_at].append(target)
    return groups


def replay_capital_account(
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    *,
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    targets: Iterable[CapitalTarget],
    instruments: Mapping[str, AccountInstrument],
    execution_policy: ExecutionPolicy,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
    scenario: HistoricalScenario | None = None,
) -> CapitalReplay:
    """Make decisions against information known at each cutoff, then execute through W9.5A."""
    if (
        type(ledger) is not CaptureLedger
        or type(execution_policy) is not ExecutionPolicy
        or (type(risk_policy) is not RiskPolicy)
    ):
        raise ValueError("Expected authenticated capture and typed execution and risk policies")
    if scenario is not None and type(scenario) is not HistoricalScenario:
        raise ValueError("Expected a typed historical scenario")
    require_identifier(book_scope_id)
    times = tuple(map(utc_timestamp, valuation_times))
    if len(times) < 2 or times != tuple(sorted(set(times))):
        raise ValueError("Valuations require strictly increasing UTC start and terminal clocks")
    start, end = times[0], times[-1]
    roster = dict(instruments)
    if not roster or any(type(x) is not AccountInstrument for x in roster.values()):
        raise ValueError("Expected a nonempty roster of typed account instruments")
    for symbol in roster:
        require_identifier(symbol)
    bindings = tuple(roster[k] for k in sorted(roster))
    scopes = {x.instrument: x.funding_scope for x in bindings}
    if len(scopes) != len(bindings):
        raise ValueError("A single account cannot duplicate an executable lifecycle")
    groups = _ordered_targets(targets, roster, start, end, execution_policy)
    snapshot = ledger.open_snapshot(checkpoint)
    snapshot.require_coverage(end)
    catalog = InstrumentCatalog(snapshot, catalog_source_id, catalog_records)
    funding = ActualFunding(catalog, scopes, start, funding_edges, end)
    marks = MarkEvidence(
        catalog, execution_policy.settlement_asset, risk_policy.maximum_mark_age_ns
    )
    account_id = provenance_id(
        {
            "schema": "W9_5B_CAPITAL_ACCOUNT_V1",
            "ledger": ledger.trust.ledger_id,
            "clock": ledger.trust.clock_id,
            "scope": book_scope_id,
            "start_ns": start.value,
            "policy": risk_policy.policy_id,
            "execution": execution_policy.policy_id,
            "catalog": catalog_source_id,
            **(
                {}
                if scenario is None
                else {
                    "scenario": [
                        scenario.scenario_id,
                        scenario.assume_unobserved_funding_zero,
                    ]
                }
            ),
            "roster": [
                (
                    symbol,
                    row.route.signal.instrument_id,
                    row.instrument.instrument_id,
                    row.mark_source_id,
                    row.funding_scope.scope_id,
                )
                for symbol, row in sorted(roster.items())
            ],
        }
    )
    book = _ActualBook(account_id)
    engine = _Execution(
        catalog, book, scenario_id=None if scenario is None else scenario.scenario_id
    )
    conditional = scenario is not None and scenario.assume_unobserved_funding_zero
    capital = _Capital(account_id, risk_policy, execution_policy, marks, bindings, conditional)
    return _coordinate(
        book, engine, capital, funding, times, funding_edges, groups, roster, checkpoint
    )


def _valuation_clocks(
    capital: _Capital, start: pd.Timestamp, end: pd.Timestamp
) -> set[pd.Timestamp]:
    snapshot = capital.marks.catalog.snapshot
    scopes = {(x.mark_source_id, x.instrument.instrument_id) for x in capital.instruments}
    clocks = set()
    for source in {s for s, _ in scopes}:
        for key in snapshot.observation_keys(source):
            if (source, key.instrument_id) not in scopes:
                continue
            expires = key.event_at.value + capital.policy.maximum_mark_age_ns + 1
            for row in snapshot.received_history(key, end):
                ingested = row.ingested_at
                if ingested is None:
                    continue
                if start <= ingested <= end:
                    clocks.add(ingested)
                if max(start.value, ingested.value) <= expires <= end.value:
                    clocks.add(pd.Timestamp(expires, unit="ns", tz="UTC"))
    return clocks


def _coordinate(
    book: _ActualBook,
    engine: _Execution,
    capital: _Capital,
    funding: ActualFunding,
    times: tuple[pd.Timestamp, ...],
    edges: tuple[pd.Timestamp, ...],
    groups: Mapping[pd.Timestamp, list[CapitalTarget]],
    roster: Mapping[str, AccountInstrument],
    checkpoint: LedgerCheckpoint,
) -> CapitalReplay:
    policy = capital.execution
    duration = policy.latency_ns + policy.quote_wait_ns
    start, end = times[0], times[-1]
    clocks = set(times) | set(edges) | set(groups) | set(funding.recognition_clocks)
    sample_clocks = set(times)
    clocks.update(_shift(decision, duration) for decision in groups)
    clocks.update(_valuation_clocks(capital, start, end))
    instruments = tuple(x.instrument for x in capital.instruments)

    def history(cutoff: pd.Timestamp) -> ActualPositionHistory:
        return ActualPositionHistory(book.book_id, start, cutoff, instruments, tuple(book.changes))

    attempts: dict[pd.Timestamp, list[tuple[TargetPositionIntent, AccountInstrument]]] = (
        defaultdict(list)
    )
    sizing: list[SizingDecision] = []
    submitted: list[TargetPositionIntent] = []
    states: list[AccountState] = []
    valuations: list[AccountState] = []
    funding_view: FundingView | None = None
    with execution_context():
        for cutoff in sorted(clocks):
            funding_view = funding.at(history(cutoff), cutoff)
            capital.recognize(funding_view, cutoff)
            if cutoff == start:
                valuations.append(capital.state(cutoff, book, funding_view))

            for target in groups.get(cutoff, ()):
                binding = roster[target.symbol]
                engine.cancel_pending(binding.instrument, cutoff)
                capital.reservations.pop(binding.instrument, None)
                state = capital.state(cutoff, book, funding_view)
                decision, reserve = _size(target, state, binding, engine, capital)
                sizing.append(decision)
                if decision.admitted_target_quantity is None:
                    continue
                intent = TargetPositionIntent(
                    decision.sizing_id,
                    binding.route,
                    target.finalized_at,
                    cutoff,
                    decision.admitted_target_quantity,
                    target.forced_exit,
                )
                engine.submit(intent, policy)
                submitted.append(intent)
                if binding.instrument in engine.pending:
                    attempts[_shift(cutoff, duration)].append((intent, binding))
                    if reserve is not None:
                        capital.reservations[binding.instrument] = reserve

            ordered_attempts = sorted(attempts.pop(cutoff, ()), key=lambda pair: pair[0].target_id)
            for intent, binding in ordered_attempts:
                active = engine.pending.get(binding.instrument)
                if active is None or active.order.target != intent:
                    continue
                capital.reservations.pop(binding.instrument, None)
                at_fill = capital.state(cutoff, book, funding_view)

                def gate(
                    fill: SimulatedFill,
                    binding: AccountInstrument = binding,
                    cutoff: pd.Timestamp = cutoff,
                    at_fill: AccountState = at_fill,
                ) -> str | None:
                    # Recheck the actual IOC quantity, modeled price and fee before the
                    # fill consumes liquidity or changes inventory.
                    quantity = Fraction(fill.quantity)
                    signed = quantity if fill.admission.order.side is Side.BUY else -quantity
                    mark = capital.marks.at(binding, cutoff)
                    breaches = capital.risk_breaches(
                        at_fill, binding, signed, Fraction(fill.price), Fraction(fill.fee), mark
                    )
                    return "risk_at_execution:" + "+".join(breaches) if breaches else None

                change = engine.execute(intent, gate)
                if change is not None:
                    capital.apply(change)
                    states.append(capital.state(cutoff, book, funding_view))
            state = capital.state(cutoff, book, funding_view)
            if not states or states[-1].state_id != state.state_id:
                states.append(state)
            if cutoff != start and cutoff in sample_clocks:
                valuations.append(state)
    if engine.pending or capital.reservations:
        raise ValueError("Capital replay ended with a pending order or reservation")
    execution = ActualFillReplay(
        tuple(engine.results[x.target_id] for x in submitted), history(end), checkpoint
    )
    terminal = valuations[-1]
    assert funding_view is not None
    reconciled = _reconcile(capital, execution.history, funding_view, times)
    final = reconciled[-1]
    if final.wallet != terminal.wallet or (
        terminal.equity is not None and final.equity != terminal.equity
    ):
        raise ValueError("Terminal reconciliation differs from the terminal account state")
    insolvent = any("INSOLVENT" in x.flags for x in states) or any(
        "INSOLVENT" in x.flags for x in reconciled
    )
    unresolved_sizing = sum(row.admitted_target_quantity is None for row in sizing)

    def summary(samples: Iterable[EquitySample], complete: bool) -> AccountPerformance:
        performance = summarize_account_equity(
            samples,
            fills=execution.fills,
            orders=execution.orders,
            observed_funding=terminal.observed_funding,
            funding_complete=complete or capital.conditional_funding,
            terminal_cash=terminal.wallet,
            extra_unresolved_orders=unresolved_sizing,
            admissible=not insolvent,
        )
        return (
            replace(performance, complete_funding=None)
            if capital.conditional_funding
            else performance
        )

    decision = summary(
        (EquitySample(x.cutoff, x.equity, x.gross, x.leverage) for x in valuations),
        not any("UNKNOWN_EXPOSED_FUNDING" in x.flags for x in valuations),
    )
    performance = summary(
        (EquitySample(x.timestamp, x.equity, x.gross, x.leverage) for x in reconciled),
        not any("UNKNOWN_EXPOSED_FUNDING" in x.flags for x in reconciled),
    )
    return CapitalReplay(
        execution,
        tuple(sizing),
        tuple(states),
        tuple(valuations),
        tuple(capital.funding_recognition),
        funding_view,
        reconciled,
        decision,
        performance,
    )


def _reconcile(
    capital: _Capital,
    history: ActualPositionHistory,
    final: FundingView,
    times: tuple[pd.Timestamp, ...],
) -> tuple[ReconciledSample, ...]:
    """Recompute each valuation clock from actual fills and terminal funding evidence."""
    identities = {x.instrument.instrument_id: x.instrument for x in capital.instruments}
    initial = Fraction(capital.policy.initial_capital)
    rows = []
    for stamp in times:
        lots: dict[InstrumentIdentity, Lot] = {}
        realized = fees = _F0
        for change in history.changes:
            if change.fill.executed_at > stamp:
                break
            old = lots.get(change.instrument, Lot.flat())
            lots[change.instrument], pnl = old.trade(
                Fraction(change.signed_filled_quantity), Fraction(change.fill.price)
            )
            realized += pnl
            fees += Fraction(change.fill.fee)
        funding = sum((x.amount for x in final.cashflows if x.event.settlement_at <= stamp), _F0)
        unresolved = any(
            row.coverage is CoverageState.UNKNOWN
            and row.start_exclusive < stamp
            and exposed_between(
                history,
                identities[row.scope.instrument_id],
                row.start_exclusive,
                min(row.end_inclusive, stamp),
            )
            for row in final.coverage
        )
        holdings = tuple(
            Holding(row.instrument, lot, "", capital.marks.at(row, stamp) if lot.quantity else None)
            for row in capital.instruments
            for lot in (lots.get(row.instrument, Lot.flat()),)
        )
        measured = valuation(holdings)
        wallet = initial + realized - fees + funding
        unrealized, gross, net = (None, None, None) if measured is None else measured
        funding_disqualifies = unresolved and not capital.conditional_funding
        equity = None if funding_disqualifies or unrealized is None else wallet + unrealized
        leverage = None if equity is None or equity <= 0 or gross is None else gross / equity
        flags = [
            flag
            for flag, on in (
                ("UNKNOWN_EXPOSED_FUNDING", unresolved),
                ("CONDITIONAL_OBSERVED_FUNDING_ONLY", unresolved and capital.conditional_funding),
                ("MISSING_MARK", measured is None),
                ("INSOLVENT", equity is not None and equity <= 0),
            )
            if on
        ]
        rows.append(
            ReconciledSample(
                stamp,
                wallet,
                realized,
                fees,
                funding,
                unrealized,
                equity,
                gross,
                net,
                leverage,
                tuple(
                    (x.instrument.instrument_id, x.lot.quantity) for x in holdings if x.lot.quantity
                ),
                tuple(flags),
            )
        )
    return tuple(rows)
