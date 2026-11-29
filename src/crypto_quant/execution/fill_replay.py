"""Opt-in canonical execution book for bounded IOC fills and actual inventory."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

import pandas as pd

from crypto_quant.execution.executable_market import (
    ZERO,
    EvidenceIndex,
    ExecutableQuote,
    ExecutionTerms,
    check_decimal,
    decimal_text,
    execution_context,
    floor_step,
)
from crypto_quant.execution.instruments import (
    CatalogRecord,
    InstrumentCatalog,
    InstrumentDecision,
    InstrumentIdentity,
    InstrumentRoute,
)
from crypto_quant.provenance.observations import (
    ObservationKey,
    ObservationVersion,
    provenance_id,
    require_identifier,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerCheckpoint

_BPS = Decimal(10000)


def _identity(schema: str, *parts: str | int | bool | None) -> str:
    return provenance_id({"schema": schema, "parts": parts})


def _shift(stamp: pd.Timestamp, ns: int) -> pd.Timestamp:
    return utc_timestamp(pd.Timestamp(stamp.value + ns, unit="ns", tz="UTC"))


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(StrEnum):
    NO_CHANGE = "NO_CHANGE"
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """Synthetic execution/fee parameters with an explicit displayed-liquidity model."""

    specification_source_id: str
    settlement_asset: str
    latency_ns: int
    quote_wait_ns: int
    maximum_quote_age_ns: int
    adverse_slippage_bps: Decimal
    synthetic_fee_bps: Decimal
    fee_assumption_id: str
    policy_id: str = field(init=False)

    def __post_init__(self) -> None:
        for value in (self.specification_source_id, self.settlement_asset, self.fee_assumption_id):
            require_identifier(value)
        for ns in (self.latency_ns, self.quote_wait_ns, self.maximum_quote_age_ns):
            if type(ns) is not int or not 0 <= ns < 2**63:
                raise ValueError("Expected bounded, nonnegative nanoseconds")
        for bps in (self.adverse_slippage_bps, self.synthetic_fee_bps):
            check_decimal(bps, ZERO)
            if bps >= _BPS:
                raise ValueError("Adverse slippage and synthetic fees must each be below 100%")
        object.__setattr__(
            self,
            "policy_id",
            _identity(
                "W9_5A_BOUNDED_IOC_POLICY_V1",
                self.specification_source_id,
                self.settlement_asset,
                self.latency_ns,
                self.quote_wait_ns,
                self.maximum_quote_age_ns,
                decimal_text(self.adverse_slippage_bps),
                decimal_text(self.synthetic_fee_bps),
                self.fee_assumption_id,
            ),
        )


@dataclass(frozen=True, slots=True)
class TargetPositionIntent:
    """Caller-sized absolute base quantity, bound to an upstream target identity."""

    source_target_id: str
    route: InstrumentRoute
    finalized_at: pd.Timestamp
    submitted_at: pd.Timestamp
    target_quantity: Decimal
    forced_exit: bool = False
    target_id: str = field(init=False)

    def __post_init__(self) -> None:
        require_identifier(self.source_target_id)
        executable = self.executable
        finalized_at, submitted_at = (
            utc_timestamp(self.finalized_at),
            utc_timestamp(self.submitted_at),
        )
        if submitted_at < finalized_at:
            raise ValueError("Submission cannot predate target finalization")
        check_decimal(self.target_quantity)
        if type(self.forced_exit) is not bool or (
            self.forced_exit and self.target_quantity != ZERO
        ):
            raise ValueError("A forced exit must target zero base quantity")
        object.__setattr__(self, "finalized_at", finalized_at)
        object.__setattr__(self, "submitted_at", submitted_at)
        object.__setattr__(
            self,
            "target_id",
            _identity(
                "W9_5A_TARGET_POSITION_V1",
                self.source_target_id,
                self.route.signal.instrument_id,
                executable.instrument_id,
                finalized_at.value,
                submitted_at.value,
                decimal_text(self.target_quantity),
                self.forced_exit,
            ),
        )

    @property
    def executable(self) -> InstrumentIdentity:
        if type(self.route) is not InstrumentRoute or self.route.execution is None:
            raise ValueError("A target requires a pinned executable instrument lifecycle")
        return self.route.execution


@dataclass(frozen=True, slots=True)
class OrderIntent:
    target: TargetPositionIntent
    policy: ExecutionPolicy
    previous_position_id: str
    earliest_execution_at: pd.Timestamp
    attempt_at: pd.Timestamp
    side: Side | None
    requested_quantity: Decimal

    @property
    def order_id(self) -> str:
        return _identity(
            "W9_5A_ORDER_INTENT_V1",
            self.target.target_id,
            self.policy.policy_id,
            self.previous_position_id,
            self.earliest_execution_at.value,
            self.attempt_at.value,
            self.side,
            decimal_text(self.requested_quantity),
        )


@dataclass(frozen=True, slots=True)
class OrderAdmission:
    order: OrderIntent
    target_classification: InstrumentDecision
    submission_classification: InstrumentDecision
    terms: ExecutionTerms
    rounded_quantity: Decimal

    @property
    def admitted_quantity(self) -> Decimal:
        return (
            self.rounded_quantity if self.rounded_quantity >= self.terms.minimum_quantity else ZERO
        )

    @property
    def admission_id(self) -> str:
        return _identity(
            "W9_5A_ORDER_ADMISSION_V1",
            self.order.order_id,
            self.target_classification.decision_id,
            self.submission_classification.decision_id,
            self.terms.observation.binding_id,
            decimal_text(self.rounded_quantity),
            decimal_text(self.admitted_quantity),
        )


@dataclass(frozen=True, slots=True)
class SimulatedFill:
    admission: OrderAdmission
    execution_classification: InstrumentDecision
    quote: ExecutableQuote
    executed_at: pd.Timestamp
    quantity: Decimal
    price: Decimal
    reference_midpoint: Decimal
    notional: Decimal
    fee: Decimal
    spread_cost: Decimal
    additional_slippage_cost: Decimal
    execution_shortfall: Decimal

    @property
    def fill_id(self) -> str:
        return _identity(
            "W9_5A_SIMULATED_FILL_V1",
            self.admission.admission_id,
            self.execution_classification.decision_id,
            self.quote.observation.binding_id,
            self.executed_at.value,
            *(
                decimal_text(x)
                for x in (
                    self.quantity,
                    self.price,
                    self.reference_midpoint,
                    self.notional,
                    self.fee,
                    self.spread_cost,
                    self.additional_slippage_cost,
                    self.execution_shortfall,
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class OrderResult:
    order: OrderIntent
    status: OrderStatus
    reason: str
    completed_at: pd.Timestamp
    residual_quantity: Decimal
    admission: OrderAdmission | None = None
    market_observation: ObservationVersion | None = None
    fill: SimulatedFill | None = None

    @property
    def unfilled_admitted_quantity(self) -> Decimal | None:
        """Admitted quantity left over, exclusive of target sizing and order rounding."""
        if self.admission is None:
            return None
        with execution_context():
            return self.admission.admitted_quantity - (
                ZERO if self.fill is None else self.fill.quantity
            )

    @property
    def result_id(self) -> str:
        return _identity(
            "W9_5A_ORDER_RESULT_V1",
            self.order.order_id,
            self.status,
            self.reason,
            self.completed_at.value,
            decimal_text(self.residual_quantity),
            None if self.admission is None else self.admission.admission_id,
            None if self.market_observation is None else self.market_observation.binding_id,
            None if self.fill is None else self.fill.fill_id,
        )


@dataclass(frozen=True, slots=True)
class PositionChange:
    fill: SimulatedFill
    pre_quantity: Decimal
    signed_filled_quantity: Decimal
    post_quantity: Decimal
    pre_position_id: str
    post_position_id: str

    @property
    def instrument(self) -> InstrumentIdentity:
        return self.fill.admission.order.target.executable


@dataclass(frozen=True, slots=True)
class PositionOwnership:
    """Quantity at settlement, before all fills at the same timestamp."""

    instrument: InstrumentIdentity
    settlement_at: pd.Timestamp
    quantity: Decimal
    position_id: str


def _flat_id(book_id: str, instrument: InstrumentIdentity) -> str:
    return _identity("W9_5A_FLAT_POSITION_V1", book_id, instrument.instrument_id)


@dataclass(frozen=True, slots=True)
class ActualPositionHistory:
    book_id: str
    start_at: pd.Timestamp
    through: pd.Timestamp
    instruments: tuple[InstrumentIdentity, ...]
    changes: tuple[PositionChange, ...]
    # Per-instrument chronological index, a pure function of the immutable change tuple.
    _index: dict[InstrumentIdentity, tuple[list[pd.Timestamp], list[PositionChange]]] | None = (
        field(init=False, repr=False, compare=False)
    )

    _members: frozenset[InstrumentIdentity] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", None)
        object.__setattr__(self, "_members", frozenset(self.instruments))

    def _chronological(
        self,
    ) -> dict[InstrumentIdentity, tuple[list[pd.Timestamp], list[PositionChange]]] | None:
        """Index changes by instrument when execution clocks never decrease, else decline."""
        if self._index is None:
            index: dict[InstrumentIdentity, tuple[list[pd.Timestamp], list[PositionChange]]] = {}
            previous = None
            for change in self.changes:
                at = change.fill.executed_at
                if previous is not None and at < previous:
                    object.__setattr__(self, "_index", {})
                    return None
                previous = at
                times, rows = index.setdefault(change.instrument, ([], []))
                times.append(at)
                rows.append(change)
            object.__setattr__(self, "_index", index)
        return self._index if self._index or not self.changes else None

    def changes_between(
        self, instrument: InstrumentIdentity, start: pd.Timestamp, end: pd.Timestamp
    ) -> tuple[PositionChange, ...]:
        """Changes of one instrument executed strictly inside ``(start, end)``, in book order."""
        index = self._chronological()
        if index is None:
            return tuple(
                change
                for change in self.changes
                if change.instrument == instrument and start < change.fill.executed_at < end
            )
        times, rows = index.get(instrument, ([], []))
        return tuple(rows[bisect_right(times, start) : bisect_left(times, end)])

    def position_before(
        self, instrument: InstrumentIdentity, settlement_at: pd.Timestamp
    ) -> PositionOwnership:
        stamp = utc_timestamp(settlement_at)
        index = self._chronological()
        known = instrument in self.instruments if index is None else instrument in self._members
        if not known or not self.start_at <= stamp <= self.through:
            raise ValueError("Settlement query is outside the declared actual-position history")
        if index is None:
            for change in reversed(self.changes):
                if change.instrument == instrument and change.fill.executed_at < stamp:
                    return PositionOwnership(
                        instrument, stamp, change.post_quantity, change.post_position_id
                    )
        else:
            times, rows = index.get(instrument, ([], []))
            last = bisect_left(times, stamp) - 1
            if last >= 0:
                change = rows[last]
                return PositionOwnership(
                    instrument, stamp, change.post_quantity, change.post_position_id
                )
        return PositionOwnership(instrument, stamp, ZERO, _flat_id(self.book_id, instrument))


@dataclass(frozen=True, slots=True)
class ActualFillReplay:
    """Canonical fill book. Legacy interval accounting requires a distinct book type."""

    orders: tuple[OrderResult, ...]
    history: ActualPositionHistory
    checkpoint: LedgerCheckpoint

    @property
    def fills(self) -> tuple[SimulatedFill, ...]:
        return tuple(change.fill for change in self.history.changes)


class _ActualBook:
    def __init__(self, book_id: str) -> None:
        self.book_id = book_id
        self.changes: list[PositionChange] = []
        self._current: dict[InstrumentIdentity, PositionChange] = {}

    def current(self, instrument: InstrumentIdentity) -> tuple[Decimal, str]:
        previous = self._current.get(instrument)
        if previous is None:
            return ZERO, _flat_id(self.book_id, instrument)
        return previous.post_quantity, previous.post_position_id

    def apply(self, fill: SimulatedFill) -> None:
        order = fill.admission.order
        instrument = order.target.executable
        pre, pre_id = self.current(instrument)
        if order.previous_position_id != pre_id:
            raise ValueError("Fill was sized against a different actual position")
        signed = fill.quantity if order.side is Side.BUY else -fill.quantity
        post = pre + signed
        post_id = _identity("W9_5A_FILLED_POSITION_V1", pre_id, fill.fill_id, decimal_text(post))
        change = PositionChange(fill, pre, signed, post, pre_id, post_id)
        self.changes.append(change)
        self._current[instrument] = change


def _finish(
    order: OrderIntent,
    status: OrderStatus,
    reason: str,
    at: pd.Timestamp,
    admission: OrderAdmission | None = None,
    market: ObservationVersion | None = None,
    fill: SimulatedFill | None = None,
) -> OrderResult:
    residual = order.requested_quantity - (ZERO if fill is None else fill.quantity)
    return OrderResult(order, status, reason, at, residual, admission, market, fill)


def _same_route(left: InstrumentDecision, right: InstrumentDecision) -> bool:
    return all(
        a == b
        for a, b in (
            (left.signal.record.record_id, right.signal.record.record_id),
            (left.execution.record.record_id, right.execution.record.record_id),
            (left.mapping.record.record_id, right.mapping.record.record_id),
        )
    )


class _Execution:
    def __init__(
        self,
        catalog: InstrumentCatalog,
        book: _ActualBook,
        *,
        scenario_id: str | None = None,
    ) -> None:
        self.catalog = catalog
        self.scenario_id = scenario_id
        self.book = book
        self.evidence = EvidenceIndex(catalog.snapshot)
        self.pending: dict[InstrumentIdentity, OrderAdmission] = {}
        self.latest_target: dict[InstrumentIdentity, pd.Timestamp] = {}
        self.results: dict[str, OrderResult] = {}
        self.consumption: dict[tuple[ObservationKey, Side], tuple[str, Decimal]] = {}

    def _terms(self, decision: InstrumentDecision, policy: ExecutionPolicy) -> ExecutionTerms:
        metadata = decision.execution.record
        if policy.settlement_asset != metadata.settlement_asset:
            raise ValueError("Execution terms have a different settlement currency")
        version = self.evidence.latest(
            policy.specification_source_id,
            metadata.scope_id,
            decision.cutoff,
            earliest_ns=metadata.valid_from.value,
        )
        if version is None:
            raise ValueError("Missing authenticated execution constraints")
        return ExecutionTerms.from_receipt(
            self.catalog.snapshot, version, metadata, scenario_id=self.scenario_id
        )

    def submit(self, target: TargetPositionIntent, policy: ExecutionPolicy) -> None:
        identity, now = target.executable, target.submitted_at
        eligible = _shift(now, policy.latency_ns)
        attempt = _shift(eligible, policy.quote_wait_ns)
        previous, previous_id = self.book.current(identity)
        delta = target.target_quantity - previous
        side = Side.BUY if delta > ZERO else Side.SELL if delta < ZERO else None
        order = OrderIntent(target, policy, previous_id, eligible, attempt, side, abs(delta))

        last = self.latest_target.get(identity)
        if last is not None and target.finalized_at < last:
            self.results[target.target_id] = _finish(order, OrderStatus.CANCELED, "superseded", now)
            return
        self.latest_target[identity] = target.finalized_at
        self.cancel_pending(identity, now)
        if side is None:
            self.results[target.target_id] = _finish(
                order, OrderStatus.NO_CHANGE, "already_at_target", now
            )
            return

        try:
            decision = self.catalog.resolve(target.route, target.finalized_at, target.finalized_at)
            submission = self.catalog.resolve(target.route, now, now)
            if not _same_route(decision, submission):
                raise ValueError("Target and submission use different instrument terms")
            terms = self._terms(submission, policy)
        except ValueError:
            self.results[target.target_id] = _finish(
                order, OrderStatus.UNAVAILABLE, "instrument_or_constraints_unavailable", now
            )
            return

        cap = terms.maximum_quantity
        quantity = floor_step(
            abs(delta) if cap is None else min(abs(delta), cap), terms.quantity_step
        )
        admission = OrderAdmission(order, decision, submission, terms, quantity)
        if admission.admitted_quantity == ZERO:
            self.results[target.target_id] = _finish(
                order, OrderStatus.REJECTED, "below_minimum_quantity", now, admission
            )
        else:
            self.pending[identity] = admission

    def cancel_pending(self, instrument: InstrumentIdentity, now: pd.Timestamp) -> None:
        pending = self.pending.pop(instrument, None)
        if pending is not None:
            self.results[pending.order.target.target_id] = _finish(
                pending.order, OrderStatus.CANCELED, "superseded", now, pending
            )

    def execute(
        self,
        target: TargetPositionIntent,
        admit_fill: Callable[[SimulatedFill], str | None] | None = None,
    ) -> PositionChange | None:
        """Offer the IOC candidate to an optional risk gate before consuming liquidity."""
        admission = self.pending.get(target.executable)
        if admission is None or admission.order.target != target:
            return None
        del self.pending[target.executable]
        result = self._attempt(admission, admit_fill)
        self.results[target.target_id] = result
        if result.fill is not None:
            self.book.apply(result.fill)
            return self.book.changes[-1]
        return None

    def _attempt(
        self,
        admission: OrderAdmission,
        admit_fill: Callable[[SimulatedFill], str | None] | None,
    ) -> OrderResult:
        order, terms = admission.order, admission.terms
        target, policy, at = order.target, order.policy, order.attempt_at
        side = order.side
        assert side is not None
        market: ObservationVersion | None = None

        def finish(
            status: OrderStatus, reason: str, fill: SimulatedFill | None = None
        ) -> OrderResult:
            return _finish(order, status, reason, at, admission, market, fill)

        try:
            execution = self.catalog.resolve(target.route, at, at)
            if (
                not _same_route(admission.submission_classification, execution)
                or self._terms(execution, policy).observation.binding_id
                != terms.observation.binding_id
            ):
                raise ValueError("The admitted terms changed before the IOC attempt")
        except ValueError:
            return finish(OrderStatus.UNAVAILABLE, "instrument_or_constraints_unavailable")

        metadata = execution.execution.record
        market = self.evidence.latest(
            metadata.market_source_id,
            metadata.scope_id,
            at,
            earliest_ns=max(
                order.earliest_execution_at.value, at.value - policy.maximum_quote_age_ns
            ),
        )
        if market is None:
            return finish(OrderStatus.UNAVAILABLE, "no_fresh_executable_quote")
        try:
            quote_classification = self.catalog.resolve(target.route, market.key.event_at, at)
            if not _same_route(execution, quote_classification):
                raise ValueError("Quote event does not resolve to the admitted temporal terms")
        except ValueError:
            return finish(OrderStatus.UNAVAILABLE, "quote_lifecycle_unavailable")
        try:
            quote = ExecutableQuote.from_receipt(
                self.catalog.snapshot, market, scenario_id=self.scenario_id
            )
        except ValueError:
            return finish(OrderStatus.UNAVAILABLE, "invalid_quote")

        tick, step = terms.tick_size, terms.quantity_step
        if floor_step(quote.bid, tick) != quote.bid or floor_step(quote.ask, tick) != quote.ask:
            return finish(OrderStatus.UNAVAILABLE, "off_tick_quote")
        buy = side is Side.BUY
        touch, size = (quote.ask, quote.ask_size) if buy else (quote.bid, quote.bid_size)
        if admission.admitted_quantity * touch < terms.minimum_notional:
            return finish(OrderStatus.REJECTED, "below_minimum_notional")

        liquidity_key = market.key, side
        used_binding, used = self.consumption.get(liquidity_key, (market.binding_id, ZERO))
        available = max(ZERO, size - used) if used_binding == market.binding_id else ZERO
        quantity = floor_step(min(admission.admitted_quantity, available), step)
        if quantity < terms.minimum_quantity:
            return finish(OrderStatus.CANCELED, "no_executable_quantity")
        sign = Decimal(1 if buy else -1)
        slipped = touch * (Decimal(1) + sign * policy.adverse_slippage_bps / _BPS)
        price = floor_step(slipped, tick)
        if buy and price < slipped:
            price += tick
        if price <= ZERO:
            return finish(OrderStatus.REJECTED, "invalid_modeled_price")
        if admission.admitted_quantity * price < terms.minimum_notional:
            return finish(OrderStatus.REJECTED, "below_minimum_at_modeled_price")

        notional = quantity * price
        if min(notional, quantity * touch) < terms.minimum_notional:
            return finish(OrderStatus.CANCELED, "partial_below_minimum_notional")
        midpoint = (quote.bid + quote.ask) / 2
        spread = sign * (touch - midpoint) * quantity
        slippage = sign * (price - touch) * quantity
        fill = SimulatedFill(
            admission,
            execution,
            quote,
            at,
            quantity,
            price,
            midpoint,
            notional,
            notional * policy.synthetic_fee_bps / _BPS,
            spread,
            slippage,
            sign * (price - midpoint) * quantity,
        )
        rejection = None if admit_fill is None else admit_fill(fill)
        if rejection is not None:
            return finish(OrderStatus.REJECTED, rejection)
        self.consumption[liquidity_key] = market.binding_id, used + quantity
        if quantity == order.requested_quantity:
            return finish(OrderStatus.FILLED, "target_quantity_executed", fill)
        reason = (
            "admitted_quantity_executed_target_residual"
            if quantity == admission.admitted_quantity
            else "ioc_residual_canceled"
        )
        return finish(OrderStatus.PARTIAL, reason, fill)


def replay_actual_fills(
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    *,
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    targets: Iterable[TargetPositionIntent],
    policy: ExecutionPolicy,
    book_scope_id: str,
    start_at: pd.Timestamp,
    through: pd.Timestamp,
) -> ActualFillReplay:
    """Replay from flat on a verified receipt prefix with only terminal IOC outcomes.

    Funding observes pre-fill inventory at a timestamp. Submissions at the same clock
    precede IOC attempts, and simultaneous independent lifecycle fills sort by target ID.
    """
    if type(ledger) is not CaptureLedger or type(policy) is not ExecutionPolicy:
        raise ValueError("Expected an authenticated CaptureLedger and an explicit execution policy")
    require_identifier(book_scope_id)
    start_at, through = utc_timestamp(start_at), utc_timestamp(through)
    if through < start_at:
        raise ValueError("Invalid actual-fill history bounds")
    snapshot = ledger.open_snapshot(checkpoint)
    snapshot.require_coverage(through)
    catalog = InstrumentCatalog(snapshot, catalog_source_id, catalog_records)
    book_id = _identity(
        "W9_5A_ACTUAL_FILL_BOOK_V1",
        ledger.trust.ledger_id,
        ledger.trust.clock_id,
        book_scope_id,
        policy.policy_id,
        start_at.value,
    )
    book = _ActualBook(book_id)
    execution = _Execution(catalog, book)
    seen_ids: set[str] = set()
    seen_finalizations: set[tuple[str, pd.Timestamp]] = set()
    seen_submissions: set[tuple[str, pd.Timestamp]] = set()
    events: list[tuple[pd.Timestamp, int, str, TargetPositionIntent]] = []
    instruments: dict[str, InstrumentIdentity] = {}
    for target in targets:
        if type(target) is not TargetPositionIntent:
            raise ValueError("Expected a typed target position intent")
        attempt = _shift(target.submitted_at, policy.latency_ns + policy.quote_wait_ns)
        if target.finalized_at < start_at or attempt > through:
            raise ValueError("Target or IOC attempt is outside the complete replay interval")
        instrument_id = target.executable.instrument_id
        finalized, submitted = (
            (instrument_id, target.finalized_at),
            (instrument_id, target.submitted_at),
        )
        if (
            target.source_target_id in seen_ids
            or finalized in seen_finalizations
            or submitted in seen_submissions
        ):
            raise ValueError("Duplicate or conflicting target identity or lifecycle timestamp")
        seen_ids.add(target.source_target_id)
        seen_finalizations.add(finalized)
        seen_submissions.add(submitted)
        instruments[instrument_id] = target.executable
        events.extend(
            (
                (target.submitted_at, 0, target.target_id, target),
                (attempt, 1, target.target_id, target),
            )
        )

    events.sort()
    with execution_context():
        for _, phase, _, target in events:
            if phase == 0:
                execution.submit(target, policy)
            else:
                execution.execute(target)
    submitted_targets = (event[3] for event in events if event[1] == 0)
    return ActualFillReplay(
        tuple(execution.results[target.target_id] for target in submitted_targets),
        ActualPositionHistory(
            book_id,
            start_at,
            through,
            tuple(instruments[k] for k in sorted(instruments)),
            tuple(book.changes),
        ),
        checkpoint,
    )
