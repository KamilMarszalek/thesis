"""Authenticated C14 funding for the bounded, instrument-classified C13 tracker."""

import json
from bisect import bisect_left
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from hashlib import sha256

import pandas as pd

from crypto_quant.execution.book_replay import (
    DesiredRow,
    MarketRow,
    SourceAvailability,
    VerifiedBookAdmission,
    VerifiedBookReplay,
    replay_verified,
)
from crypto_quant.execution.instruments import (
    InstrumentCatalog,
    InstrumentMetadata,
    InstrumentRoute,
    SelectedRecord,
)
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256
from crypto_quant.provenance.contracts import canonical_metadata_bytes
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
    ObservationVersion,
    provenance_id,
    require_identifier,
    require_sha256,
    select_as_of,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import LedgerSnapshot, observation_payload

from .funding_events import FundingTotals, _checked_sum, _finite, _funding_cashflow


class CoverageState(StrEnum):
    COMPLETE = "COMPLETE"
    VERIFIED_ABSENCE = "VERIFIED_ABSENCE"
    UNKNOWN = "UNKNOWN"


@lru_cache(maxsize=65536)
def _scope_id(instrument_id: str, funding_source_id: str, retrieval_id: str) -> str:
    """Pure canonical digest; memoized because coverage evaluation repeats it per window."""
    return provenance_id(
        {
            "schema": "CRYPTO_QUANT_FUNDING_SCOPE_V1",
            "instrument": instrument_id,
            "source": funding_source_id,
            "retrieval": retrieval_id,
        }
    )


@dataclass(frozen=True, slots=True)
class FundingScope:
    """One nominated retrieval stream for one exact executable lifecycle."""

    instrument_id: str
    funding_source_id: str
    retrieval_id: str

    def __post_init__(self) -> None:
        for value in (self.instrument_id, self.funding_source_id, self.retrieval_id):
            require_identifier(value)

    @property
    def scope_id(self) -> str:
        return _scope_id(self.instrument_id, self.funding_source_id, self.retrieval_id)

    def event_key(self, at: pd.Timestamp) -> ObservationKey:
        return ObservationKey(self.funding_source_id, "funding-event:" + self.scope_id, at)

    def coverage_key(self, end: pd.Timestamp) -> ObservationKey:
        return ObservationKey(self.funding_source_id, "funding-coverage:" + self.scope_id, end)


def _payload(key: ObservationKey, revision_id: str, sequence: int, data: dict) -> bytes:
    value = (canonical_metadata_bytes(data).decode("utf-8"),)
    return observation_payload(key, revision_id, sequence, value, MeasurementKind.POINT)


@dataclass(frozen=True, slots=True)
class FundingObservation:
    """Fractional rate and exact quote/base settlement valuation for one event."""

    instrument_id: str
    venue: str
    lifecycle_id: str
    settlement_at: pd.Timestamp
    provider_event_id: str | None
    rate: float
    settlement_asset: str
    specification_id: str
    valuation_at: pd.Timestamp
    settlement_price: float

    def __post_init__(self) -> None:
        for value in (
            self.instrument_id,
            self.venue,
            self.lifecycle_id,
            self.settlement_asset,
            self.specification_id,
        ):
            require_identifier(value)
        if self.provider_event_id is not None:
            require_identifier(self.provider_event_id)
        for name in ("settlement_at", "valuation_at"):
            object.__setattr__(self, name, utc_timestamp(getattr(self, name)))
        object.__setattr__(self, "rate", _finite(self.rate))
        object.__setattr__(self, "settlement_price", _finite(self.settlement_price))
        if self.settlement_price <= 0 or self.valuation_at != self.settlement_at:
            raise ValueError("Funding requires a positive valuation at the settlement instant")

    @property
    def event_id(self) -> str:
        return provenance_id(
            {
                "schema": "CRYPTO_QUANT_FUNDING_EVENT_ID_V1",
                "instrument": self.instrument_id,
                "settlement_ns": self.settlement_at.value,
                "provider_id": self.provider_event_id,
            }
        )

    def _metadata(self) -> dict:
        return {
            "schema": "CRYPTO_QUANT_FUNDING_EVENT_V1",
            "instrument_id": self.instrument_id,
            "venue": self.venue,
            "lifecycle_id": self.lifecycle_id,
            "settlement_ns": self.settlement_at.value,
            "provider_event_id": self.provider_event_id,
            "rate_hex": float(self.rate).hex(),
            "rate_unit": "FRACTION_PER_SETTLEMENT",
            "settlement_asset": self.settlement_asset,
            "specification_id": self.specification_id,
            "valuation_ns": self.valuation_at.value,
            "price_hex": float(self.settlement_price).hex(),
            "price_unit": "QUOTE_PER_BASE",
        }

    def payload(self, scope: FundingScope, revision_id: str, sequence: int) -> bytes:
        return _payload(
            scope.event_key(self.settlement_at), revision_id, sequence, self._metadata()
        )


@dataclass(frozen=True, slots=True)
class CoverageWitness:
    """A positive assertion over the exact retrieval scope and full logical event roster."""

    scope_id: str
    start_exclusive: pd.Timestamp
    end_inclusive: pd.Timestamp
    event_ids: tuple[str, ...]
    evidence_sha256: str
    source_limitations: str

    def __post_init__(self) -> None:
        require_identifier(self.scope_id)
        require_sha256(self.evidence_sha256)
        require_identifier(self.source_limitations)
        for name in ("start_exclusive", "end_inclusive"):
            object.__setattr__(self, name, utc_timestamp(getattr(self, name)))
        if self.start_exclusive >= self.end_inclusive:
            raise ValueError("Funding coverage witness requires a nonempty interval")
        if type(self.event_ids) is not tuple:
            raise ValueError("Expected immutable funding coverage witness event IDs")
        for event_id in self.event_ids:
            require_identifier(event_id)
        if tuple(sorted(set(self.event_ids))) != self.event_ids:
            raise ValueError("Expected sorted unique funding coverage witness event IDs")

    def _metadata(self) -> dict:
        return {
            "schema": "CRYPTO_QUANT_FUNDING_COVERAGE_V1",
            "scope_id": self.scope_id,
            "start_exclusive_ns": self.start_exclusive.value,
            "end_inclusive_ns": self.end_inclusive.value,
            "event_ids": self.event_ids,
            "witness_kind": "EXHAUSTIVE_LIFECYCLE_RETRIEVAL",
            "evidence_sha256": self.evidence_sha256,
            "source_limitations": self.source_limitations,
        }

    def payload(self, scope: FundingScope, revision_id: str, sequence: int) -> bytes:
        return _payload(
            scope.coverage_key(self.end_inclusive), revision_id, sequence, self._metadata()
        )


@dataclass(frozen=True, slots=True)
class VerifiedSettlement:
    event: FundingObservation
    receipt: ObservationVersion
    quantity: float
    cashflow: float


@dataclass(frozen=True, slots=True)
class VerifiedFundingPosition:
    scope: FundingScope
    start_exclusive: pd.Timestamp
    end_inclusive: pd.Timestamp
    metadata: tuple[SelectedRecord[InstrumentMetadata], ...]
    quantity: float
    reference_notional: float
    coverage: CoverageState
    witness: CoverageWitness | None
    witness_receipt: ObservationVersion | None
    settlements: tuple[VerifiedSettlement, ...]

    @property
    def observed_cashflow(self) -> float:
        return _checked_sum(row.cashflow for row in self.settlements)

    @property
    def complete_cashflow(self) -> float | None:
        if self.coverage is CoverageState.UNKNOWN and self.quantity != 0:
            return None
        return self.observed_cashflow

    def _metadata(self) -> dict:
        return {
            "scope": self.scope.scope_id,
            "open_ns": self.start_exclusive.value,
            "use_ns": self.end_inclusive.value,
            "metadata": [[m.record.record_id, m.observation.binding_id] for m in self.metadata],
            "quantity": float(self.quantity).hex(),
            "reference_notional": float(self.reference_notional).hex(),
            "coverage": self.coverage.value,
            "witness": None if self.witness is None else self.witness._metadata(),
            "witness_receipt": (
                None if self.witness_receipt is None else self.witness_receipt.binding_id
            ),
            "settlements": [
                [
                    s.event._metadata(),
                    s.receipt.binding_id,
                    float(s.quantity).hex(),
                    float(s.cashflow).hex(),
                ]
                for s in self.settlements
            ],
        }


@dataclass(frozen=True, slots=True)
class VerifiedFundingStep:
    timestamp: pd.Timestamp
    positions: tuple[VerifiedFundingPosition, ...]

    @property
    def totals(self) -> FundingTotals:
        return _totals(self.positions)


@dataclass(frozen=True, slots=True)
class VerifiedFundingReplay:
    book: VerifiedBookReplay
    cutoff: pd.Timestamp
    retrieval_scope: str
    steps: tuple[VerifiedFundingStep, ...]

    @property
    def totals(self) -> FundingTotals:
        return _totals(tuple(p for step in self.steps for p in step.positions))

    @property
    def settlement_sha256(self) -> str:
        return sha256(
            canonical_metadata_bytes(
                {
                    "schema": "CRYPTO_QUANT_C14_VERIFIED_SETTLEMENT_V1",
                    "book": self.book.instrument_sha256,
                    "cutoff_ns": self.cutoff.value,
                    "retrieval": self.retrieval_scope,
                    "accounting_hours": [
                        [
                            step.timestamp.value,
                            float(step.price_pnl).hex(),
                            float(step.cost).hex(),
                            float(step.discretionary_turnover).hex(),
                            float(step.forced_turnover).hex(),
                        ]
                        for step in self.book.steps
                    ],
                    "settlement_hours": [
                        [step.timestamp.value, [cell._metadata() for cell in step.positions]]
                        for step in self.steps
                    ],
                }
            )
        ).hexdigest()


def _stamp(value: object) -> pd.Timestamp:
    if type(value) is not int:
        raise ValueError("Expected integer UTC epoch nanoseconds in funding record")
    return utc_timestamp(pd.Timestamp(value, tz="UTC", unit="ns"))


def _record_body(snapshot: LedgerSnapshot, version: ObservationVersion) -> tuple[str, dict]:
    authenticated = snapshot.payload(version)
    value = version.value
    if (
        version.measurement_kind is not MeasurementKind.POINT
        or type(value) is not tuple
        or len(value) != 1
    ):
        raise ValueError("Funding receipt must authenticate one normalized point record")
    data = json.loads(value[0])
    if type(data) is not dict or authenticated != _payload(
        version.key, version.revision_id, version.revision_sequence, data
    ):
        raise ValueError("Expected a normalized funding record")
    return value[0], data


def _event(
    snapshot: LedgerSnapshot, version: ObservationVersion, instrument: InstrumentMetadata
) -> FundingObservation:
    raw, body = _record_body(snapshot, version)
    try:
        row = FundingObservation(
            body["instrument_id"],
            body["venue"],
            body["lifecycle_id"],
            _stamp(body["settlement_ns"]),
            body["provider_event_id"],
            float.fromhex(body["rate_hex"]),
            body["settlement_asset"],
            body["specification_id"],
            _stamp(body["valuation_ns"]),
            float.fromhex(body["price_hex"]),
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Incomplete or invalid authenticated event or valuation") from exc
    identity = instrument.identity
    if (row.instrument_id, row.venue, row.lifecycle_id, row.settlement_at) != (
        identity.instrument_id,
        identity.venue,
        identity.lifecycle_id,
        version.key.event_at,
    ):
        raise ValueError("Funding event instrument, venue, lifecycle or timestamp mismatch")
    if raw != canonical_metadata_bytes(row._metadata()).decode("utf-8"):
        raise ValueError("Noncanonical authenticated funding event or unsupported units")
    return row


def _witness(
    snapshot: LedgerSnapshot, version: ObservationVersion, scope: FundingScope
) -> CoverageWitness:
    raw, body = _record_body(snapshot, version)
    try:
        if type(body["event_ids"]) is not list:
            raise ValueError("Expected an explicit funding coverage witness event roster")
        row = CoverageWitness(
            body["scope_id"],
            _stamp(body["start_exclusive_ns"]),
            _stamp(body["end_inclusive_ns"]),
            tuple(body["event_ids"]),
            body["evidence_sha256"],
            body["source_limitations"],
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Incomplete or invalid funding coverage witness") from exc
    if (row.scope_id, row.end_inclusive) != (
        scope.scope_id,
        version.key.event_at,
    ) or raw != canonical_metadata_bytes(row._metadata()).decode("utf-8"):
        raise ValueError("Funding coverage witness scope or payload mismatch")
    return row


@dataclass(frozen=True, slots=True)
class _ObservedEvent:
    event: FundingObservation
    receipt: ObservationVersion
    first_available_at: pd.Timestamp


def _available_at(version: ObservationVersion) -> pd.Timestamp:
    clock = version.strictly_available_at
    if clock is None:
        raise ValueError("Unauthenticated funding receipt")
    return clock


def _event_lineage(
    snapshot: LedgerSnapshot,
    version: ObservationVersion,
    instrument: InstrumentMetadata,
    history: tuple[ObservationVersion, ...],
) -> _ObservedEvent:
    row = _event(snapshot, version, instrument)
    first = _available_at(version)
    for prior in history:
        at = prior.strictly_available_at
        if prior == version or at is None or prior.value is None:
            continue
        if _event(snapshot, prior, instrument).event_id != row.event_id:
            raise ValueError("Conflicting funding event identities under one settlement key")
        first = min(first, at)
    return _ObservedEvent(row, version, first)


def _scope_observations(
    snapshot: LedgerSnapshot,
    scope: FundingScope,
    instrument: InstrumentMetadata,
    cutoff: pd.Timestamp,
    starts: tuple[pd.Timestamp, ...],
    ends: tuple[pd.Timestamp, ...],
) -> tuple[
    dict[pd.Timestamp, list[_ObservedEvent]],
    dict[pd.Timestamp, tuple[CoverageWitness, ObservationVersion]],
]:
    event_scope = scope.event_key(starts[0]).instrument_id
    witness_scope = scope.coverage_key(ends[0]).instrument_id
    exact_intervals = dict(zip(ends, starts, strict=True))
    events: dict[pd.Timestamp, list[_ObservedEvent]] = {}
    witnesses = {}
    provider_ids = set()
    for key in snapshot.observation_keys(scope.funding_source_id):
        if key.instrument_id not in (event_scope, witness_scope):
            continue
        history = snapshot.received_history(key, cutoff)
        if not history:
            continue
        selection = select_as_of(history, key, cutoff)
        version = selection.observation
        if selection.status is not ObservationStatus.AVAILABLE or version is None:
            raise ValueError(f"Unusable authenticated funding record: {selection.status}")
        if key.instrument_id == event_scope:
            row = _event_lineage(snapshot, version, instrument, history)
            provider_id = row.event.provider_event_id
            if provider_id is not None:
                if provider_id in provider_ids:
                    raise ValueError("Duplicate provider funding event ID in the retrieval scope")
                provider_ids.add(provider_id)
            if starts[0] < key.event_at <= ends[-1]:
                end = ends[bisect_left(ends, key.event_at)]
                events.setdefault(end, []).append(row)
        else:
            claim = _witness(snapshot, version, scope)
            if claim.end_inclusive <= starts[0] or claim.start_exclusive >= ends[-1]:
                continue
            if exact_intervals.get(claim.end_inclusive) != claim.start_exclusive:
                raise ValueError(
                    "Coverage witness must bind one exact C13 interval without overlap"
                )
            witnesses[claim.end_inclusive] = (claim, version)
    return events, witnesses


def _reconcile_book(
    book: VerifiedBookReplay, catalog: InstrumentCatalog, expected_sha256: str
) -> VerifiedBookReplay:
    if type(book) is not VerifiedBookReplay:
        raise ValueError("Expected an actual verified C13 position book")
    require_sha256(expected_sha256)
    if book.instrument_sha256 != expected_sha256:
        raise ValueError("Verified C13 book digest mismatch")
    desired = []
    tape = []
    routes = {}
    sources = {}
    currencies = set()
    positions = ((step, p) for step in book.steps for p in step.positions)
    for (step, p), admission in zip(positions, book.instrument_admissions, strict=True):
        decision = admission.decision
        execution = decision.execution.record
        route = InstrumentRoute(decision.signal.record.identity, execution.identity)
        if (
            (admission.fold, admission.timestamp, admission.symbol)
            != (book.schedule.fold, step.timestamp, p.symbol)
            or routes.setdefault(p.symbol, route) != route
            or sources.setdefault(p.symbol, p.source_id) != p.source_id
        ):
            raise ValueError("C13 instrument admissions do not reconcile with positions")
        currencies.add(execution.settlement_asset)
        desired.append(
            DesiredRow(
                admission.fold,
                step.timestamp,
                p.symbol,
                p.source_id,
                CAUSAL_TIE_POLICY_ID,
                CAUSAL_TIE_POLICY_SHA256,
                decision.cutoff,
                step.use_at,
                p.desired_weight,
                "XSEC+B3",
            )
        )
        tape.append(
            MarketRow(
                admission.fold,
                step.timestamp,
                p.symbol,
                p.source_id,
                p.mark if p.price_valid else None,
                p.price_valid,
                p.market_available_at,
                SourceAvailability.VERIFIED,
            )
        )
    if len(currencies) != 1 or None in currencies:
        raise ValueError("Expected one C13 book settlement currency")
    currency = next(iter(currencies))
    assert currency is not None
    rebuilt = replay_verified(
        book.schedule,
        desired,
        tape,
        sources=sources,
        expected_tape_sha256=book.tape_sha256,
        expected_desired_sha256=book.desired_sha256,
        admission=VerifiedBookAdmission(catalog, routes, currency),
    )
    if rebuilt != book or rebuilt.instrument_sha256 != expected_sha256:
        raise ValueError("C13 position book does not reconcile with its authenticated inputs")
    return rebuilt


def _accounting_terms(record: InstrumentMetadata) -> tuple:
    record.require_execution_terms()
    return (
        record.identity,
        record.native_instrument_id,
        record.base_asset,
        record.quote_asset,
        record.settlement_asset,
        record.margin_asset,
        record.multiplier,
        record.quantity_unit,
        record.payoff,
        record.market_source_id,
        record.funding_source_id,
    )


def _settle(
    event: _ObservedEvent, quantity: float, metadata: tuple[SelectedRecord[InstrumentMetadata], ...]
) -> VerifiedSettlement:
    row = event.event
    terms = next(
        m.record for m in metadata if m.record.valid_from <= row.settlement_at < m.record.valid_to
    )
    if row.settlement_asset != terms.settlement_asset:
        raise ValueError("Funding settlement currency does not match the instrument")
    if row.specification_id != terms.record_id:
        raise ValueError("Funding event specification does not match the effective metadata")
    multiplier = terms.multiplier
    assert multiplier is not None
    notional = _finite(quantity * multiplier * row.settlement_price)
    amount = _funding_cashflow(notional, row.rate)
    if quantity != 0 and (notional == 0 or (row.rate != 0 and amount == 0)):
        raise ValueError("Funding underflow erased a nonzero settlement")
    return VerifiedSettlement(row, event.receipt, quantity, amount)


def _qualify_coverage(
    witness: tuple[CoverageWitness, ObservationVersion] | None, events: list[_ObservedEvent]
) -> CoverageState:
    if witness is None:
        return CoverageState.UNKNOWN
    claim, version = witness
    if claim.event_ids != tuple(sorted(row.event.event_id for row in events)) or any(
        row.first_available_at > _available_at(version) for row in events
    ):
        raise ValueError("Funding coverage witness conflicts with authenticated event existence")
    return CoverageState.COMPLETE if events else CoverageState.VERIFIED_ABSENCE


def _totals(positions: tuple[VerifiedFundingPosition, ...]) -> FundingTotals:
    unknown = tuple(p for p in positions if p.coverage is CoverageState.UNKNOWN)
    return FundingTotals(
        _checked_sum(entry.cashflow for p in positions for entry in p.settlements),
        sum(len(p.settlements) for p in positions),
        len(positions) - len(unknown),
        len(unknown),
        sum(p.quantity != 0 for p in unknown),
        _checked_sum(abs(p.reference_notional) for p in unknown),
    )


def canonical_verified_funding(
    book: VerifiedBookReplay,
    *,
    catalog: InstrumentCatalog,
    retrieval_scope: str,
    cutoff: pd.Timestamp,
    expected_book_sha256: str,
) -> VerifiedFundingReplay:
    """Reconcile authenticated events against held C13 lots, before same-time trades."""
    if type(catalog) is not InstrumentCatalog:
        raise ValueError("Expected an authenticated instrument catalog")
    require_identifier(retrieval_scope)
    cutoff = catalog.snapshot.require_coverage(cutoff)
    book = _reconcile_book(book, catalog, expected_book_sha256)
    starts = tuple(step.timestamp for step in book.steps)
    ends = tuple(step.use_at for step in book.steps)
    if cutoff < ends[-1]:
        raise ValueError("Funding accounting cutoff predates the final C13 modeled trade")
    admissions = iter(book.instrument_admissions)
    evidence = {}
    steps = []
    for trade in book.steps:
        cells = []
        for position in trade.positions:
            admitted = next(admissions).decision.execution.record
            source = admitted.funding_source_id
            assert source is not None
            scope = FundingScope(admitted.identity.instrument_id, source, retrieval_scope)
            if scope not in evidence:
                evidence[scope] = _scope_observations(
                    catalog.snapshot, scope, admitted, cutoff, starts, ends
                )
            events, witnesses = evidence[scope]
            metadata = catalog.classify_interval(
                admitted.identity, trade.timestamp, trade.use_at, cutoff
            )
            admitted_terms = _accounting_terms(admitted)
            if any(_accounting_terms(row.record) != admitted_terms for row in metadata):
                raise ValueError(
                    "Effective funding terms conflict with the admitted C13 instrument"
                )
            observed = events.get(trade.use_at, [])
            witness = witnesses.get(trade.use_at)
            coverage = _qualify_coverage(witness, observed)
            quantity = _finite(position.pre_quantity)
            cells.append(
                VerifiedFundingPosition(
                    scope,
                    trade.timestamp,
                    trade.use_at,
                    metadata,
                    quantity,
                    _finite(position.carried_notional),
                    coverage,
                    None if witness is None else witness[0],
                    None if witness is None else witness[1],
                    tuple(_settle(row, quantity, metadata) for row in observed),
                )
            )
        cell_rows = tuple(cells)
        steps.append(VerifiedFundingStep(trade.timestamp, cell_rows))
    result = VerifiedFundingReplay(book, cutoff, retrieval_scope, tuple(steps))
    # Validate the fold reduction before releasing an accounting result.
    _ = result.totals
    return result
