"""Apply authenticated funding receipts to pre-settlement actual-fill inventory."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import pandas as pd

from crypto_quant.execution.fill_replay import ActualPositionHistory, PositionOwnership
from crypto_quant.execution.instruments import (
    InstrumentCatalog,
    InstrumentIdentity,
    InstrumentMetadata,
    SelectedRecord,
)
from crypto_quant.provenance.observations import (
    ObservationKey,
    ObservationStatus,
    ObservationVersion,
    select_as_of,
    utc_timestamp,
)

from .verified_funding import (
    CoverageState,
    CoverageWitness,
    FundingObservation,
    FundingScope,
    _event_lineage,
    _ObservedEvent,
    _qualify_coverage,
    _witness,
)

_TICK = pd.Timedelta(1, unit="ns")


@dataclass(frozen=True, slots=True)
class ActualSettlement:
    event: FundingObservation
    receipt: ObservationVersion
    ownership: PositionOwnership
    amount: Fraction
    metadata: SelectedRecord[InstrumentMetadata]


@dataclass(frozen=True, slots=True)
class ActualCoverage:
    scope: FundingScope
    start_exclusive: pd.Timestamp
    end_inclusive: pd.Timestamp
    coverage: CoverageState
    witness: CoverageWitness | None
    witness_receipt: ObservationVersion | None
    exposed: bool


@dataclass(frozen=True, slots=True)
class FundingView:
    """Cumulative observable cash and evidence for the windows closed by one cutoff."""

    cashflows: tuple[ActualSettlement, ...]
    coverage: tuple[ActualCoverage, ...]

    @property
    def observed_cash(self) -> Fraction:
        return sum((row.amount for row in self.cashflows), Fraction(0))

    @property
    def unresolved(self) -> bool:
        return any(row.exposed and row.coverage is CoverageState.UNKNOWN for row in self.coverage)


def exposed_between(
    history: ActualPositionHistory,
    identity: InstrumentIdentity,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> bool:
    """Whether any settlement in ``(start, end]`` could see nonzero actual inventory.

    A settlement observes inventory strictly before its clock, so a fill exactly at
    ``start`` belongs to the window and a fill exactly at ``end`` does not.
    """
    # At the first possible settlement, opening-edge fills already belong to the position.
    return history.position_before(identity, start + _TICK).quantity != 0 or any(
        change.post_quantity != 0 for change in history.changes_between(identity, start, end)
    )


def _select_received(
    history: tuple[ObservationVersion, ...], key: ObservationKey, cutoff: pd.Timestamp
) -> ObservationVersion:
    selection = select_as_of(history, key, cutoff)
    if (
        selection.status is not ObservationStatus.AVAILABLE
        or selection.observation is None
        or any(
            row.value is None
            or row.strictly_available_at is None
            or row.strictly_available_at > cutoff
            for row in history
        )
    ):
        raise ValueError(f"Unusable authenticated funding record: {key}")
    return selection.observation


class ActualFunding:
    """Replay one right-closed retrieval stream for each actual executable lifecycle."""

    def __init__(
        self,
        catalog: InstrumentCatalog,
        scopes: Mapping[InstrumentIdentity, FundingScope],
        start: pd.Timestamp,
        edges: tuple[pd.Timestamp, ...],
        through: pd.Timestamp,
    ) -> None:
        self._catalog = catalog
        self._start = utc_timestamp(start)
        self._through = catalog.snapshot.require_coverage(through)
        if type(edges) is not tuple:
            raise ValueError("Expected immutable funding window edges")
        self._edges = tuple(map(utc_timestamp, edges))
        self._starts = (self._start, *self._edges[:-1])
        if (
            not self._edges
            or self._edges[-1] != self._through
            or any(left >= right for left, right in zip(self._starts, self._edges, strict=True))
        ):
            raise ValueError("Expected increasing funding window edges ending at replay through")
        self._windows = dict(zip(self._edges, self._starts, strict=True))
        for identity, scope in scopes.items():
            if (
                type(identity) is not InstrumentIdentity
                or type(scope) is not FundingScope
                or scope.instrument_id != identity.instrument_id
            ):
                raise ValueError("Funding scope does not match the exact instrument lifecycle")
        self._scopes = tuple(sorted(scopes.items(), key=lambda item: item[0].instrument_id))
        self._keys = {scope: self._scope_keys(scope) for _, scope in self._scopes}
        # Event lineage is a pure function of this replay's immutable snapshot, the selected
        # receipt, its received history and the effective metadata record.
        self._lineage: dict[
            tuple[ObservationVersion, tuple[ObservationVersion, ...], str], _ObservedEvent
        ] = {}

        # Catalog revisions can change the effective terms that qualify an earlier event,
        # so their usable-ingestion clocks are recognition clocks as well.
        ingestions = set()
        catalog_keys = catalog.snapshot.observation_keys(catalog.source_id)
        for keys in (*self._keys.values(), (catalog_keys, ())):
            for key in (*keys[0], *keys[1]):
                for version in catalog.snapshot.history(key):
                    clock = version.ingested_at
                    if clock is not None and self._start < clock <= self._through:
                        ingestions.add(clock)
        self.recognition_clocks = tuple(sorted(ingestions))

    def _scope_keys(
        self, scope: FundingScope
    ) -> tuple[tuple[ObservationKey, ...], tuple[ObservationKey, ...]]:
        event_scope = scope.event_key(self._start).instrument_id
        coverage_scope = scope.coverage_key(self._start).instrument_id
        events, witnesses = [], []
        for key in self._catalog.snapshot.observation_keys(scope.funding_source_id):
            if self._start < key.event_at <= self._through:
                if key.instrument_id == event_scope:
                    events.append(key)
                elif key.instrument_id == coverage_scope:
                    witnesses.append(key)
        return tuple(events), tuple(witnesses)

    def _settlements(
        self,
        identity: InstrumentIdentity,
        scope: FundingScope,
        history: ActualPositionHistory,
        cutoff: pd.Timestamp,
    ) -> tuple[list[ActualSettlement], dict[pd.Timestamp, list[_ObservedEvent]]]:
        snapshot = self._catalog.snapshot
        settlements = []
        by_end: dict[pd.Timestamp, list[_ObservedEvent]] = {}
        event_ids, provider_ids = set(), set()
        for key in self._keys[scope][0]:
            versions = snapshot.received_history(key, cutoff)
            if not versions:
                continue
            selected = _select_received(versions, key, cutoff)
            metadata = self._catalog.classify(identity, key.event_at, cutoff)
            self._require_terms(identity, scope, metadata.record)
            memo = (selected, versions, metadata.record.record_id)
            observed = self._lineage.get(memo)
            if observed is None:
                observed = _event_lineage(snapshot, selected, metadata.record, versions)
                self._lineage[memo] = observed
            row = observed.event
            if row.event_id in event_ids:
                raise ValueError("Duplicate funding event ID")
            event_ids.add(row.event_id)
            if row.provider_event_id is not None:
                if row.provider_event_id in provider_ids:
                    raise ValueError("Duplicate provider funding event ID in the retrieval scope")
                provider_ids.add(row.provider_event_id)
            if row.settlement_asset != metadata.record.settlement_asset:
                raise ValueError("Funding settlement currency does not match the instrument")
            if row.specification_id != metadata.record.record_id:
                raise ValueError(
                    "Funding event specification does not match the effective metadata"
                )
            ownership = history.position_before(identity, row.settlement_at)
            # W9.4 authenticates normalized binary64 values. Convert their shortest
            # round-tripping decimal representations before exact rational arithmetic.
            # Qualified W9.5A terms require a unit multiplier and base-asset quantity.
            amount = (
                -Fraction(ownership.quantity)
                * Fraction(repr(row.settlement_price))
                * Fraction(repr(row.rate))
            )
            settlements.append(ActualSettlement(row, selected, ownership, amount, metadata))
            end = self._edges[bisect_left(self._edges, row.settlement_at)]
            by_end.setdefault(end, []).append(observed)
        return settlements, by_end

    @staticmethod
    def _require_terms(
        identity: InstrumentIdentity, scope: FundingScope, record: InstrumentMetadata
    ) -> None:
        record.require_execution_terms()
        if record.identity != identity or record.funding_source_id != scope.funding_source_id:
            raise ValueError("Funding scope source or lifecycle does not match instrument terms")

    def _coverage(
        self,
        identity: InstrumentIdentity,
        scope: FundingScope,
        history: ActualPositionHistory,
        cutoff: pd.Timestamp,
        events: dict[pd.Timestamp, list[_ObservedEvent]],
    ) -> list[ActualCoverage]:
        snapshot = self._catalog.snapshot
        witnesses = {}
        for key in self._keys[scope][1]:
            versions = snapshot.received_history(key, cutoff)
            if not versions:
                continue
            selected = _select_received(versions, key, cutoff)
            if len(versions) != 1:
                raise ValueError("Duplicate proof for one exact funding window")
            witness = _witness(snapshot, selected, scope)
            if self._windows.get(witness.end_inclusive) != witness.start_exclusive:
                raise ValueError("Coverage witness must bind one exact right-closed funding window")
            terms = self._catalog.classify_interval(
                identity, witness.start_exclusive, witness.end_inclusive, cutoff
            )
            for term in terms:
                self._require_terms(identity, scope, term.record)
            witnesses[witness.end_inclusive] = (witness, selected)

        rows = []
        for start, end in zip(self._starts, self._edges, strict=True):
            if end > cutoff:
                break
            qualified = witnesses.get(end)
            state = _qualify_coverage(qualified, events.get(end, []))
            witness, receipt = (None, None) if qualified is None else qualified
            rows.append(
                ActualCoverage(
                    scope,
                    start,
                    end,
                    state,
                    witness,
                    receipt,
                    exposed_between(history, identity, start, end),
                )
            )
        return rows

    def at(self, history: ActualPositionHistory, cutoff: pd.Timestamp) -> FundingView:
        cutoff = utc_timestamp(cutoff)
        if (
            type(history) is not ActualPositionHistory
            or history.start_at != self._start
            or not self._start <= cutoff <= min(self._through, history.through)
            or set(history.instruments) != {identity for identity, _ in self._scopes}
        ):
            raise ValueError(
                "Funding cutoff and lifecycle roster must match actual-position history"
            )
        cashflows, coverage = [], []
        for identity, scope in self._scopes:
            observed, by_end = self._settlements(identity, scope, history, cutoff)
            cashflows.extend(observed)
            coverage.extend(self._coverage(identity, scope, history, cutoff, by_end))
        return FundingView(tuple(cashflows), tuple(coverage))
