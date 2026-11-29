"""Temporal instrument terms and execution routes backed by W9.3 capture receipts."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import cast

import pandas as pd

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
from crypto_quant.provenance.receipt_ledger import LedgerSnapshot


class MarketClass(StrEnum):
    SPOT = "SPOT"
    LINEAR_PERPETUAL = "LINEAR_PERPETUAL"
    INVERSE_PERPETUAL = "INVERSE_PERPETUAL"
    DATED_FUTURE = "DATED_FUTURE"
    OTHER_DERIVATIVE = "OTHER_DERIVATIVE"


class QuantityUnit(StrEnum):
    BASE_ASSET = "BASE_ASSET"
    CONTRACT = "CONTRACT"


class Payoff(StrEnum):
    NONE = "NONE"
    LINEAR = "LINEAR"
    INVERSE = "INVERSE"


@dataclass(frozen=True, slots=True)
class InstrumentIdentity:
    """An exchange market and its lifecycle, independent of revisions to its terms."""

    venue: str
    market_class: MarketClass
    symbol: str
    lifecycle_id: str
    instrument_id: str = field(init=False)

    def __post_init__(self) -> None:
        for name in (self.venue, self.symbol, self.lifecycle_id):
            require_identifier(name)
        if type(self.market_class) is not MarketClass:
            raise ValueError("Expected a typed instrument market class")
        object.__setattr__(
            self,
            "instrument_id",
            provenance_id(
                {
                    "schema": "CRYPTO_QUANT_INSTRUMENT_ID_V1",
                    "venue": self.venue,
                    "market": self.market_class.value,
                    "symbol": self.symbol,
                    "lifecycle": self.lifecycle_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class InstrumentMetadata:
    """One evidence-backed interval of terms. Unknown termination needs finite coverage."""

    identity: InstrumentIdentity
    native_instrument_id: str
    base_asset: str
    quote_asset: str
    settlement_asset: str | None
    margin_asset: str | None
    multiplier: float | None
    quantity_unit: QuantityUnit
    payoff: Payoff
    listed_at: pd.Timestamp
    terminated_at: pd.Timestamp | None
    valid_from: pd.Timestamp
    valid_to: pd.Timestamp
    market_source_id: str
    funding_source_id: str | None
    evidence_sha256: str
    record_id: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.identity) is not InstrumentIdentity:
            raise ValueError("Expected a typed canonical instrument identity")
        for value in (
            self.native_instrument_id,
            self.base_asset,
            self.quote_asset,
            self.market_source_id,
        ):
            require_identifier(value)
        for optional in (self.settlement_asset, self.margin_asset, self.funding_source_id):
            if optional is not None:
                require_identifier(optional)
        require_sha256(self.evidence_sha256)
        if self.base_asset == self.quote_asset:
            raise ValueError("Instrument base and quote assets must differ")
        if type(self.quantity_unit) is not QuantityUnit or type(self.payoff) is not Payoff:
            raise ValueError("Expected typed quantity and payoff semantics")
        if self.multiplier is not None and (
            type(self.multiplier) is not float
            or not isfinite(self.multiplier)
            or self.multiplier <= 0
        ):
            raise ValueError("Expected a positive finite binary64 multiplier")
        for name in ("listed_at", "valid_from", "valid_to"):
            object.__setattr__(self, name, utc_timestamp(getattr(self, name)))
        if self.terminated_at is not None:
            object.__setattr__(self, "terminated_at", utc_timestamp(self.terminated_at))
        if not self.listed_at <= self.valid_from < self.valid_to <= self.lifecycle_end:
            raise ValueError("Metadata coverage must lie within its half-open lifecycle")
        object.__setattr__(self, "record_id", provenance_id(self.metadata()))

    @property
    def scope_id(self) -> str:
        return self.identity.instrument_id

    @property
    def lifecycle_end(self) -> pd.Timestamp:
        return self.valid_to if self.terminated_at is None else self.terminated_at

    def metadata(self) -> dict:
        return {
            "schema": "CRYPTO_QUANT_INSTRUMENT_METADATA_V1",
            "instrument_id": self.scope_id,
            "native_instrument_id": self.native_instrument_id,
            "base": self.base_asset,
            "quote": self.quote_asset,
            "settlement": self.settlement_asset,
            "margin": self.margin_asset,
            "multiplier": None if self.multiplier is None else float(self.multiplier).hex(),
            "quantity_unit": self.quantity_unit.value,
            "payoff": self.payoff.value,
            "listed_ns": self.listed_at.value,
            "terminated_ns": None if self.terminated_at is None else self.terminated_at.value,
            "from_ns": self.valid_from.value,
            "to_ns": self.valid_to.value,
            "market_source": self.market_source_id,
            "funding_source": self.funding_source_id,
            "evidence_sha256": self.evidence_sha256,
        }

    def require_execution_terms(self) -> None:
        if self.identity.market_class is not MarketClass.LINEAR_PERPETUAL:
            raise ValueError("C13 execution requires a linear perpetual instrument")
        if self.settlement_asset != self.quote_asset or self.margin_asset != self.quote_asset:
            raise ValueError("C13 requires quote-denominated settlement and margin")
        if (
            self.quantity_unit is not QuantityUnit.BASE_ASSET
            or self.multiplier != 1.0
            or self.payoff is not Payoff.LINEAR
        ):
            raise ValueError("C13 requires a linear payoff and unit-multiplier base quantity")
        if self.funding_source_id is None:
            raise ValueError("C13 requires a perpetual funding source identity")

    def _require_spot_terms(self) -> None:
        if (
            self.payoff is not Payoff.NONE
            or self.quantity_unit is not QuantityUnit.BASE_ASSET
            or any(
                value is not None
                for value in (
                    self.settlement_asset,
                    self.margin_asset,
                    self.multiplier,
                    self.funding_source_id,
                )
            )
        ):
            raise ValueError("Spot signal has incompatible derivative or quantity terms")


@dataclass(frozen=True, slots=True)
class InstrumentMapping:
    """An authorized route pinned to the metadata bodies for both lifecycles."""

    signal_id: str
    execution_id: str
    signal_metadata_id: str
    execution_metadata_id: str
    valid_from: pd.Timestamp
    valid_to: pd.Timestamp
    evidence_sha256: str
    scope_id: str = field(init=False)
    record_id: str = field(init=False)

    def __post_init__(self) -> None:
        for value in (
            self.signal_id,
            self.execution_id,
            self.signal_metadata_id,
            self.execution_metadata_id,
        ):
            require_identifier(value)
        require_sha256(self.evidence_sha256)
        object.__setattr__(self, "valid_from", utc_timestamp(self.valid_from))
        object.__setattr__(self, "valid_to", utc_timestamp(self.valid_to))
        if self.valid_from >= self.valid_to:
            raise ValueError("Mapping requires a nonempty half-open interval")
        object.__setattr__(
            self,
            "scope_id",
            provenance_id(
                {
                    "schema": "CRYPTO_QUANT_INSTRUMENT_ROUTE_V1",
                    "signal": self.signal_id,
                    "execution": self.execution_id,
                }
            ),
        )
        object.__setattr__(self, "record_id", provenance_id(self.metadata()))

    def metadata(self) -> dict:
        return {
            "schema": "CRYPTO_QUANT_INSTRUMENT_MAPPING_V1",
            "route": self.scope_id,
            "signal_metadata": self.signal_metadata_id,
            "execution_metadata": self.execution_metadata_id,
            "from_ns": self.valid_from.value,
            "to_ns": self.valid_to.value,
            "evidence_sha256": self.evidence_sha256,
        }


@dataclass(frozen=True, slots=True)
class InstrumentRoute:
    signal: InstrumentIdentity
    execution: InstrumentIdentity | None = None

    def __post_init__(self) -> None:
        if type(self.signal) is not InstrumentIdentity or (
            self.execution is not None and type(self.execution) is not InstrumentIdentity
        ):
            raise ValueError("Expected explicit typed instrument identities for the route")


@dataclass(frozen=True, slots=True)
class SelectedRecord[Record: (InstrumentMetadata, InstrumentMapping)]:
    record: Record
    observation: ObservationVersion


@dataclass(frozen=True, slots=True)
class InstrumentDecision:
    signal: SelectedRecord[InstrumentMetadata]
    execution: SelectedRecord[InstrumentMetadata]
    mapping: SelectedRecord[InstrumentMapping]
    effective_at: pd.Timestamp
    cutoff: pd.Timestamp

    def serialize(self) -> bytes:
        return canonical_metadata_bytes(self._metadata())

    @property
    def decision_id(self) -> str:
        return provenance_id(self._metadata())

    def _metadata(self) -> dict:
        return {
            "schema": "CRYPTO_QUANT_INSTRUMENT_DECISION_V1",
            "effective_ns": self.effective_at.value,
            "cutoff_ns": self.cutoff.value,
            "records": [
                [selected.record.record_id, selected.observation.binding_id]
                for selected in (self.signal, self.execution, self.mapping)
            ],
        }


type CatalogRecord = InstrumentMetadata | InstrumentMapping


@dataclass(frozen=True, slots=True)
class InstrumentCatalog:
    """One configured catalog feed and the typed bodies named by its authenticated receipts."""

    snapshot: LedgerSnapshot
    source_id: str
    records: tuple[CatalogRecord, ...] = field(repr=False)
    _bodies: Mapping[str, CatalogRecord] = field(init=False, repr=False, compare=False)
    _keys: tuple[ObservationKey, ...] = field(init=False, repr=False, compare=False)
    # Visible records are a pure function of this immutable snapshot and the cutoff.
    _visible_at: dict[
        int,
        tuple[
            tuple[SelectedRecord[InstrumentMetadata], ...],
            tuple[SelectedRecord[InstrumentMapping], ...],
        ],
    ] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.snapshot) is not LedgerSnapshot or type(self.records) is not tuple:
            raise ValueError("Expected a ledger snapshot and immutable catalog bodies")
        require_identifier(self.source_id)
        bodies: dict[str, CatalogRecord] = {}
        for row in self.records:
            if type(row) not in (InstrumentMetadata, InstrumentMapping):
                raise ValueError("Expected typed instrument catalog records")
            bodies[row.record_id] = row
        object.__setattr__(self, "_bodies", MappingProxyType(bodies))
        object.__setattr__(self, "_keys", self.snapshot.observation_keys(self.source_id))
        object.__setattr__(self, "_visible_at", {})

    def _visible(
        self, cutoff: pd.Timestamp
    ) -> tuple[list[SelectedRecord[InstrumentMetadata]], list[SelectedRecord[InstrumentMapping]]]:
        self.snapshot.require_coverage(cutoff)
        stamp = utc_timestamp(cutoff).value
        cached = self._visible_at.get(stamp)
        if cached is None:
            metadata, mappings = self._scan_visible(cutoff)
            cached = tuple(metadata), tuple(mappings)
            self._visible_at[stamp] = cached
        return list(cached[0]), list(cached[1])

    def _scan_visible(
        self, cutoff: pd.Timestamp
    ) -> tuple[list[SelectedRecord[InstrumentMetadata]], list[SelectedRecord[InstrumentMapping]]]:
        metadata: list[SelectedRecord[InstrumentMetadata]] = []
        mappings: list[SelectedRecord[InstrumentMapping]] = []
        for key in self._keys:
            history = self.snapshot.received_history(key, cutoff)
            if not history:
                continue
            selected = select_as_of(history, key, cutoff)
            version = selected.observation
            if selected.status is not ObservationStatus.AVAILABLE or version is None:
                raise ValueError(f"Unusable authenticated catalog revision: {selected.status}")
            self.snapshot.payload(version)
            if (
                version.measurement_kind is not MeasurementKind.POINT
                or type(version.value) is not tuple
                or len(version.value) != 1
            ):
                raise ValueError(
                    "Expected one catalog body identifier in the authenticated receipt"
                )
            body = self._bodies.get(version.value[0])
            if body is None or body.scope_id != key.instrument_id:
                raise ValueError("Missing catalog body or authenticated body scope mismatch")
            if type(body) is InstrumentMetadata:
                metadata.append(SelectedRecord(body, version))
            else:
                mappings.append(SelectedRecord(cast(InstrumentMapping, body), version))
        return metadata, mappings

    def classify(
        self, identity: InstrumentIdentity, effective_at: pd.Timestamp, cutoff: pd.Timestamp
    ) -> SelectedRecord[InstrumentMetadata]:
        if type(identity) is not InstrumentIdentity:
            raise ValueError("Expected an explicit typed instrument identity")
        at = utc_timestamp(effective_at)
        metadata, _ = self._visible(cutoff)
        return _classify(metadata, identity.instrument_id, at)

    def classify_interval(
        self,
        identity: InstrumentIdentity,
        start_exclusive: pd.Timestamp,
        end_inclusive: pd.Timestamp,
        cutoff: pd.Timestamp,
    ) -> tuple[SelectedRecord[InstrumentMetadata], ...]:
        """Require continuous classification on a right-closed UTC nanosecond interval."""
        if type(identity) is not InstrumentIdentity:
            raise ValueError("Expected an explicit typed instrument identity")
        start, end = utc_timestamp(start_exclusive), utc_timestamp(end_inclusive)
        if start >= end:
            raise ValueError("Expected a nonempty right-closed classification interval")
        metadata, _ = self._visible(cutoff)
        edges = {start + pd.Timedelta(1, unit="ns"), end}
        for item in metadata:
            record = item.record
            if (record.identity.venue, record.identity.market_class) != (
                identity.venue,
                identity.market_class,
            ):
                continue
            edges.update(
                edge
                for edge in (
                    record.valid_from,
                    record.valid_to,
                    record.listed_at,
                    record.lifecycle_end,
                )
                if start < edge <= end
            )
        selected: dict[str, SelectedRecord[InstrumentMetadata]] = {}
        for edge in sorted(edges):
            row = _classify(metadata, identity.instrument_id, edge)
            selected[row.observation.binding_id] = row
        return tuple(selected.values())

    def resolve(
        self, route: InstrumentRoute, effective_at: pd.Timestamp, cutoff: pd.Timestamp
    ) -> InstrumentDecision:
        if type(route) is not InstrumentRoute:
            raise ValueError("Expected an explicit typed instrument route")
        at, cutoff = utc_timestamp(effective_at), utc_timestamp(cutoff)
        metadata, mappings = self._visible(cutoff)
        signal_id = route.signal.instrument_id
        signal = _classify(metadata, signal_id, at)
        matches = [
            item
            for item in mappings
            if item.record.signal_id == signal_id
            and (
                route.execution is None or item.record.execution_id == route.execution.instrument_id
            )
            and item.record.valid_from <= at < item.record.valid_to
        ]
        if not matches:
            raise ValueError("No authenticated signal-to-execution mapping at the requested time")
        if len(matches) != 1:
            raise ValueError("Ambiguous signal-to-execution mapping")
        selected = matches[0]
        mapping = selected.record
        execution = _classify(metadata, mapping.execution_id, at)
        _compatible(signal.record, execution.record, mapping)
        return InstrumentDecision(signal, execution, selected, at, cutoff)


def _classify(
    metadata: list[SelectedRecord[InstrumentMetadata]], identity: str, at: pd.Timestamp
) -> SelectedRecord[InstrumentMetadata]:
    history = [item for item in metadata if item.record.scope_id == identity]
    if not history:
        raise ValueError(f"Unknown instrument or no authenticated metadata by cutoff: {identity}")
    matches = [item for item in history if item.record.valid_from <= at < item.record.valid_to]
    if not matches:
        raise ValueError(f"Missing instrument temporal coverage: {identity}")
    if len(matches) != 1:
        raise ValueError(f"Conflicting metadata for instrument: {identity}")
    selected = matches[0]
    record = selected.record
    terminations = {
        item.record.terminated_at for item in history if item.record.terminated_at is not None
    }
    lifecycle = (
        record.native_instrument_id,
        record.base_asset,
        record.quote_asset,
        record.listed_at,
    )
    if len(terminations) > 1 or any(
        (old.native_instrument_id, old.base_asset, old.quote_asset, old.listed_at) != lifecycle
        or (terminations and old.valid_to > min(terminations))
        for old in (item.record for item in history)
    ):
        raise ValueError("Conflicting lifecycle terms for the same instrument identity")
    market_class = record.identity.market_class
    if market_class is MarketClass.SPOT:
        record._require_spot_terms()
    elif (market_class is MarketClass.LINEAR_PERPETUAL and record.payoff is not Payoff.LINEAR) or (
        market_class is MarketClass.INVERSE_PERPETUAL and record.payoff is not Payoff.INVERSE
    ):
        raise ValueError("Perpetual class contradicts its declared payoff")
    for row in metadata:
        other = row.record
        if (
            other.scope_id != identity
            and other.identity.venue == record.identity.venue
            and other.identity.market_class is record.identity.market_class
            and (
                other.identity.symbol == record.identity.symbol
                or other.native_instrument_id == record.native_instrument_id
            )
            and other.listed_at <= at < other.lifecycle_end
        ):
            raise ValueError("Overlapping lifecycles for the same venue market and native key")
    return selected


def _compatible(
    signal: InstrumentMetadata, execution: InstrumentMetadata, mapping: InstrumentMapping
) -> None:
    execution.require_execution_terms()
    if (
        signal.record_id != mapping.signal_metadata_id
        or execution.record_id != mapping.execution_metadata_id
        or max(signal.valid_from, execution.valid_from) > mapping.valid_from
        or mapping.valid_to > min(signal.valid_to, execution.valid_to)
    ):
        raise ValueError("Mapping does not bind the selected metadata revisions and coverage")
    if signal.identity == execution.identity:
        return
    if (
        signal.identity.market_class is not MarketClass.SPOT
        or signal.identity.venue != execution.identity.venue
        or signal.base_asset != execution.base_asset
        or signal.quote_asset != execution.quote_asset
    ):
        raise ValueError("Incompatible signal and execution markets or asset pair")
