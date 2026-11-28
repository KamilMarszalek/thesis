"""Strict prospective observation provenance and cutoff-local revision selection."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from math import isfinite

import pandas as pd

from crypto_quant.provenance.contracts import canonical_metadata_bytes


class AvailabilityKind(StrEnum):
    VERIFIED_OBSERVED = "VERIFIED_OBSERVED"
    PROVIDER_PUBLICATION = "PROVIDER_PUBLICATION"
    ASSUMED = "ASSUMED"
    UNKNOWN = "UNKNOWN"


class MeasurementKind(StrEnum):
    POINT = "POINT"
    COMPLETED_PERIOD = "COMPLETED_PERIOD"
    UNKNOWN = "UNKNOWN"


class ObservationStatus(StrEnum):
    MISSING = "MISSING"
    NOT_YET_AVAILABLE = "NOT_YET_AVAILABLE"
    AVAILABLE = "AVAILABLE"
    RECEIVED_INVALID = "RECEIVED_INVALID"
    AVAILABILITY_UNKNOWN = "AVAILABILITY_UNKNOWN"


def utc_timestamp(value: pd.Timestamp) -> pd.Timestamp:
    """Accept explicit UTC and normalize to signed epoch nanoseconds without rounding."""
    if type(value) is not pd.Timestamp or str(value.tz) != "UTC":
        raise ValueError("Expected an explicit UTC pandas Timestamp")
    try:
        return value.as_unit("ns", round_ok=False)
    except (OverflowError, ValueError) as error:
        raise ValueError("Expected an exactly representable UTC nanosecond timestamp") from error


def require_identifier(value: str) -> None:
    if type(value) is not str or not value or value != value.strip() or not value.isprintable():
        raise ValueError("Expected a nonempty, unambiguous identifier")


def require_sha256(value: str) -> None:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")


def provenance_id(metadata: dict) -> str:
    return "sha256:" + sha256(canonical_metadata_bytes(metadata)).hexdigest()


@dataclass(frozen=True, slots=True)
class ObservationKey:
    """Source/feed, stable instrument or scope, and exact event label."""

    source_id: str
    instrument_id: str
    event_at: pd.Timestamp

    def __post_init__(self) -> None:
        require_identifier(self.source_id)
        require_identifier(self.instrument_id)
        object.__setattr__(self, "event_at", utc_timestamp(self.event_at))


@dataclass(frozen=True, slots=True)
class AvailabilityEvidence:
    """Reference to upstream evidence. This type checks claims and never opens the receipt."""

    kind: AvailabilityKind
    effective_at: pd.Timestamp | None = None
    evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        if type(self.kind) is not AvailabilityKind:
            raise ValueError("Expected a typed availability classification")
        if self.evidence_sha256 is not None:
            require_sha256(self.evidence_sha256)
        if self.kind is AvailabilityKind.UNKNOWN:
            if self.effective_at is not None:
                raise ValueError("Unknown availability cannot assert an effective timestamp")
        elif self.effective_at is None or self.evidence_sha256 is None:
            raise ValueError("An availability claim requires its clock and evidence digest")
        else:
            object.__setattr__(self, "effective_at", utc_timestamp(self.effective_at))


@dataclass(frozen=True, slots=True)
class ObservationVersion:
    """One immutable producer-normalized revision. None denotes a received invalid payload.

    The feed contract supplies a monotonic revision sequence per key, independent of arrival
    order, and a one-to-one sequence/revision ID. Identical canonical records may repeat.
    """

    key: ObservationKey
    revision_id: str
    revision_sequence: int
    payload_sha256: str
    value: float | tuple[str, ...] | None
    measurement_kind: MeasurementKind
    availability: AvailabilityEvidence
    period_start: pd.Timestamp | None = None
    period_end: pd.Timestamp | None = None
    published_at: pd.Timestamp | None = None
    received_at: pd.Timestamp | None = None
    ingested_at: pd.Timestamp | None = None
    binding_id: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            type(self.key) is not ObservationKey
            or type(self.availability) is not AvailabilityEvidence
        ):
            raise ValueError("Expected a typed observation key and availability evidence")
        if type(self.measurement_kind) is not MeasurementKind:
            raise ValueError("Expected a typed measurement classification")
        require_identifier(self.revision_id)
        require_sha256(self.payload_sha256)
        if type(self.revision_sequence) is not int or self.revision_sequence < 0:
            raise ValueError("Expected a nonnegative source revision sequence")
        for name in ("period_start", "period_end", "published_at", "received_at", "ingested_at"):
            stamp = getattr(self, name)
            if stamp is not None:
                object.__setattr__(self, name, utc_timestamp(stamp))
        self._validate_clocks()

        value = self.value
        if isinstance(value, tuple):
            for member in value:
                require_identifier(member)
            if type(value) is not tuple or tuple(sorted(set(value))) != value:
                raise ValueError("Universe membership must be sorted and unique")
        elif value is not None and (type(value) is not float or not isfinite(value)):
            raise ValueError("Expected a finite float, immutable membership, or invalid marker")

        object.__setattr__(
            self,
            "binding_id",
            provenance_id(
                {
                    "schema": "CRYPTO_QUANT_OBSERVATION_VERSION_V1",
                    "source_id": self.key.source_id,
                    "instrument_id": self.key.instrument_id,
                    "event_ns": self.key.event_at.value,
                    "measurement_kind": self.measurement_kind.value,
                    "period_start_ns": _ns(self.period_start),
                    "period_end_ns": _ns(self.period_end),
                    "published_ns": _ns(self.published_at),
                    "received_ns": _ns(self.received_at),
                    "ingested_ns": _ns(self.ingested_at),
                    "effective_ns": _ns(self.availability.effective_at),
                    "availability_kind": self.availability.kind.value,
                    "evidence_sha256": self.availability.evidence_sha256,
                    "revision_id": self.revision_id,
                    "revision_sequence": self.revision_sequence,
                    "payload_sha256": self.payload_sha256,
                    "value": value.hex() if isinstance(value, float) else value,
                }
            ),
        )

    def _validate_clocks(self) -> None:
        start, end = self.period_start, self.period_end
        event = self.key.event_at
        if (start is None) != (end is None):
            raise ValueError("Measurement period requires both boundaries")
        if start is not None and end is not None:
            if (
                self.measurement_kind is MeasurementKind.POINT
                or not start < end
                or not start <= event <= end
            ):
                raise ValueError("Invalid measurement period or event label")
        elif self.measurement_kind is MeasurementKind.COMPLETED_PERIOD:
            raise ValueError("A completed measurement requires its period")
        earliest = event if end is None else end
        publication, receipt, commit = self.published_at, self.received_at, self.ingested_at
        clocks = [clock for clock in (earliest, publication, receipt, commit) if clock is not None]
        if clocks != sorted(clocks) or (commit is not None and receipt is None):
            raise ValueError("Expected measurement completion, publication, receipt, commit order")
        effective = self.availability.effective_at
        if effective is not None and effective < clocks[-1]:
            raise ValueError("Effective availability predates a known clock")
        if self.availability.kind is AvailabilityKind.VERIFIED_OBSERVED and commit is None:
            raise ValueError(
                "Verified availability requires local receipt and usable commit clocks"
            )
        if self.availability.kind is AvailabilityKind.PROVIDER_PUBLICATION and publication is None:
            raise ValueError("Publication evidence requires a provider publication clock")

    @property
    def strictly_available_at(self) -> pd.Timestamp | None:
        if (
            self.availability.kind is AvailabilityKind.VERIFIED_OBSERVED
            and self.measurement_kind is not MeasurementKind.UNKNOWN
        ):
            return self.availability.effective_at
        return None


def _ns(stamp: pd.Timestamp | None) -> int | None:
    return None if stamp is None else stamp.value


@dataclass(frozen=True, slots=True)
class ObservationSelection:
    status: ObservationStatus
    observation: ObservationVersion | None = None


def select_as_of(
    records: Iterable[ObservationVersion], key: ObservationKey, cutoff: pd.Timestamp
) -> ObservationSelection:
    """Select the highest source revision visible at an inclusive UTC cutoff.

    Conflicts are evaluated within the visible prefix. Unqualified and later records cannot
    supersede a verified revision or turn a valid historical input into a conflict.
    """
    cutoff = utc_timestamp(cutoff)
    by_sequence: dict[int, ObservationVersion] = {}
    by_revision: dict[str, ObservationVersion] = {}
    unknown = delayed = False
    for row in records:
        if row.key != key:
            continue
        available = row.strictly_available_at
        if available is None:
            unknown = True
            continue
        if available > cutoff:
            delayed = True
            continue
        for prior in (by_sequence.get(row.revision_sequence), by_revision.get(row.revision_id)):
            if prior is not None and prior.binding_id != row.binding_id:
                raise ValueError(f"Conflicting visible observation revisions for {key}")
        by_sequence[row.revision_sequence] = row
        by_revision[row.revision_id] = row
    if by_sequence:
        latest = by_sequence[max(by_sequence)]
        status = (
            ObservationStatus.RECEIVED_INVALID
            if latest.value is None
            else ObservationStatus.AVAILABLE
        )
        return ObservationSelection(status, latest)
    if unknown:
        return ObservationSelection(ObservationStatus.AVAILABILITY_UNKNOWN)
    if delayed:
        return ObservationSelection(ObservationStatus.NOT_YET_AVAILABLE)
    return ObservationSelection(ObservationStatus.MISSING)


def require_observation(
    records: Iterable[ObservationVersion], key: ObservationKey, cutoff: pd.Timestamp
) -> ObservationVersion:
    """Consume the selected version or fail closed with the exact status and key."""
    result = select_as_of(records, key, cutoff)
    if result.status is not ObservationStatus.AVAILABLE or result.observation is None:
        raise ValueError(f"{result.status}: {key}")
    return result.observation
