"""Authenticated capture journal for bounded local point-in-time qualification."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from hashlib import sha256
from hmac import compare_digest, digest
from math import isfinite
from pathlib import Path

import pandas as pd

from crypto_quant.provenance.contracts import canonical_metadata_bytes
from crypto_quant.provenance.features import Feature, FeatureTiming
from crypto_quant.provenance.observations import (
    AvailabilityEvidence,
    AvailabilityKind,
    MeasurementKind,
    ObservationKey,
    ObservationSelection,
    ObservationStatus,
    ObservationVersion,
    require_identifier,
    require_sha256,
    select_as_of,
    utc_timestamp,
)

_ROOT = "0" * 64
_SCHEMA = "CRYPTO_QUANT_CAPTURE_JOURNAL_V1"
_PAYLOAD_SCHEMA = "CRYPTO_QUANT_NORMALIZED_OBSERVATION_V1"


class LedgerIntegrityError(ValueError):
    """A trusted prefix or authenticated dependency could not be verified."""


class SnapshotPolicy(StrEnum):
    COHERENT = "COHERENT_RETROSPECTIVE_V1"
    PUBLISHED = "PUBLISHED_PROSPECTIVE_V1"


@dataclass(frozen=True, slots=True)
class CaptureTrust:
    """Configured out of band. All holders of the symmetric key are trusted issuers."""

    ledger_id: str
    clock_id: str
    key: bytes = field(repr=False)

    def __post_init__(self) -> None:
        require_identifier(self.ledger_id)
        require_identifier(self.clock_id)
        if type(self.key) is not bytes or len(self.key) < 32:
            raise ValueError("Capture authentication requires at least 32 key bytes")

    def tag(self, receipt: bytes) -> bytes:
        return digest(self.key, receipt, "sha256")


@dataclass(frozen=True, slots=True)
class Delivery:
    """Normalized capture-envelope bytes and clocks measured at trusted ingress and admission."""

    payload: bytes
    received_at: pd.Timestamp
    ingested_at: pd.Timestamp


@dataclass(frozen=True, slots=True)
class LedgerCheckpoint:
    position: int
    head_sha256: str
    covered_through: pd.Timestamp

    def __post_init__(self) -> None:
        if type(self.position) is not int or self.position < 1:
            raise ValueError("Expected a positive checkpoint position")
        require_sha256(self.head_sha256)
        object.__setattr__(self, "covered_through", utc_timestamp(self.covered_through))


def _ns(stamp: pd.Timestamp | None) -> int | None:
    return None if stamp is None else utc_timestamp(stamp).value


def _stamp(value: object) -> pd.Timestamp:
    if type(value) is not int:
        raise ValueError("Expected integer UTC epoch nanoseconds")
    return utc_timestamp(pd.Timestamp(value, unit="ns", tz="UTC"))


def _optional_stamp(value: object) -> pd.Timestamp | None:
    return None if value is None else _stamp(value)


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _object(data: bytes) -> dict:
    result = json.loads(data)
    if type(result) is not dict or canonical_metadata_bytes(result) != data:
        raise ValueError("Expected canonical JSON object bytes")
    return result


def observation_payload(
    key: ObservationKey,
    revision_id: str,
    revision_sequence: int,
    value: float | tuple[str, ...] | None,
    measurement: MeasurementKind,
    *,
    period_start: pd.Timestamp | None = None,
    period_end: pd.Timestamp | None = None,
    published_at: pd.Timestamp | None = None,
    numeric_fields: dict[str, float] | None = None,
) -> bytes:
    """Encode the normalized v1 envelope retained byte-for-byte by the journal."""
    fields = {}
    for name, field_value in (numeric_fields or {}).items():
        require_identifier(name)
        if type(field_value) is not float or not isfinite(field_value):
            raise ValueError("Expected finite binary64 observation fields")
        fields[name] = field_value.hex()
    return canonical_metadata_bytes(
        {
            "schema": _PAYLOAD_SCHEMA,
            "source_id": key.source_id,
            "instrument_id": key.instrument_id,
            "event_ns": key.event_at.value,
            "revision_id": revision_id,
            "revision_sequence": revision_sequence,
            "value": value.hex() if isinstance(value, float) else value,
            "measurement": measurement.value,
            "period_start_ns": _ns(period_start),
            "period_end_ns": _ns(period_end),
            "published_ns": _ns(published_at),
            "numeric_fields": fields,
        }
    )


def _decode_observation(
    payload: bytes, received_at: pd.Timestamp, ingested_at: pd.Timestamp, receipt_sha256: str
) -> ObservationVersion:
    data = _object(payload)
    if data["schema"] != _PAYLOAD_SCHEMA:
        raise ValueError("Unsupported observation payload schema")
    _numeric_fields(data)
    value = data["value"]
    if type(value) is str:
        value = float.fromhex(value)
    elif type(value) is list:
        value = tuple(value)
    elif value is not None:
        raise ValueError("Expected a binary64 encoding, roster, or invalid marker")
    return ObservationVersion(
        key=ObservationKey(data["source_id"], data["instrument_id"], _stamp(data["event_ns"])),
        revision_id=data["revision_id"],
        revision_sequence=data["revision_sequence"],
        value=value,
        payload_sha256=_sha(payload),
        measurement_kind=MeasurementKind(data["measurement"]),
        period_start=_optional_stamp(data["period_start_ns"]),
        period_end=_optional_stamp(data["period_end_ns"]),
        published_at=_optional_stamp(data["published_ns"]),
        received_at=received_at,
        ingested_at=ingested_at,
        availability=AvailabilityEvidence(
            AvailabilityKind.VERIFIED_OBSERVED, ingested_at, receipt_sha256
        ),
    )


def _numeric_fields(data: dict) -> dict[str, float]:
    fields = data["numeric_fields"]
    if type(fields) is not dict:
        raise ValueError("Expected named numeric observation fields")
    values = {}
    for name, encoded in fields.items():
        require_identifier(name)
        value = float.fromhex(encoded)
        if value.hex() != encoded or not isfinite(value):
            raise ValueError("Expected finite canonical binary64 observation fields")
        values[name] = value
    return values


def _feature_payload(feature: Feature) -> bytes:
    cross = feature.cross_section
    return canonical_metadata_bytes(
        {
            "schema": "CRYPTO_QUANT_FEATURE_PUBLICATION_V1",
            "feature_id": feature.key.feature_id,
            "instrument_id": feature.key.instrument_id,
            "event_ns": feature.key.event_at.value,
            "value": float(feature.value).hex(),
            "dependency_ids": [dep.binding_id for dep in feature.dependencies],
            "computed_ns": _ns(feature.computed_at),
            "published_ns": _ns(feature.published_at),
            "peer_recipe": None if cross is None else cross.peer_feature_id,
        }
    )


@dataclass
class _Journal:
    position: int = 0
    head: str = _ROOT
    last_clock: pd.Timestamp | None = None
    checkpoint: LedgerCheckpoint | None = None
    versions: dict[ObservationKey, list[ObservationVersion]] = field(default_factory=dict)
    payloads: dict[str, bytes] = field(default_factory=dict)
    receipts: dict[str, bytes] = field(default_factory=dict)
    revisions: dict[tuple[ObservationKey, str | int], ObservationVersion] = field(
        default_factory=dict
    )

    def existing(self, version: ObservationVersion) -> ObservationVersion | None:
        keys = ((version.key, version.revision_id), (version.key, version.revision_sequence))
        old_id, old_order = (self.revisions.get(key) for key in keys)
        if old_id is None and old_order is None:
            return None
        if (
            old_id is not None
            and old_id is old_order
            and old_id.payload_sha256 == version.payload_sha256
        ):
            return old_id
        raise ValueError(f"Conflicting stored observation revision for {version.key}")

    def add_observation(self, version: ObservationVersion) -> None:
        if self.existing(version) is not None:
            raise ValueError("Duplicate persisted observation revision")
        self.revisions[version.key, version.revision_id] = version
        self.revisions[version.key, version.revision_sequence] = version
        self.versions.setdefault(version.key, []).append(version)


def _authenticated_observation(
    journal: _Journal, version: ObservationVersion
) -> ObservationVersion:
    known = journal.revisions.get((version.key, version.revision_id))
    if (
        known is None
        or known.binding_id != version.binding_id
        or replace(version).binding_id != known.binding_id
    ):
        raise LedgerIntegrityError("Missing or mismatched authenticated observation receipt")
    return known


def _verify_nodes(
    journal: _Journal,
    nodes: Iterable[Feature | ObservationVersion],
    cutoff: pd.Timestamp,
    policy: SnapshotPolicy,
) -> None:
    pending = list(nodes)
    checked: set[int] = set()
    selected: dict[ObservationKey, ObservationSelection] = {}
    while pending:
        node = pending.pop()
        identity = id(node)
        if identity in checked:
            continue
        checked.add(identity)
        if isinstance(node, Feature):
            if node.usable_at > cutoff:
                raise ValueError("Feature unavailable at decision cutoff")
            if policy is SnapshotPolicy.PUBLISHED:
                if replace(node).binding_id != node.binding_id:
                    raise LedgerIntegrityError("Inconsistent authenticated feature binding")
                receipt = journal.receipts.get(node.production_receipt_sha256 or "")
                if node.timing is not FeatureTiming.PROSPECTIVE or receipt != _feature_payload(
                    node
                ):
                    raise LedgerIntegrityError(
                        "Missing or mismatched authenticated feature receipt"
                    )
                if node.published_at is None or node.published_at > cutoff:
                    raise ValueError("Feature publication is after the decision cutoff")
            elif node.timing is not FeatureTiming.RETROSPECTIVE:
                raise ValueError("Coherent reconstruction requires retrospective feature recipes")
            pending.extend(node.dependencies)
            continue

        known = _authenticated_observation(journal, node)
        ready = known.strictly_available_at
        if ready is None or ready > cutoff or known.value is None:
            raise ValueError("Observation unavailable at decision cutoff")
        if policy is SnapshotPolicy.COHERENT:
            if node.key not in selected:
                selected[node.key] = select_as_of(journal.versions[node.key], node.key, cutoff)
            choice = selected[node.key]
            if (
                choice.status is not ObservationStatus.AVAILABLE
                or choice.observation is None
                or choice.observation.binding_id != node.binding_id
            ):
                raise ValueError(f"Stale or inadmissible coherent-snapshot dependency: {node.key}")


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    """A complete verified local prefix relative to the declared checkpoint."""

    checkpoint: LedgerCheckpoint
    _journal: _Journal = field(repr=False)

    def history(self, key: ObservationKey) -> tuple[ObservationVersion, ...]:
        return tuple(self._journal.versions.get(key, ()))

    def received_history(
        self, key: ObservationKey, cutoff: pd.Timestamp
    ) -> tuple[ObservationVersion, ...]:
        """Filter by authenticated ingestion, including received but unusable records."""
        cutoff = self.require_coverage(cutoff)
        return tuple(
            record
            for record in self.history(key)
            if record.ingested_at is not None and record.ingested_at <= cutoff
        )

    def observation_keys(self, source_id: str) -> tuple[ObservationKey, ...]:
        """Enumerate the feed's keys in the authenticated prefix for as-of selection."""
        require_identifier(source_id)
        return tuple(
            sorted(
                (key for key in self._journal.versions if key.source_id == source_id),
                key=lambda key: (key.instrument_id, key.event_at),
            )
        )

    def payload(self, version: ObservationVersion) -> bytes:
        """Return retained, authenticated normalized bytes for an exact version."""
        known = _authenticated_observation(self._journal, version)
        return self._journal.payloads[known.binding_id]

    def numeric_fields(self, version: ObservationVersion) -> dict[str, float]:
        return _numeric_fields(_object(self.payload(version)))

    def require_coverage(self, cutoff: pd.Timestamp) -> pd.Timestamp:
        cutoff = utc_timestamp(cutoff)
        if cutoff > self.checkpoint.covered_through:
            raise ValueError("Decision cutoff exceeds the authenticated ledger coverage")
        return cutoff

    def select(self, key: ObservationKey, cutoff: pd.Timestamp) -> ObservationSelection:
        return select_as_of(self.history(key), key, self.require_coverage(cutoff))

    def require_observation(self, key: ObservationKey, cutoff: pd.Timestamp) -> ObservationVersion:
        selection = self.select(key, cutoff)
        if selection.status is not ObservationStatus.AVAILABLE or selection.observation is None:
            raise ValueError(f"{selection.status}: {key}")
        return selection.observation

    def verify_features(
        self, features: Iterable[Feature], cutoff: pd.Timestamp, policy: SnapshotPolicy
    ) -> None:
        if type(policy) is not SnapshotPolicy:
            raise ValueError("Expected an explicit snapshot policy")
        _verify_nodes(self._journal, features, self.require_coverage(cutoff), policy)


@dataclass(frozen=True, slots=True)
class CaptureLedger:
    """Single SQLite journal, with HMAC-authenticated contents and explicit prefix pins."""

    path: Path
    trust: CaptureTrust

    @contextmanager
    def _writer(self) -> Iterator[tuple[sqlite3.Connection, _Journal]]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS journal (position INTEGER PRIMARY KEY, "
                "receipt BLOB NOT NULL, tag BLOB NOT NULL, payload BLOB NOT NULL)"
            )
            yield db, self._load(db)

    def capture(self, deliveries: Iterable[Delivery]) -> tuple[ObservationVersion, ...]:
        """Append a batch atomically. Byte-identical re-deliveries retain the first receipt."""
        result: list[ObservationVersion] = []
        with self._writer() as (db, journal):
            for delivery in deliveries:
                if type(delivery) is not Delivery or type(delivery.payload) is not bytes:
                    raise ValueError("Expected a typed delivery with exact payload bytes")
                receipt, ingested = (
                    utc_timestamp(delivery.received_at),
                    utc_timestamp(delivery.ingested_at),
                )
                version = _decode_observation(delivery.payload, receipt, ingested, _ROOT)
                old = journal.existing(version)
                if old is not None:
                    result.append(old)
                    continue
                added = self._append(
                    db, journal, "observation", ingested, delivery.payload, receipt
                )
                assert added is not None
                result.append(added)
        return tuple(result)

    def publish(
        self, draft: Feature, *, computed_at: pd.Timestamp, published_at: pd.Timestamp
    ) -> Feature:
        """Issue an authenticated feature production receipt at the trusted capture boundary."""
        if type(draft) is not Feature or draft.timing is not FeatureTiming.RETROSPECTIVE:
            raise ValueError("Expected a feature draft")
        with self._writer() as (db, journal):
            feature = replace(
                draft,
                timing=FeatureTiming.PROSPECTIVE,
                computed_at=computed_at,
                published_at=published_at,
                production_receipt_sha256=_ROOT,
            )
            _verify_nodes(
                journal, feature.dependencies, utc_timestamp(computed_at), SnapshotPolicy.PUBLISHED
            )
            self._append(
                db, journal, "feature", utc_timestamp(published_at), _feature_payload(feature)
            )
            return replace(feature, production_receipt_sha256=journal.head)

    def seal(self, covered_through: pd.Timestamp) -> LedgerCheckpoint:
        """Record a trusted local coverage barrier after draining capture through the cutoff."""
        with self._writer() as (db, journal):
            self._append(db, journal, "checkpoint", utc_timestamp(covered_through), b"")
            assert journal.checkpoint is not None
            return journal.checkpoint

    def open_snapshot(self, checkpoint: LedgerCheckpoint) -> LedgerSnapshot:
        if type(checkpoint) is not LedgerCheckpoint:
            raise ValueError("Expected an explicit authenticated ledger checkpoint")
        uri = self.path.resolve().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as db:
                journal = self._load(db, checkpoint.position)
        except sqlite3.Error as error:
            raise LedgerIntegrityError("Cannot read the declared capture ledger") from error
        if journal.position != checkpoint.position or journal.checkpoint != checkpoint:
            raise LedgerIntegrityError(
                "Declared checkpoint differs from the verified ledger prefix"
            )
        return LedgerSnapshot(checkpoint, journal)

    def _load(self, db: sqlite3.Connection, through: int | None = None) -> _Journal:
        journal = _Journal()
        try:
            if through is None:
                rows = db.execute("SELECT * FROM journal ORDER BY position")
            else:
                rows = db.execute(
                    "SELECT * FROM journal WHERE position <= ? ORDER BY position", (through,)
                )
            for position, receipt, tag, payload in rows:
                self._verify_record(journal, position, receipt, tag, payload)
        except (sqlite3.Error, ValueError, KeyError, TypeError, OverflowError) as error:
            raise LedgerIntegrityError("Missing or corrupted ledger receipt or payload") from error
        return journal

    def _append(
        self,
        db: sqlite3.Connection,
        journal: _Journal,
        kind: str,
        clock: pd.Timestamp,
        payload: bytes,
        received_at: pd.Timestamp | None = None,
    ) -> ObservationVersion | None:
        position = journal.position + 1
        receipt = canonical_metadata_bytes(
            {
                "schema": _SCHEMA,
                "ledger": self.trust.ledger_id,
                "clock_id": self.trust.clock_id,
                "position": position,
                "previous": journal.head,
                "kind": kind,
                "commit_ns": clock.value,
                "received_ns": _ns(received_at),
                "payload_sha256": _sha(payload),
            }
        )
        tag = self.trust.tag(receipt)
        version = self._verify_record(journal, position, receipt, tag, payload)
        db.execute("INSERT INTO journal VALUES (?, ?, ?, ?)", (position, receipt, tag, payload))
        return version

    def _verify_record(
        self, journal: _Journal, position: int, receipt: bytes, tag: bytes, payload: bytes
    ) -> ObservationVersion | None:
        if not compare_digest(self.trust.tag(receipt), tag):
            raise ValueError("Capture receipt authentication failed")
        data = _object(receipt)
        if (
            data["schema"] != _SCHEMA
            or data["ledger"] != self.trust.ledger_id
            or data["clock_id"] != self.trust.clock_id
            or position != journal.position + 1
            or data["position"] != position
            or data["previous"] != journal.head
            or data["payload_sha256"] != _sha(payload)
        ):
            raise ValueError("Capture receipt identity or prefix mismatch")
        clock = _stamp(data["commit_ns"])
        checkpoint = journal.checkpoint
        kind = data["kind"]
        if (journal.last_clock is not None and clock < journal.last_clock) or (
            kind != "checkpoint" and checkpoint is not None and clock <= checkpoint.covered_through
        ):
            raise ValueError("Capture clock is behind a known clock or coverage watermark")
        head = _sha(receipt + tag)
        version = None
        if kind == "observation":
            version = _decode_observation(payload, _stamp(data["received_ns"]), clock, head)
            journal.add_observation(version)
            journal.payloads[version.binding_id] = payload
        elif kind == "feature":
            if _stamp(_object(payload)["published_ns"]) != clock:
                raise ValueError("Feature receipt publication clock mismatch")
            journal.receipts[head] = payload
        elif kind == "checkpoint" and payload == b"":
            journal.checkpoint = LedgerCheckpoint(position, head, clock)
        else:
            raise ValueError("Unsupported capture receipt kind")
        journal.position, journal.head, journal.last_clock = position, head, clock
        return version
