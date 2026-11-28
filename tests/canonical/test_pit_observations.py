from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from itertools import permutations

import pandas as pd
import pytest

from crypto_quant.provenance.observations import (
    AvailabilityEvidence,
    AvailabilityKind,
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
    ObservationVersion,
    require_observation,
    select_as_of,
)

START = pd.Timestamp("2026-01-01T00:00:00Z")
HOUR = pd.Timedelta(hours=1)
NS = pd.Timedelta(nanoseconds=1)
END = START + HOUR
KEY = ObservationKey("spot:close", "venue:spot:AAA", START)
RECEIPT = "a" * 64


def version(
    sequence: int = 0, clock: pd.Timestamp = END, value: float | None = 100.0
) -> ObservationVersion:
    payload = sha256(repr(value).encode()).hexdigest()
    return ObservationVersion(
        key=KEY,
        revision_id=f"r{sequence}",
        revision_sequence=sequence,
        payload_sha256=payload,
        value=value,
        measurement_kind=MeasurementKind.COMPLETED_PERIOD,
        period_start=START,
        period_end=END,
        received_at=clock,
        ingested_at=clock,
        availability=AvailabilityEvidence(AvailabilityKind.VERIFIED_OBSERVED, clock, RECEIPT),
    )


@pytest.mark.parametrize(
    "stamp",
    [
        "2026-01-01T00:00:00Z",
        pd.Timestamp("2026-01-01T00:00:00"),
        pd.Timestamp("2026-01-01T01:00:00+01:00"),
        pd.Timestamp("2500-01-01T00:00:00Z"),
        pd.NaT,
    ],
)
def test_rejects_non_utc_or_unrepresentable_timestamp(stamp):
    with pytest.raises(ValueError):
        ObservationKey("spot:close", "venue:spot:AAA", stamp)
    with pytest.raises(ValueError):
        select_as_of((), KEY, stamp)


def test_nanosecond_cutoff_and_lossless_source_precision():
    row = version(clock=END + NS)
    assert select_as_of((row,), KEY, END).status is ObservationStatus.NOT_YET_AVAILABLE
    assert require_observation((row,), KEY, END + NS) == row
    same_close = replace(version(), received_at=END.as_unit("us"))
    assert same_close.binding_id == version().binding_id


@pytest.mark.parametrize(
    "field",
    ["period_end", "period_start", "published_at", "received_at", "ingested_at"],
)
def test_every_observation_clock_has_explicit_utc(field):
    with pytest.raises(ValueError, match="UTC"):
        replace(version(), **{field: END.tz_localize(None)})


def test_completed_bar_and_clock_chain_are_enforced():
    with pytest.raises(ValueError):
        version(clock=END - NS)
    row = version(clock=END + NS)
    with pytest.raises(ValueError):
        replace(row, period_end=None)
    with pytest.raises(ValueError):
        replace(row, published_at=END - NS)
    with pytest.raises(ValueError):
        replace(row, published_at=END + 2 * NS)
    with pytest.raises(ValueError):
        replace(row, ingested_at=END)
    with pytest.raises(ValueError):
        replace(row, availability=AvailabilityEvidence(AvailabilityKind.UNKNOWN, END))
    with pytest.raises(ValueError):
        replace(row, received_at=None)
    with pytest.raises(ValueError):
        replace(row, ingested_at=None)
    with pytest.raises(ValueError):
        replace(row, ingested_at=END + 2 * NS)


def test_publication_without_local_receipt_and_modeled_delay_fail_closed():
    published = replace(
        version(),
        published_at=END,
        received_at=None,
        ingested_at=None,
        availability=AvailabilityEvidence(AvailabilityKind.PROVIDER_PUBLICATION, END, RECEIPT),
    )
    assumed = replace(
        published,
        availability=AvailabilityEvidence(AvailabilityKind.ASSUMED, END + 48 * HOUR, RECEIPT),
    )
    for row in (published, assumed):
        assert select_as_of((row,), KEY, END + 72 * HOUR).status is (
            ObservationStatus.AVAILABILITY_UNKNOWN
        )
    with pytest.raises(ValueError):
        replace(published, published_at=None)


def test_missing_publication_is_ok_with_local_proof_but_unknown_measurement_is_not():
    row = version()
    assert row.published_at is None
    assert require_observation((row,), KEY, END) is row
    uncertain = replace(row, measurement_kind=MeasurementKind.UNKNOWN)
    assert select_as_of((uncertain,), KEY, END).status is ObservationStatus.AVAILABILITY_UNKNOWN


def test_late_archive_receipt_cannot_backdate_effective_availability():
    with pytest.raises(ValueError):
        replace(version(), received_at=END + 48 * HOUR, ingested_at=END + 48 * HOUR)
    late = version(clock=END + 48 * HOUR)
    assert select_as_of((late,), KEY, END).status is ObservationStatus.NOT_YET_AVAILABLE


def test_identical_duplicates_and_out_of_order_arrival_use_source_revision_sequence():
    old = version(0, END + 2 * HOUR)
    first = version(1, END, 110.0)
    corrected = version(2, END + HOUR, 120.0)
    for rows in permutations((old, first, corrected, replace(first))):
        assert require_observation(rows, KEY, END) == first
        assert require_observation(rows, KEY, END + HOUR) == corrected
        assert require_observation(rows, KEY, END + 2 * HOUR) == corrected
    with pytest.raises(FrozenInstanceError):
        first.value = 120.0  # ty: ignore[invalid-assignment]


def test_conflicting_revisions_are_rejected_only_when_both_are_visible():
    original = version()
    late_conflict = version(0, END + HOUR, 90.0)
    assert require_observation((original, late_conflict), KEY, END) == original
    for conflict in (
        late_conflict,
        replace(late_conflict, revision_id="different"),
        replace(late_conflict, revision_sequence=1),
    ):
        with pytest.raises(ValueError, match="Conflicting"):
            select_as_of((original, conflict), KEY, END + HOUR)


def test_missing_unknown_and_invalid_are_distinct_and_no_fallback_to_old_revision():
    old = version()
    invalid = version(1, END + HOUR, None)
    unknown = replace(
        version(2, END + 2 * HOUR),
        availability=AvailabilityEvidence(AvailabilityKind.UNKNOWN),
    )
    assert select_as_of((), KEY, END).status is ObservationStatus.MISSING
    assert select_as_of((unknown,), KEY, END).status is ObservationStatus.AVAILABILITY_UNKNOWN
    assert require_observation((old, unknown), KEY, END + 3 * HOUR) is old
    result = select_as_of((old, invalid), KEY, END + HOUR)
    assert result.status is ObservationStatus.RECEIVED_INVALID
    assert result.observation is invalid
    with pytest.raises(ValueError, match="RECEIVED_INVALID"):
        require_observation((old, invalid), KEY, END + HOUR)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, ("B", "A"), ("A", "A")])
def test_rejects_ambiguous_payload_values(value):
    with pytest.raises(ValueError):
        version(value=value)
