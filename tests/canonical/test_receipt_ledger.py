import sqlite3
from contextlib import closing
from dataclasses import replace

import pandas as pd
import pytest

from crypto_quant.provenance.features import Feature, FeatureKey
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
)
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    LedgerIntegrityError,
    SnapshotPolicy,
    observation_payload,
)

T = pd.Timestamp("2026-10-01T00:00:00Z")
H = pd.Timedelta(hours=1)
NS = pd.Timedelta(nanoseconds=1)
KEY = ObservationKey("test-spot", "test:AAA", T)
TRUST = CaptureTrust("test-capture", "test-controlled-clock", b"r" * 32)


def delivery(
    value=10.0, sequence=1, *, key=KEY, ready=T + H, measurement=MeasurementKind.COMPLETED_PERIOD
):
    return Delivery(
        observation_payload(
            key,
            f"v{sequence}",
            sequence,
            value,
            measurement,
            period_start=key.event_at if measurement is MeasurementKind.COMPLETED_PERIOD else None,
            period_end=key.event_at + H
            if measurement is MeasurementKind.COMPLETED_PERIOD
            else None,
        ),
        ready,
        ready,
    )


def test_capture_revision_history_cutoff_and_restart(tmp_path):
    path = tmp_path / "capture.sqlite"
    ledger = CaptureLedger(path, TRUST)
    initial = delivery()
    first, duplicate = ledger.capture((initial, initial))
    assert duplicate.binding_id == first.binding_id
    before = ledger.seal(T + H)
    (revised,) = ledger.capture((delivery(11.0, 2, ready=T + 2 * H),))
    after = ledger.seal(T + 2 * H)
    reopened = CaptureLedger(path, TRUST)
    early = reopened.open_snapshot(before)
    full = reopened.open_snapshot(after)
    assert early.history(KEY) == (first,)
    assert full.history(KEY) == (first, revised)
    assert full.select(KEY, T + H - NS).status is ObservationStatus.NOT_YET_AVAILABLE
    assert full.select(KEY, T + H).observation == first
    assert full.select(KEY, T + 2 * H).observation == revised
    with pytest.raises(ValueError, match="coverage"):
        early.select(KEY, T + 2 * H)
    with pytest.raises(ValueError, match="clock|watermark"):
        reopened.capture((delivery(9.0, 3, ready=T + 2 * H),))
    with pytest.raises(ValueError, match="Conflicting"):
        reopened.capture((delivery(20.0, 2, ready=T + 3 * H),))
    assert reopened.open_snapshot(after).history(KEY) == (first, revised)


@pytest.mark.parametrize("tamper", ["payload", "tag", "receipt", "interior_delete", "tail_delete"])
def test_checkpoint_rejects_damaged_or_incomplete_prefix(tmp_path, tamper):
    path = tmp_path / "capture.sqlite"
    ledger = CaptureLedger(path, TRUST)
    ledger.capture((delivery(), delivery(11.0, 2, ready=T + 2 * H)))
    checkpoint = ledger.seal(T + 2 * H)
    edits = {
        "payload": "UPDATE journal SET payload = X'00' WHERE position = 1",
        "tag": "UPDATE journal SET tag = zeroblob(32) WHERE position = 1",
        "receipt": "UPDATE journal SET receipt = X'00' WHERE position = 1",
        "interior_delete": "DELETE FROM journal WHERE position = 2",
        "tail_delete": "DELETE FROM journal WHERE position = 3",
    }
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(edits[tamper])
    with pytest.raises(LedgerIntegrityError):
        ledger.open_snapshot(checkpoint)


def test_statuses_and_observed_authentication_are_distinct(tmp_path):
    ledger = CaptureLedger(tmp_path / "capture.sqlite", TRUST)
    missing = replace(KEY, instrument_id="test:missing")
    unknown = replace(KEY, instrument_id="test:unknown")
    good, invalid, unqualified = ledger.capture(
        (
            delivery(),
            delivery(None, 2, ready=T + 2 * H),
            delivery(key=unknown, ready=T + 2 * H, measurement=MeasurementKind.UNKNOWN),
        )
    )
    checkpoint = ledger.seal(T + 2 * H)
    view = ledger.open_snapshot(checkpoint)
    assert view.select(missing, T + 2 * H).status is ObservationStatus.MISSING
    assert view.select(unknown, T + 2 * H).status is ObservationStatus.AVAILABILITY_UNKNOWN
    assert view.select(KEY, T + 2 * H).observation == invalid
    assert view.select(KEY, T + 2 * H).status is ObservationStatus.RECEIVED_INVALID
    assert view.history(unknown) == (unqualified,)
    forged = replace(good, value=99.0)
    node = Feature(FeatureKey("r", KEY.instrument_id, T), 99.0, (forged,))
    with pytest.raises(LedgerIntegrityError, match="observation"):
        view.verify_features((node,), T + H, SnapshotPolicy.COHERENT)
    object.__setattr__(forged, "binding_id", good.binding_id)
    with pytest.raises(LedgerIntegrityError, match="observation"):
        view.verify_features((node,), T + H, SnapshotPolicy.COHERENT)
    wrong_key = CaptureLedger(ledger.path, replace(TRUST, key=b"X" * 32))
    with pytest.raises(LedgerIntegrityError):
        wrong_key.open_snapshot(checkpoint)


def test_missing_database_is_an_integrity_failure(tmp_path):
    ledger = CaptureLedger(tmp_path / "recorded.sqlite", TRUST)
    checkpoint = ledger.seal(T)
    unavailable = CaptureLedger(tmp_path / "missing.sqlite", TRUST)
    with pytest.raises(LedgerIntegrityError):
        unavailable.open_snapshot(checkpoint)
    assert not unavailable.path.exists()


def test_batch_failure_is_atomic_and_source_order_is_independent_of_arrival(tmp_path):
    ledger = CaptureLedger(tmp_path / "capture.sqlite", TRUST)
    (newest,) = ledger.capture((delivery(sequence=2),))
    late_original = delivery(7.0, 1, ready=T + 2 * H)
    with pytest.raises(ValueError, match="Conflicting"):
        ledger.capture((late_original, delivery(99.0, 2, ready=T + 3 * H)))
    first_prefix = ledger.open_snapshot(ledger.seal(T + H))
    assert first_prefix.history(KEY) == (newest,)
    (older,) = ledger.capture((late_original,))
    (resent,) = ledger.capture((delivery(sequence=2, ready=T + 3 * H),))
    assert resent == newest
    after = ledger.open_snapshot(ledger.seal(T + 3 * H))
    assert after.history(KEY) == (newest, older)
    assert after.select(KEY, T + 3 * H).observation == newest


def test_coherent_policy_rejects_stale_and_published_policy_preserves_revisions(tmp_path):
    ledger = CaptureLedger(tmp_path / "capture.sqlite", TRUST)
    (old,) = ledger.capture((delivery(),))
    first_draft = Feature(FeatureKey("first", KEY.instrument_id, T), 10.0, (old,))
    published_old = ledger.publish(first_draft, computed_at=T + H, published_at=T + H + NS)
    cutoff = T + 2 * H
    (new,) = ledger.capture((delivery(11.0, 2, ready=cutoff),))
    second_draft = Feature(FeatureKey("second", KEY.instrument_id, T), 11.0, (new,))
    published_new = ledger.publish(second_draft, computed_at=cutoff, published_at=cutoff + NS)
    checkpoint = ledger.seal(cutoff + NS)
    view = CaptureLedger(ledger.path, TRUST).open_snapshot(checkpoint)
    view.verify_features((first_draft,), cutoff - NS, SnapshotPolicy.COHERENT)
    with pytest.raises(ValueError, match="Stale"):
        view.verify_features((first_draft, second_draft), cutoff, SnapshotPolicy.COHERENT)
    with pytest.raises(ValueError):
        view.verify_features((published_new,), cutoff, SnapshotPolicy.PUBLISHED)
    object.__setattr__(published_new, "usable_at", cutoff)
    with pytest.raises(ValueError, match="cutoff"):
        view.verify_features((published_new,), cutoff, SnapshotPolicy.PUBLISHED)
    view.verify_features((published_old, published_new), cutoff + NS, SnapshotPolicy.PUBLISHED)
    with pytest.raises(LedgerIntegrityError, match="feature"):
        view.verify_features(
            (replace(published_old, value=4.0),), cutoff + NS, SnapshotPolicy.PUBLISHED
        )


def test_published_dependency_cannot_borrow_another_feature_binding(tmp_path):
    ledger = CaptureLedger(tmp_path / "capture.sqlite", TRUST)
    other_key = replace(KEY, source_id="test-context")
    one, two = ledger.capture((delivery(), delivery(key=other_key)))
    at = T + H
    children = tuple(
        ledger.publish(
            Feature(FeatureKey(recipe, KEY.instrument_id, T), value, (obs,)),
            computed_at=at,
            published_at=at,
        )
        for recipe, value, obs in (("first", 5.0, one), ("second", 8.0, two))
    )
    parent = ledger.publish(
        Feature(FeatureKey("root", KEY.instrument_id, T), 5.0, (children[0],)),
        computed_at=at,
        published_at=at,
    )
    view = ledger.open_snapshot(ledger.seal(at))
    view.verify_features((parent,), at, SnapshotPolicy.PUBLISHED)
    object.__setattr__(children[1], "binding_id", children[0].binding_id)
    object.__setattr__(parent, "dependencies", (children[1],))
    with pytest.raises(LedgerIntegrityError, match="feature binding"):
        view.verify_features((parent,), at, SnapshotPolicy.PUBLISHED)
