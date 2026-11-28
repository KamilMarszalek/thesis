from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from crypto_quant.provenance.features import CrossSection, Feature, FeatureKey
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    SnapshotPolicy,
    observation_payload,
)
from research.serving.export import ScalerBundle, features_hash
from research.serving.pit import (
    Channel,
    LSTMInputSchema,
    ObservationRequirement,
    RosterRequirement,
    prepare_verified_lstm_input,
    scaler_sha256,
)

T = pd.Timestamp("2026-10-01T00:00:00Z")
H = pd.Timedelta(hours=1)
TARGET = "fixture:spot:AAA"
PEER = "fixture:spot:BBB"
CONTEXT = "fixture:linear:BTC"
TRUST = CaptureTrust("fixture", "fixture-clock", b"l" * 32)


def deliver(source, instrument, event, value, usable, *, sequence=1, bar=False):
    key = ObservationKey(source, instrument, event)
    return Delivery(
        observation_payload(
            key,
            f"v{sequence}",
            sequence,
            value,
            MeasurementKind.COMPLETED_PERIOD if bar else MeasurementKind.POINT,
            period_start=event if bar else None,
            period_end=event + H if bar else None,
        ),
        usable,
        usable,
    )


def scaler(columns):
    columns = list(columns)
    return ScalerBundle(
        columns, np.full(len(columns), 1, np.float32), np.full(len(columns), 2, np.float32)
    )


def test_verified_lstm_handoff_uses_exact_scaler_layout_and_rejects_bypass(tmp_path):
    ledger = CaptureLedger(tmp_path / "observations.sqlite", TRUST)
    rows = ledger.capture(
        (
            deliver("context", CONTEXT, T - H, 5.0, T),
            deliver("context", CONTEXT, T, 7.0, T + H),
            deliver("spot", TARGET, T, 9.0, T + H, bar=True),
            deliver("spot", TARGET, T + H, 11.0, T + 2 * H, bar=True),
        )
    )
    checkpoint = ledger.seal(T + 2 * H)
    channels = (
        Channel(
            "log_return_1h", "fixture-spot-v1", (ObservationRequirement("spot", hourly_bar=True),)
        ),
        Channel(
            "fixture_context",
            "fixture-context-v1",
            (ObservationRequirement("context", 1, CONTEXT),),
        ),
    )
    bundle = scaler(("log_return_1h", "fixture_context"))
    schema = LSTMInputSchema(TARGET, 2, channels, scaler_sha256(bundle))
    a, b, c, d = rows
    features = (
        Feature(FeatureKey(channels[0].recipe_id, TARGET, T), 9.0, (c,)),
        Feature(FeatureKey(channels[1].recipe_id, TARGET, T), 5.0, (a,)),
        Feature(FeatureKey(channels[0].recipe_id, TARGET, T + H), 11.0, (d,)),
        Feature(FeatureKey(channels[1].recipe_id, TARGET, T + H), 7.0, (b,)),
    )

    def handoff(items=features, *, pin=checkpoint, selected_bundle=bundle):
        return prepare_verified_lstm_input(
            items,
            ledger=ledger,
            checkpoint=pin,
            schema=schema,
            bundle=selected_bundle,
            origin=T + H,
            cutoff=T + 2 * H,
            policy=SnapshotPolicy.COHERENT,
        )

    output = handoff()
    assert output.batch.shape == (1, 2, 2)
    assert output.batch.dtype == np.dtype("<f4")
    assert output.batch.flags.c_contiguous and not output.batch.flags.writeable
    np.testing.assert_array_equal(output.batch, [[[4.0, 2.0], [5.0, 3.0]]])
    assert output.features_sha256 == features_hash(bundle.feature_cols)
    assert handoff(reversed(features)).binding_id == output.binding_id
    with pytest.raises(ValueError, match="typed feature"):
        handoff(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="authenticated ledger checkpoint"):
        handoff(pin=None)
    with pytest.raises(ValueError, match="order"):
        handoff(selected_bundle=scaler(reversed(bundle.feature_cols)))
    with pytest.raises(ValueError, match="Scaler"):
        handoff(selected_bundle=replace(bundle, mean=np.zeros(2, np.float32)))
    with pytest.raises(ValueError, match="verified handoff"):
        replace(output, _tensor_bytes=b"\0" * 16)
    with pytest.raises(ValueError, match="exact feature"):
        handoff(features[:-1])
    with pytest.raises(ValueError, match="required observation"):
        handoff((replace(features[0], dependencies=(a,)), *features[1:]))
    with pytest.raises(ValueError, match="finite"):
        handoff((replace(features[0], value=1e300), *features[1:]))


def test_required_peer_and_roster_cannot_be_hidden_from_handoff(tmp_path):
    ledger = CaptureLedger(tmp_path / "observations.sqlite", TRUST)
    target, member, peer = ledger.capture(
        (
            deliver("spot", TARGET, T, 9.0, T + H, bar=True),
            deliver("roster", "test:eligible", T, (TARGET, PEER), T + H),
            deliver("spot", PEER, T, 4.0, T + 2 * H, bar=True),
        )
    )
    checkpoint = ledger.seal(T + 2 * H)
    bundle = scaler(("rank",))
    roster = RosterRequirement(
        "roster", "test:eligible", "peer-v1", (ObservationRequirement("spot", hourly_bar=True),)
    )
    schema = LSTMInputSchema(
        TARGET, 1, (Channel("rank", "rank-v1", (), roster),), scaler_sha256(bundle)
    )
    own = Feature(FeatureKey("peer-v1", TARGET, T), 9.0, (target,))
    other = Feature(FeatureKey("peer-v1", PEER, T), 4.0, (peer,))
    rank = Feature(
        FeatureKey("rank-v1", TARGET, T),
        1.0,
        (member, own, other),
        cross_section=CrossSection(member.key, "peer-v1"),
    )

    def handoff(feature, cutoff):
        return prepare_verified_lstm_input(
            (feature,),
            ledger=ledger,
            checkpoint=checkpoint,
            schema=schema,
            bundle=bundle,
            origin=T,
            cutoff=cutoff,
            policy=SnapshotPolicy.COHERENT,
        )

    with pytest.raises(ValueError, match="exact feature"):
        handoff(rank, T + H)
    with pytest.raises(ValueError, match="roster"):
        handoff(Feature(rank.key, 1.0, (target,)), T + H)
    with pytest.raises(ValueError, match="required observation"):
        handoff(
            replace(rank, dependencies=(member, own, replace(other, dependencies=(target,)))),
            T + 2 * H,
        )
    assert handoff(rank, T + 2 * H).batch.tolist() == [[[0.0]]]


def test_published_handoff_verifies_original_receipts_and_permits_distinct_revisions(tmp_path):
    ledger = CaptureLedger(tmp_path / "observations.sqlite", TRUST)
    (old,) = ledger.capture((deliver("spot", TARGET, T, 5.0, T + H, bar=True),))
    channel_a, channel_b = (
        Channel(name, name, (ObservationRequirement("spot", hourly_bar=True),))
        for name in ("first", "second")
    )
    first = Feature(FeatureKey("first", TARGET, T), 5.0, (old,))
    first = ledger.publish(first, computed_at=T + H, published_at=T + H)
    (new,) = ledger.capture((deliver("spot", TARGET, T, 7.0, T + 2 * H, sequence=2, bar=True),))
    second = Feature(FeatureKey("second", TARGET, T), 7.0, (new,))
    second = ledger.publish(second, computed_at=T + 2 * H, published_at=T + 2 * H)
    bundle = scaler(("first", "second"))
    schema = LSTMInputSchema(TARGET, 1, (channel_a, channel_b), scaler_sha256(bundle))
    checkpoint = ledger.seal(T + 2 * H)

    def handoff(features, cutoff=T + 2 * H):
        return prepare_verified_lstm_input(
            features,
            ledger=ledger,
            checkpoint=checkpoint,
            schema=schema,
            bundle=bundle,
            origin=T,
            cutoff=cutoff,
            policy=SnapshotPolicy.PUBLISHED,
        )

    np.testing.assert_array_equal(handoff((first, second)).batch, [[[2.0, 3.0]]])
    with pytest.raises(ValueError, match="exact feature"):
        handoff((first, second), T + H)
    with pytest.raises(ValueError, match="feature receipt"):
        handoff((first, replace(second, production_receipt_sha256="a" * 64)))


def test_end_to_end_canonical_window(tmp_path):
    import json

    from research.scripts.w9_3b_verified_handoff import run_demo

    result = run_demo(tmp_path)
    json.dumps(result)
    assert all(result["checks"].values())
    assert result["canonical_shape"] == (1, 168, 20)
    assert result["canonical_dtype"] == "<f4"
    assert result["earlier_id"] == result["reopened_earlier_id"] == result["future_perturbed_id"]
    assert result["earlier_id"] != result["later_id"]
    assert result["checks"]["canonical_recipe_bypass_rejected"]
    assert result["checks"]["canonical_incomplete_prefix_rejected"]
    assert result["checks"]["canonical_missing_bar_field_rejected"]
