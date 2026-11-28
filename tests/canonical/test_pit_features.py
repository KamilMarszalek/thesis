from dataclasses import replace
from hashlib import sha256
from math import log

import pandas as pd
import pytest

from crypto_quant.predictions.pit import InputMode, assemble_temporal_input
from crypto_quant.provenance.features import CrossSection, Feature, FeatureKey, FeatureTiming
from crypto_quant.provenance.observations import (
    AvailabilityEvidence,
    AvailabilityKind,
    MeasurementKind,
    ObservationKey,
    ObservationVersion,
)
from research.scripts.w9_3_pit_demo import (
    CHANNELS,
    CONTEXT,
    HOUR,
    ORIGIN,
    RANK,
    RET,
    TARGET,
    build_demo_input,
    demo_records,
    run_demo,
)

RECEIPT = "a" * 64


def point(event_at: pd.Timestamp, ready_at: pd.Timestamp) -> ObservationVersion:
    return ObservationVersion(
        key=ObservationKey("fixture", TARGET, event_at),
        revision_id="r1",
        revision_sequence=1,
        payload_sha256=sha256(b"1.0").hexdigest(),
        value=1.0,
        measurement_kind=MeasurementKind.POINT,
        received_at=ready_at,
        ingested_at=ready_at,
        availability=AvailabilityEvidence(AvailabilityKind.VERIFIED_OBSERVED, ready_at, RECEIPT),
    )


def feature(slot: pd.Timestamp, *deps: ObservationVersion | Feature) -> Feature:
    return Feature(FeatureKey("ch-v1", TARGET, slot), 1.0, deps)


def assemble(features, *, clock=ORIGIN + HOUR, hours=2, mode=InputMode.RETROSPECTIVE):
    return assemble_temporal_input(
        features,
        schema_id="test-input-v1",
        channel_ids=("ch-v1",),
        instrument_id=TARGET,
        origin=ORIGIN,
        cutoff=clock,
        hours=hours,
        mode=mode,
    )


def test_dependencies_propagate_whole_graph_and_bind_payload_revisions():
    slot = ORIGIN - HOUR
    first = point(slot, slot)
    last = point(ORIGIN, ORIGIN + HOUR)
    child = feature(slot, first)
    derived = feature(ORIGIN, child, last)
    assert child.information_at == slot
    assert derived.information_at == ORIGIN + HOUR
    different = feature(ORIGIN, child, replace(last, payload_sha256="b" * 64))
    assert different.binding_id != derived.binding_id
    with pytest.raises(ValueError, match="after.*slot"):
        feature(slot, last)
    with pytest.raises(ValueError, match="dependencies"):
        feature(slot)
    with pytest.raises(ValueError, match="admissible"):
        feature(ORIGIN, replace(last, value=None))
    with pytest.raises(ValueError, match="admissible"):
        feature(
            ORIGIN,
            replace(last, availability=AvailabilityEvidence(AvailabilityKind.UNKNOWN)),
        )


def test_retrospective_computation_time_does_not_backdate_prospective_publication():
    row = point(ORIGIN, ORIGIN + HOUR)
    replay = feature(ORIGIN, row)
    later = replace(replay, computed_at=ORIGIN + 100 * HOUR)
    assert later.information_at == replay.information_at == ORIGIN + HOUR
    assert later.binding_id == replay.binding_id
    assert assemble((later,), hours=1).binding_id == assemble((replay,), hours=1).binding_id
    with pytest.raises(ValueError, match="admissible"):
        assemble((later,), hours=1, mode=InputMode.PROSPECTIVE)
    with pytest.raises(ValueError, match="publication"):
        replace(replay, timing=FeatureTiming.PROSPECTIVE)
    with pytest.raises(ValueError, match="receipt"):
        replace(
            replay,
            timing=FeatureTiming.PROSPECTIVE,
            computed_at=ORIGIN + HOUR,
            published_at=ORIGIN + 2 * HOUR,
        )

    live = replace(
        replay,
        timing=FeatureTiming.PROSPECTIVE,
        computed_at=ORIGIN + HOUR,
        published_at=ORIGIN + 2 * HOUR,
        production_receipt_sha256=RECEIPT,
    )
    assert live.information_at == ORIGIN + HOUR
    with pytest.raises(ValueError, match="admissible"):
        assemble((live,), hours=1, mode=InputMode.PROSPECTIVE)
    actual = assemble((live,), clock=live.usable_at, hours=1, mode=InputMode.PROSPECTIVE)
    assert actual.values == ((1.0,),)
    with pytest.raises(ValueError, match="dependencies"):
        replace(live, dependencies=(replay,))
    parent = feature(ORIGIN, live)
    assert parent.information_at == live.information_at
    with pytest.raises(ValueError, match="admissible"):
        assemble((parent,), hours=1)


def test_exact_temporal_window_rejects_old_nearest_slot_and_late_required_feature():
    slot = ORIGIN - HOUR
    required = point(slot, ORIGIN + 2 * HOUR)
    latest = feature(ORIGIN, point(ORIGIN, ORIGIN))
    older = feature(slot - HOUR, point(slot - HOUR, slot - HOUR))
    with pytest.raises(ValueError, match="admissible"):
        assemble((older, latest, feature(slot, required)))
    final = assemble((latest, feature(slot, required)), clock=ORIGIN + 2 * HOUR)
    assert tuple(row[0].key.event_at for row in final.rows) == (slot, ORIGIN)
    assert final.values == ((1.0, 1.0),)


def test_temporal_conflicts_are_cutoff_local_and_order_independent():
    base = feature(ORIGIN, point(ORIGIN, ORIGIN))
    duplicate = replace(base)
    future = feature(ORIGIN, point(ORIGIN, ORIGIN + 2 * HOUR))
    first = assemble((base, future, duplicate), hours=1)
    second = assemble((future, duplicate, base), hours=1)
    assert first.binding_id == second.binding_id
    with pytest.raises(ValueError, match="Conflicting"):
        assemble((base, future), clock=ORIGIN + 2 * HOUR, hours=1)
    with pytest.raises(ValueError, match="origin"):
        assemble((base,), clock=ORIGIN - HOUR, hours=1)
    with pytest.raises(ValueError, match="UTC"):
        assemble((base,), clock=ORIGIN.tz_localize(None), hours=1)


def test_temporal_receipt_cannot_be_rebuilt_with_a_different_cutoff():
    late = feature(ORIGIN, point(ORIGIN, ORIGIN + 2 * HOUR))
    receipt = assemble((late,), hours=1, clock=ORIGIN + 2 * HOUR)
    with pytest.raises(ValueError, match="assembler"):
        replace(receipt, cutoff=ORIGIN)


def test_shared_observation_revision_cannot_disagree_across_dependencies_or_channels():
    base = point(ORIGIN, ORIGIN)
    conflict = replace(base, payload_sha256="c" * 64, value=2.0)
    with pytest.raises(ValueError, match="Conflicting visible observation"):
        feature(ORIGIN, base, conflict)

    def decision(second: ObservationVersion):
        return assemble_temporal_input(
            (feature(ORIGIN, base), Feature(FeatureKey("ch2-v1", TARGET, ORIGIN), 2.0, (second,))),
            schema_id="test-input-v1",
            channel_ids=("ch-v1", "ch2-v1"),
            instrument_id=TARGET,
            origin=ORIGIN,
            cutoff=ORIGIN,
            hours=1,
            mode=InputMode.RETROSPECTIVE,
        )

    with pytest.raises(ValueError, match="Conflicting visible observation"):
        decision(conflict)
    legitimate = replace(conflict, revision_sequence=2, revision_id="r2")
    assert decision(legitimate).values == ((1.0,), (2.0,))


def test_declared_cross_section_requires_the_exact_roster_and_every_peer():
    snapshot = build_demo_input(demo_records(), cutoff=ORIGIN + HOUR)
    older, latest = (row[1] for row in snapshot.rows)
    membership = latest.dependencies[0]
    assert isinstance(membership, ObservationVersion)
    population = CrossSection(membership.key, RET)
    declared = replace(latest, cross_section=population)
    assert declared.cross_section == population
    with pytest.raises(ValueError, match="cross-section"):
        replace(declared, cross_section=None)
    for wrong_dependencies in (
        latest.dependencies[:-1],
        (older.dependencies[0], *latest.dependencies[1:]),
        (
            replace(membership, key=replace(membership.key, source_id="different")),
            *latest.dependencies[1:],
        ),
        (membership, latest.dependencies[1], latest.dependencies[1], latest.dependencies[3]),
    ):
        with pytest.raises(ValueError, match="roster|peer"):
            replace(declared, dependencies=wrong_dependencies)


def test_demo_matches_log_return_average_tie_rank_and_exact_context_lag():
    rows = demo_records()
    early = build_demo_input(rows, cutoff=ORIGIN + HOUR)
    assert early.channel_ids == CHANNELS == (RET, RANK, CONTEXT)
    assert early.values[0] == pytest.approx((log(1.1), log(1.1)))
    assert early.values[1] == (5 / 6, 5 / 6)
    assert early.values[2] == (7.0, 8.0)
    for slot, row in enumerate(early.rows):
        rank = row[1]
        membership = rank.dependencies[0]
        assert isinstance(membership, ObservationVersion)
        assert membership.key.event_at == ORIGIN - (1 - slot) * HOUR
        assert isinstance(membership.value, tuple)
        assert len(membership.value) == 3
        assert len(rank.dependencies) == 4
        assert rank.cross_section is not None
        context = row[2]
        assert isinstance(context.dependencies[0], ObservationVersion)
        assert context.dependencies[0].key.event_at == ORIGIN - (49 - slot) * HOUR


def test_synthetic_adapter_demonstrates_future_exclusion_and_later_revision_admission():
    outcome = run_demo()
    assert all(outcome["checks"].values())
    assert outcome["earlier_binding_id"] == outcome["future_perturbed_binding_id"]
    assert outcome["earlier_binding_id"] != outcome["later_binding_id"]
