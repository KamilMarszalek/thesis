"""Run a deterministic W9.3 information-availability demonstration with invented inputs."""

import json
from collections.abc import Iterable
from dataclasses import replace
from math import log

import pandas as pd

from crypto_quant.predictions.pit import HOUR, InputMode, TemporalInput, assemble_temporal_input
from crypto_quant.provenance.features import CrossSection, Feature, FeatureKey
from crypto_quant.provenance.observations import (
    AvailabilityEvidence,
    AvailabilityKind,
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
    ObservationVersion,
    provenance_id,
    require_observation,
    select_as_of,
    utc_timestamp,
)

ORIGIN = pd.Timestamp("2026-01-03T12:00:00Z")
TARGET = "demo:spot:AAA"
PEERS = (TARGET, "demo:spot:BBB", "demo:spot:CCC")
CONTEXT_INSTRUMENT = "demo:linear:BTCUSDT"
UNIVERSE = "demo:spot-universe"
SPOT_SOURCE = "demo:spot-close"
CONTEXT_SOURCE = "demo:open-interest"
MEMBERSHIP_SOURCE = "demo:eligibility"
RET = "spot_log_return_1h_v1"
RANK = "spot_log_return_rank_1h_v1"
CONTEXT = "btc_open_interest_exact_lag48_v1"
CHANNELS = (RET, RANK, CONTEXT)


def _close(row: ObservationVersion) -> float:
    if (
        row.measurement_kind is not MeasurementKind.COMPLETED_PERIOD
        or row.period_start != row.key.event_at
        or row.period_end != row.key.event_at + HOUR
        or not isinstance(row.value, float)
        or row.value <= 0
    ):
        raise ValueError("Expected a positive close for the completed exact hourly bar")
    return row.value


def _spot_return(
    rows: tuple[ObservationVersion, ...],
    instrument: str,
    slot: pd.Timestamp,
    cutoff: pd.Timestamp,
) -> Feature:
    old = require_observation(rows, ObservationKey(SPOT_SOURCE, instrument, slot - HOUR), cutoff)
    new = require_observation(rows, ObservationKey(SPOT_SOURCE, instrument, slot), cutoff)
    return Feature(FeatureKey(RET, instrument, slot), log(_close(new) / _close(old)), (old, new))


def build_demo_input(
    observations: Iterable[ObservationVersion],
    *,
    cutoff: pd.Timestamp,
    origin: pd.Timestamp = ORIGIN,
) -> TemporalInput:
    """Use all peers in a verified exact-slot roster and a two-hour target window."""
    rows = tuple(observations)
    origin, cutoff = utc_timestamp(origin), utc_timestamp(cutoff)
    features: list[Feature] = []
    for slot in (origin - HOUR, origin):
        roster_key = ObservationKey(MEMBERSHIP_SOURCE, UNIVERSE, slot)
        membership = require_observation(rows, roster_key, cutoff)
        if not isinstance(membership.value, tuple) or TARGET not in membership.value:
            raise ValueError("Target must belong to the qualified exact-slot roster")
        peer_returns = {peer: _spot_return(rows, peer, slot, cutoff) for peer in membership.value}
        own = peer_returns[TARGET]
        below = sum(peer.value < own.value for peer in peer_returns.values())
        tied = sum(peer.value == own.value for peer in peer_returns.values())
        rank = (below + (tied + 1) / 2) / len(peer_returns)

        context = require_observation(
            rows, ObservationKey(CONTEXT_SOURCE, CONTEXT_INSTRUMENT, slot - 48 * HOUR), cutoff
        )
        if not isinstance(context.value, float):
            raise ValueError("Expected a finite BTC context observation")
        features.extend(
            (
                own,
                Feature(
                    FeatureKey(RANK, TARGET, slot),
                    rank,
                    (membership, *peer_returns.values()),
                    cross_section=CrossSection(roster_key, RET),
                ),
                Feature(FeatureKey(CONTEXT, TARGET, slot), context.value, (context,)),
            )
        )
    return assemble_temporal_input(
        features,
        schema_id="demo-two-hour-input-v1",
        channel_ids=CHANNELS,
        instrument_id=TARGET,
        origin=origin,
        cutoff=cutoff,
        hours=2,
        mode=InputMode.RETROSPECTIVE,
    )


def _synthetic_revision(
    key: ObservationKey,
    value: float | tuple[str, ...],
    received_at: pd.Timestamp,
    *,
    sequence: int = 0,
) -> ObservationVersion:
    """Issue fixture-only clocks and identities, with no connection to a provider."""
    is_bar = key.source_id == SPOT_SOURCE
    payload = provenance_id({"fixture_value": value}).removeprefix("sha256:")
    receipt = provenance_id(
        {
            "fixture_source": key.source_id,
            "instrument_id": key.instrument_id,
            "event_ns": key.event_at.value,
            "received_ns": received_at.value,
            "revision_sequence": sequence,
            "payload_sha256": payload,
        }
    ).removeprefix("sha256:")
    return ObservationVersion(
        key=key,
        revision_id=f"r{sequence}",
        revision_sequence=sequence,
        payload_sha256=payload,
        value=value,
        measurement_kind=MeasurementKind.COMPLETED_PERIOD if is_bar else MeasurementKind.POINT,
        availability=AvailabilityEvidence(AvailabilityKind.VERIFIED_OBSERVED, received_at, receipt),
        period_start=key.event_at if is_bar else None,
        period_end=key.event_at + HOUR if is_bar else None,
        received_at=received_at,
        ingested_at=received_at,
    )


def demo_records() -> tuple[ObservationVersion, ...]:
    records = []
    for offset, rising_close in enumerate((100.0, 110.0, 121.0), start=-2):
        slot = ORIGIN + offset * HOUR
        for symbol, close in zip(PEERS, (rising_close, rising_close, 100.0), strict=True):
            records.append(
                _synthetic_revision(ObservationKey(SPOT_SOURCE, symbol, slot), close, slot + HOUR)
            )
    for slot, context in zip((ORIGIN - HOUR, ORIGIN), (7.0, 8.0), strict=True):
        records.append(
            _synthetic_revision(ObservationKey(MEMBERSHIP_SOURCE, UNIVERSE, slot), PEERS, slot)
        )
        context_slot = slot - 48 * HOUR
        records.append(
            _synthetic_revision(
                ObservationKey(CONTEXT_SOURCE, CONTEXT_INSTRUMENT, context_slot),
                context,
                context_slot + HOUR,
            )
        )
    return tuple(records)


def _rejection(
    rows: tuple[ObservationVersion, ...], replacement: ObservationVersion, cutoff: pd.Timestamp
) -> str:
    try:
        build_demo_input(
            tuple(replacement if row.key == replacement.key else row for row in rows),
            cutoff=cutoff,
        )
    except ValueError as error:
        return str(error).split(":", 1)[0]
    return "ACCEPTED"


def run_demo() -> dict:
    rows = demo_records()
    early_cutoff = ORIGIN + HOUR
    late_cutoff = ORIGIN + 2 * HOUR
    target_key = ObservationKey(SPOT_SOURCE, TARGET, ORIGIN)
    corrected = _synthetic_revision(target_key, 132.0, late_cutoff, sequence=1)
    future = _synthetic_revision(
        ObservationKey(SPOT_SOURCE, TARGET, ORIGIN + HOUR), 999.0, late_cutoff
    )
    early = build_demo_input(rows, cutoff=early_cutoff)
    observed_with_revision = build_demo_input((*rows, corrected), cutoff=early_cutoff)
    perturbed = build_demo_input((future, corrected, *reversed(rows)), cutoff=early_cutoff)
    later = build_demo_input((*rows, corrected, future), cutoff=late_cutoff)
    later_without_revision = build_demo_input(rows, cutoff=late_cutoff)

    context_key = ObservationKey(CONTEXT_SOURCE, CONTEXT_INSTRUMENT, ORIGIN - 48 * HOUR)
    peer_key = ObservationKey(SPOT_SOURCE, PEERS[1], ORIGIN)
    membership_key = ObservationKey(MEMBERSHIP_SOURCE, UNIVERSE, ORIGIN)
    context = require_observation(rows, context_key, early_cutoff)
    membership = require_observation(rows, membership_key, early_cutoff)
    diagnostics = {
        "delayed_context": _rejection(
            rows, _synthetic_revision(context_key, 8.0, late_cutoff), early_cutoff
        ),
        "unknown_context": _rejection(
            rows,
            replace(context, availability=AvailabilityEvidence(AvailabilityKind.UNKNOWN)),
            early_cutoff,
        ),
        "delayed_peer": _rejection(
            rows, _synthetic_revision(peer_key, 121.0, late_cutoff), early_cutoff
        ),
        "assumed_membership": _rejection(
            rows,
            replace(
                membership,
                availability=AvailabilityEvidence(AvailabilityKind.ASSUMED, ORIGIN, "c" * 64),
            ),
            early_cutoff,
        ),
    }

    checks = {
        "late_receipt_excluded": (
            select_as_of((corrected,), target_key, early_cutoff).status
            is ObservationStatus.NOT_YET_AVAILABLE
            and diagnostics["delayed_context"] == ObservationStatus.NOT_YET_AVAILABLE
        ),
        "correction_does_not_change_earlier_input": early.binding_id
        == observed_with_revision.binding_id,
        "later_input_uses_correction": (
            later.values[0][-1] == log(132.0 / 110.0)
            and later.values[1][-1] == 1.0
            and later.binding_id != later_without_revision.binding_id
        ),
        "unknown_availability_rejected": diagnostics["unknown_context"]
        == ObservationStatus.AVAILABILITY_UNKNOWN,
        "delayed_peer_excluded": diagnostics["delayed_peer"] == ObservationStatus.NOT_YET_AVAILABLE,
        "assumed_membership_rejected": diagnostics["assumed_membership"]
        == ObservationStatus.AVAILABILITY_UNKNOWN,
        "future_perturbation_keeps_earlier_identity": perturbed.binding_id == early.binding_id,
    }
    return {
        "checks": checks,
        "diagnostics": diagnostics,
        "earlier_binding_id": early.binding_id,
        "future_perturbed_binding_id": perturbed.binding_id,
        "later_binding_id": later.binding_id,
        "earlier_values": early.values,
        "later_values": later.values,
    }


if __name__ == "__main__":
    result = run_demo()
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if all(result["checks"].values()) else 1)
