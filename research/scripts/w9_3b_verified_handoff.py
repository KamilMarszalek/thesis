"""Offline fixture for the verified Python LSTM handoff. No model is executed."""

import json
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from crypto_quant.predictions.pit import HOUR
from crypto_quant.provenance.features import CrossSection, Feature, FeatureKey
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    LedgerCheckpoint,
    SnapshotPolicy,
    observation_payload,
)
from research.features.technical import enrich_technical_indicators
from research.models.constants import SEQUENCE_LENGTH
from research.serving.export import ScalerBundle, apply_scaler, model_input_batch
from research.serving.pit import (
    LSTM_TECHNICAL_COLUMNS,
    TECHNICAL_RECIPE_PREFIX,
    Channel,
    LSTMInputSchema,
    ObservationRequirement,
    RosterRequirement,
    VerifiedLSTMInput,
    prepare_verified_lstm_input,
    prepare_verified_technical_lstm_input,
    scaler_sha256,
)

START = pd.Timestamp("2026-10-01T00:00:00Z")
ORIGIN = START + (2 * SEQUENCE_LENGTH - 1) * HOUR
TARGET = "fixture:spot:AAA"
PEER = "fixture:spot:BBB"
CONTEXT = "fixture:linear:BTC"
SPOT = "fixture-close"
TRUST = CaptureTrust("w9.3b-main-fixture", "invented-nanosecond-clock", b"q" * 32)
COLUMNS = LSTM_TECHNICAL_COLUMNS


def _delivery(
    key: ObservationKey,
    value: float | tuple[str, ...],
    commit: pd.Timestamp,
    *,
    source_revision: int = 1,
    bar: bool = False,
    fields: dict[str, float] | None = None,
) -> Delivery:
    return Delivery(
        observation_payload(
            key,
            f"r{source_revision}",
            source_revision,
            value,
            MeasurementKind.COMPLETED_PERIOD if bar else MeasurementKind.POINT,
            period_start=key.event_at if bar else None,
            period_end=key.event_at + HOUR if bar else None,
            numeric_fields=fields,
        ),
        commit,
        commit,
    )


def _spot(instrument: str, slot: pd.Timestamp) -> ObservationKey:
    return ObservationKey(SPOT, instrument, slot)


def _scaler(columns: tuple[str, ...]) -> ScalerBundle:
    length = len(columns)
    return ScalerBundle(
        list(columns),
        np.linspace(0, 0.02, length, dtype=np.float32),
        np.linspace(1, 2, length, dtype=np.float32),
    )


def _fixture_fields(index: int, close: float) -> dict[str, float]:
    volume = 1000.0 + index
    return {
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "quote_volume": volume,
        "taker_buy_quote_vol": volume * 0.25,
    }


def _rejection(operation: Callable[[], object], expected: str) -> bool:
    try:
        operation()
    except ValueError as error:
        return expected in str(error)
    return False


def _context_and_roster(directory: Path) -> dict[str, bool]:
    ledger = CaptureLedger(
        directory / "auxiliary.sqlite",
        CaptureTrust("w9.3b-context-fixture", TRUST.clock_id, TRUST.key),
    )
    roster_key = ObservationKey("fixture-eligible", "fixture:roster", START)
    context_key = ObservationKey("fixture-context", CONTEXT, START - HOUR)
    own_key, peer_key = _spot(TARGET, START), _spot(PEER, START)
    ledger.capture(
        (
            _delivery(context_key, 32.0, START),
            _delivery(own_key, 10.0, START + HOUR, bar=True),
            _delivery(roster_key, (TARGET, PEER), START + 2 * HOUR),
            _delivery(peer_key, 5.0, START + 3 * HOUR, bar=True),
        )
    )
    checkpoint = ledger.seal(START + 3 * HOUR)
    view = ledger.open_snapshot(checkpoint)
    bundle = _scaler(("fixture_rank", "fixture_context"))
    spot_rule = ObservationRequirement(SPOT, hourly_bar=True)
    roster = RosterRequirement(
        roster_key.source_id, roster_key.instrument_id, "fixture-peer-v1", (spot_rule,)
    )
    schema = LSTMInputSchema(
        TARGET,
        1,
        (
            Channel("fixture_rank", "fixture-rank-v1", (), roster),
            Channel(
                "fixture_context",
                "fixture-context-v1",
                (ObservationRequirement(context_key.source_id, 1, CONTEXT),),
            ),
        ),
        scaler_sha256(bundle),
    )

    def handoff(cutoff: pd.Timestamp) -> VerifiedLSTMInput:
        members = view.require_observation(roster_key, cutoff)
        peers = tuple(
            Feature(
                FeatureKey(roster.peer_recipe_id, key.instrument_id, START),
                value,
                (view.require_observation(key, cutoff),),
            )
            for key, value in ((own_key, 10.0), (peer_key, 5.0))
        )
        context = view.require_observation(context_key, cutoff)
        features = (
            Feature(
                FeatureKey("fixture-rank-v1", TARGET, START),
                1.0,
                (members, *peers),
                cross_section=CrossSection(roster_key, roster.peer_recipe_id),
            ),
            Feature(FeatureKey("fixture-context-v1", TARGET, START), 32.0, (context,)),
        )
        return prepare_verified_lstm_input(
            features,
            ledger=ledger,
            checkpoint=checkpoint,
            schema=schema,
            bundle=bundle,
            origin=START,
            cutoff=cutoff,
            policy=SnapshotPolicy.COHERENT,
        )

    return {
        "delayed_membership_rejected": _rejection(
            lambda: handoff(START + HOUR),
            "NOT_YET_AVAILABLE: ObservationKey(source_id='fixture-eligible'",
        ),
        "delayed_peer_rejected": _rejection(lambda: handoff(START + 2 * HOUR), "fixture:spot:BBB"),
        "exact_context_and_roster_admitted": handoff(START + 3 * HOUR).batch.shape == (1, 1, 2),
    }


def run_demo(directory: Path) -> dict:
    ledger = CaptureLedger(directory / "canonical.sqlite", TRUST)
    early_cutoff = ORIGIN + HOUR
    late_cutoff = early_cutoff + HOUR
    closes = tuple(
        100.0 + i * 0.07 + (0.0, 1.2, -0.4, 0.3)[i % 4] for i in range(2 * SEQUENCE_LENGTH)
    )
    initial = ledger.capture(
        _delivery(
            _spot(TARGET, START + i * HOUR),
            close,
            START + (i + 1) * HOUR,
            bar=True,
            fields=_fixture_fields(i, close),
        )
        for i, close in enumerate(closes)
    )
    earlier_pin = ledger.seal(early_cutoff)
    bundle = _scaler(COLUMNS)

    def handoff(
        store: CaptureLedger,
        pin: LedgerCheckpoint,
        cutoff: pd.Timestamp,
        start: pd.Timestamp = START,
    ) -> VerifiedLSTMInput:
        return prepare_verified_technical_lstm_input(
            ledger=store,
            checkpoint=pin,
            source_id=SPOT,
            instrument_id=TARGET,
            history_start=start,
            origin=ORIGIN,
            cutoff=cutoff,
            bundle=bundle,
            expected_scaler_sha256=scaler_sha256(bundle),
        )

    earlier = handoff(ledger, earlier_pin, early_cutoff)
    amended_close = closes[-1] + 5.0
    corrected, _ = ledger.capture(
        (
            _delivery(
                _spot(TARGET, ORIGIN),
                amended_close,
                late_cutoff,
                source_revision=2,
                bar=True,
                fields=_fixture_fields(len(closes) - 1, amended_close),
            ),
            _delivery(_spot(PEER, ORIGIN + HOUR), 987.0, late_cutoff, bar=True),
        )
    )
    later_pin = ledger.seal(late_cutoff)
    restarted = CaptureLedger(ledger.path, TRUST)
    reopened = handoff(restarted, earlier_pin, early_cutoff)
    extended = handoff(restarted, later_pin, early_cutoff)
    later = handoff(restarted, later_pin, late_cutoff)
    view = restarted.open_snapshot(later_pin)

    def attempt_external(
        items: Iterable[Feature], recipe: str, pin: LedgerCheckpoint, at: pd.Timestamp
    ) -> VerifiedLSTMInput:
        small_bundle = _scaler(("log_return_1h",))
        schema = LSTMInputSchema(
            TARGET,
            1,
            (Channel("log_return_1h", recipe, (ObservationRequirement(SPOT, hourly_bar=True),)),),
            scaler_sha256(small_bundle),
        )
        return prepare_verified_lstm_input(
            items,
            ledger=restarted,
            checkpoint=pin,
            schema=schema,
            bundle=small_bundle,
            origin=ORIGIN,
            cutoff=at,
            policy=SnapshotPolicy.COHERENT,
        )

    stale = Feature(FeatureKey("fixture-return-v1", TARGET, ORIGIN), 0.1, (initial[-1],))
    forged = Feature(
        FeatureKey(TECHNICAL_RECIPE_PREFIX + "log_return_1h", TARGET, ORIGIN),
        99.0,
        (initial[-1],),
    )
    tampered_db = directory / "altered.sqlite"
    copyfile(ledger.path, tampered_db)
    with closing(sqlite3.connect(tampered_db)) as db, db:
        db.execute("UPDATE journal SET payload = X'00' WHERE position = 1")

    missing_fields = CaptureLedger(directory / "missing-fields.sqlite", TRUST)
    missing_fields.capture((_delivery(_spot(TARGET, START), 10.0, START + HOUR, bar=True),))
    missing_fields_pin = missing_fields.seal(early_cutoff)

    fixture = pd.DataFrame(
        [_fixture_fields(i, close) for i, close in enumerate(closes)],
        index=pd.date_range(START, ORIGIN, freq=HOUR),
    )
    reference = enrich_technical_indicators(fixture)
    checks = {
        "original_payload_authenticated": (
            view.history(_spot(TARGET, ORIGIN)) == (initial[-1], corrected)
            and view.numeric_fields(corrected)["close"] == amended_close
        ),
        "original_pin_replayed_after_restart": earlier.binding_id == reopened.binding_id,
        "later_records_leave_earlier_identity": earlier.binding_id == extended.binding_id,
        "later_handoff_uses_revision": (
            later.binding_id != earlier.binding_id
            and later.tensor_sha256 != earlier.tensor_sha256
            and float(later.batch[0, -1, 0]) > float(earlier.batch[0, -1, 0])
        ),
        "tampered_receipt_rejected": _rejection(
            lambda: handoff(CaptureLedger(tampered_db, TRUST), later_pin, late_cutoff),
            "Missing or corrupted ledger receipt or payload",
        ),
        "missing_ledger_rejected": _rejection(
            lambda: handoff(
                CaptureLedger(directory / "missing.sqlite", TRUST), later_pin, late_cutoff
            ),
            "Cannot read the declared capture ledger",
        ),
        "incomplete_snapshot_rejected": _rejection(
            lambda: handoff(restarted, earlier_pin, late_cutoff), "coverage"
        ),
        "canonical_incomplete_prefix_rejected": _rejection(
            lambda: handoff(restarted, earlier_pin, early_cutoff, START + HOUR), "warm-up"
        ),
        "canonical_missing_bar_field_rejected": _rejection(
            lambda: handoff(missing_fields, missing_fields_pin, early_cutoff), "OHLCV field"
        ),
        "stale_features_rejected": _rejection(
            lambda: attempt_external((stale,), "fixture-return-v1", later_pin, late_cutoff), "Stale"
        ),
        "canonical_recipe_bypass_rejected": _rejection(
            lambda: attempt_external((forged,), forged.key.feature_id, earlier_pin, early_cutoff),
            "ledger-backed technical entry",
        ),
        "legacy_array_bypass_rejected": _rejection(
            lambda: attempt_external(
                earlier.batch[0], "fixture-return-v1", earlier_pin, early_cutoff
            ),
            "typed feature",
        ),
        "matches_canonical_scaler_and_layout": bool(
            np.array_equal(
                earlier.batch,
                model_input_batch(
                    apply_scaler(reference[list(COLUMNS)].to_numpy(np.float32), bundle)
                ),
            )
        ),
        **_context_and_roster(directory),
    }
    return {
        "checks": checks,
        "earlier_id": earlier.binding_id,
        "reopened_earlier_id": reopened.binding_id,
        "future_perturbed_id": extended.binding_id,
        "later_id": later.binding_id,
        "canonical_shape": earlier.shape,
        "canonical_dtype": earlier.batch.dtype.str,
        "canonical_columns": COLUMNS,
        "features_sha256": earlier.features_sha256,
        "earlier_tensor_sha256": earlier.tensor_sha256,
        "later_tensor_sha256": later.tensor_sha256,
        "earlier_checkpoint_position": earlier_pin.position,
        "later_checkpoint_position": later_pin.position,
        "earlier_checkpoint_sha256": earlier_pin.head_sha256,
        "later_checkpoint_sha256": later_pin.head_sha256,
    }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="w9_3b_synthetic_") as scratch:
        result = run_demo(Path(scratch))
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if all(result["checks"].values()) else 1)
