"""Verify synthetic C10/C11 lineage and row identity using an independent encoder."""

import hashlib
import json
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pyarrow as pa

from crypto_quant.predictions.contracts import AuthenticatedPredictions, PredictionBinding
from crypto_quant.provenance.contracts import binding_id
from crypto_quant.scores.contracts import RawScores
from crypto_quant.verification.contracts import (
    HOUR_NS,
    Audit,
    VerificationBinding,
    VerificationReport,
    VerificationScope,
    is_sha256,
)

PREDICTIVE_SOURCES = frozenset(
    {
        "c10_oof",
        "c10_catalog_manifest",
        "c10_binding_metadata",
        "c11_metadata",
    }
)
_OOF = "corrected_oof_predictions.parquet"
_TRAINING = "exploratory_replication_contract_v1.json"
_C10_METADATA_FIELDS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "package_id",
        "model_id",
        "arm_id",
        "reviewed_contract_sha256",
        "source_kind",
        "market_id",
        "symbol_identity",
        "catalog_manifest_binding_id",
        "classification",
        "strict_PIT_verified",
        "untouched_holdout",
        "live_forward_validated",
        "forecast_decision_offset_hours",
        "artifact_sha256",
        "sequence",
        "sequence_id",
        "folds",
        "min_lag48_ready_members",
        "unscored_member_origins",
        "unscored_hours",
    }
)
_FOLD_FIELDS = frozenset(
    {
        "window",
        "outer_train_start",
        "outer_train_end_exclusive",
        "outer_validation_start",
        "outer_validation_end_exclusive",
        "inner_train_start",
        "inner_train_end_exclusive",
        "inner_validation_start",
        "inner_validation_end_exclusive",
        "purge_hours",
        "inner_purge_hours",
        "inner_validation_days",
        "checkpoint_sha256",
        "mask_sha256",
        "scheduled_hours",
        "scheduled_origins",
        "scored_hours",
        "scored_rows",
    }
)
_SEQUENCE_FILES = {
    "source_keys_sha256": "tcn_source_keys.parquet",
    "source_values_sha256": "tcn_source_values.npy",
    "window_indices_sha256": "tcn_window_indices.npy",
    "source_reader_sha256": "historical_reader.py",
    "eligibility_sha256": "tcn_eligibility_and_supervision.parquet",
    "timing_amendment_sha256": "regime_timing_amendment.json",
}
_UTC_NS = pa.timestamp("ns", "UTC")
_IDENTITY = pa.dictionary(pa.int8(), pa.string())
_C10_SCHEMA = pa.schema(
    [
        ("timestamp", _UTC_NS),
        ("symbol", pa.large_string()),
        ("origin_index", pa.int32()),
        ("fold", pa.int64()),
        ("decision_timestamp_utc", _UTC_NS),
        ("score_TCN_L24", pa.float64()),
        ("checkpoint_sha256", pa.large_string()),
        ("contract_sha256", pa.large_string()),
    ]
)
_C11_SCHEMA = pa.schema(
    [
        ("timestamp", _UTC_NS),
        ("symbol", pa.large_string()),
        ("window", pa.int64()),
        ("decision_timestamp_utc", _UTC_NS),
        ("score", pa.float64()),
        ("model_id", _IDENTITY),
        ("arm_id", _IDENTITY),
        ("origin_index", pa.int32()),
    ]
)


@dataclass(frozen=True, slots=True)
class PredictiveRow:
    timestamp_ns: int
    symbol: str
    origin_index: int
    fold: int
    decision_ns: int
    score_bits: int


@dataclass(frozen=True, slots=True)
class PredictiveEvidence:
    """Independently declared truth alongside the C10 and C11 producer results."""

    expected_rows: tuple[PredictiveRow, ...]
    expected_prediction_metadata_json: bytes
    predictions: AuthenticatedPredictions
    scores: RawScores


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: dict) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _parse_metadata(value: bytes) -> dict | None:
    if type(value) is not bytes:
        return None
    try:
        decoded = json.loads(value)
        if type(decoded) is dict and _canonical_json(decoded) == value:
            return decoded
    except ValueError, RecursionError:
        pass
    return None


def _row_digest(rows: tuple[PredictiveRow, ...]) -> str:
    # Encode each field by its published wire width. The C11 producer uses NumPy
    # views and packed records, while this encoder works from explicit integer bits.
    digest = hashlib.sha256(b"SP550_B1_RAW_SCORE_ROWS_V1\0")
    digest.update(len(rows).to_bytes(8, "big"))
    for row in rows:
        symbol = row.symbol.encode("utf-8")
        digest.update(row.timestamp_ns.to_bytes(8, "big", signed=True))
        digest.update(len(symbol).to_bytes(4, "big"))
        digest.update(symbol)
        digest.update(row.origin_index.to_bytes(4, "big", signed=True))
        digest.update(row.fold.to_bytes(1, "big"))
        digest.update(row.decision_ns.to_bytes(8, "big", signed=True))
        digest.update(row.score_bits.to_bytes(8, "big"))
    return digest.hexdigest()


def _valid_truth(rows: tuple[PredictiveRow, ...], scope: VerificationScope) -> bool:
    if type(rows) is not tuple or not rows:
        return False
    folds = {fold.fold: fold for fold in scope.folds}
    origin_indices = set()
    previous_key = None
    for row in rows:
        if type(row) is not PredictiveRow or not all(
            type(value) is int
            for value in (
                row.timestamp_ns,
                row.origin_index,
                row.fold,
                row.decision_ns,
                row.score_bits,
            )
        ):
            return False
        fold = folds.get(row.fold)
        if (
            fold is None
            or row.fold > 255
            or not fold.start_ns <= row.timestamp_ns < fold.end_ns
            or row.timestamp_ns % HOUR_NS
            or row.decision_ns != row.timestamp_ns + HOUR_NS
            or not 0 <= row.origin_index < 2**31
            or row.origin_index in origin_indices
            or not isinstance(row.symbol, str)
            or not row.symbol
            or not 0 <= row.score_bits < 2**64
            or (row.score_bits >> 52) & 0x7FF == 0x7FF
        ):
            return False
        try:
            row.symbol.encode("utf-8")
        except UnicodeEncodeError:
            return False
        key = (row.timestamp_ns, row.symbol)
        if previous_key is not None and previous_key >= key:
            return False
        origin_indices.add(row.origin_index)
        previous_key = key
    return True


def _valid_table(table: pa.Table, schema: pa.Schema) -> bool:
    if (
        not isinstance(table, pa.Table)
        or not table.schema.remove_metadata().equals(schema, check_metadata=True)
        or any(column.null_count for column in table.columns)
    ):
        return False
    try:
        table.validate(full=True)
    except pa.ArrowInvalid:
        return False
    return True


def _read_rows(table: pa.Table, fold_name: str, score_name: str) -> tuple[PredictiveRow, ...]:
    return tuple(
        PredictiveRow(
            stamp, symbol, index, fold, decision, int.from_bytes(struct.pack(">d", score))
        )
        for stamp, symbol, index, fold, decision, score in zip(
            table["timestamp"].cast(pa.int64()).to_pylist(),
            table["symbol"].to_pylist(),
            table["origin_index"].to_pylist(),
            table[fold_name].to_pylist(),
            table["decision_timestamp_utc"].cast(pa.int64()).to_pylist(),
            table[score_name].to_pylist(),
            strict=True,
        )
    )


def _valid_sequence(metadata: dict, artifacts: dict) -> bool:
    sequence = metadata.get("sequence")
    if type(sequence) is not dict or set(sequence) != {
        "length",
        "features",
        "regime_lag_hours",
        "slot_key",
        "builder_sha256",
        *_SEQUENCE_FILES,
    }:
        return False
    features = sequence["features"]
    return (
        type(sequence["length"]) is int
        and sequence["length"] == 24
        and type(sequence["regime_lag_hours"]) is int
        and sequence["regime_lag_hours"] == 48
        and sequence["slot_key"] == "EXACT_ARCHIVAL_SYMBOL_AND_HOUR"
        and type(features) is list
        and len(features) == 22
        and all(type(feature) is str and bool(feature) for feature in features)
        and len(set(features)) == len(features)
        and is_sha256(sequence["builder_sha256"])
        and all(sequence[field] == artifacts.get(name) for field, name in _SEQUENCE_FILES.items())
        and all(name in artifacts for name in _SEQUENCE_FILES.values())
        and metadata.get("sequence_id") == "sha256:" + _sha(_canonical_json(sequence))
    )


def _iso_hour(ns: int) -> str:
    return (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(hours=ns // HOUR_NS)).isoformat()


def _fold_lineage(
    metadata: dict,
    scope: VerificationScope,
    truth: tuple[PredictiveRow, ...],
) -> dict[int, str] | None:
    folds = metadata.get("folds")
    if type(folds) is not list or len(folds) != len(scope.folds):
        return None
    row_counts = Counter(row.fold for row in truth)
    scored_hours = defaultdict(set)
    for row in truth:
        scored_hours[row.fold].add(row.timestamp_ns)
    unscored_origins = unscored_hours = 0
    checkpoints = {}
    for entry, fold in zip(folds, scope.folds, strict=True):
        hours = (fold.end_ns - fold.start_ns) // HOUR_NS
        if (
            type(entry) is not dict
            or entry.keys() != _FOLD_FIELDS
            or any(
                type(entry.get(key)) is not int
                for key in (
                    "window",
                    "scored_rows",
                    "scheduled_origins",
                    "scored_hours",
                    "scheduled_hours",
                )
            )
            or entry["window"] != fold.fold
            or entry.get("outer_validation_start") != _iso_hour(fold.start_ns)
            or entry.get("outer_validation_end_exclusive") != _iso_hour(fold.end_ns)
            or entry["scored_rows"] != row_counts[fold.fold]
            or entry["scheduled_origins"] < entry["scored_rows"]
            or entry["scored_hours"] != len(scored_hours[fold.fold])
            or entry["scheduled_hours"] != hours
            or not is_sha256(entry.get("checkpoint_sha256"))
            or not is_sha256(entry.get("mask_sha256"))
        ):
            return None
        unscored_origins += entry["scheduled_origins"] - entry["scored_rows"]
        unscored_hours += hours - entry["scored_hours"]
        checkpoints[fold.fold] = entry["checkpoint_sha256"]
    if (
        type(metadata.get("unscored_member_origins")) is not int
        or type(metadata.get("unscored_hours")) is not int
        or metadata["unscored_member_origins"] != unscored_origins
        or metadata["unscored_hours"] != unscored_hours
        or len(set(checkpoints.values())) != len(checkpoints)
    ):
        return None
    return checkpoints


def verify_predictive(binding: VerificationBinding[PredictiveEvidence]) -> VerificationReport:
    """Audit an independently pinned synthetic truth, authenticated OOF, and raw projection."""
    audit = Audit(binding, "C16_INDEPENDENT_PREDICTIVE_V1", PREDICTIVE_SOURCES)
    if not audit.ready:
        return audit.report()
    scope = binding.scope
    evidence = binding.evidence
    if not audit.require(
        "predictive_scope",
        scope.target_policy_id is None
        and all(fold.fold <= 255 for fold in scope.folds)
        and all(
            identity.startswith("SYNTHETIC_")
            for identity in (scope.producer_id, scope.model_id, scope.arm_id)
        ),
        "Predictive evidence requires dedicated synthetic identities and a raw-score scope",
    ) or not audit.require("predictive_evidence", type(evidence) is PredictiveEvidence):
        return audit.report()
    assert evidence is not None
    truth = evidence.expected_rows
    if not audit.require("predictive_truth", _valid_truth(truth, scope)):
        return audit.report()
    logical = _row_digest(truth)
    audit.require("predictive_truth_pin", logical == binding.expected_payload_sha256)

    predictions, scores = evidence.predictions, evidence.scores
    if not audit.require(
        "predictive_producers",
        type(predictions) is AuthenticatedPredictions
        and type(predictions.binding) is PredictionBinding
        and type(scores) is RawScores,
    ):
        return audit.report()
    c10 = predictions.binding
    audit.require("c10_checkpoint_custody", predictions.checkpoint_bytes_verified is True)
    try:
        manifest_id = binding_id(c10.catalog_manifest)
    except ValueError:
        manifest_id = None
    expected = _parse_metadata(evidence.expected_prediction_metadata_json)
    actual = _parse_metadata(c10.metadata_json)
    artifact_hashes = expected.get("artifact_sha256") if expected is not None else None
    audit.require(
        "c10_metadata",
        expected is not None
        and expected.keys() == _C10_METADATA_FIELDS
        and actual == expected
        and c10.metadata_json == evidence.expected_prediction_metadata_json
        and _sha(c10.metadata_json) == audit.source("c10_binding_metadata")
        and type(expected.get("schema_version")) is int
        and expected["schema_version"] == 1
        and type(expected.get("forecast_decision_offset_hours")) is int
        and expected["forecast_decision_offset_hours"] == 1
        and expected.get("experiment_id") == scope.producer_id
        and expected.get("model_id") == scope.model_id
        and expected.get("arm_id") == scope.arm_id
        and expected["strict_PIT_verified"] is False
        and expected["untouched_holdout"] is False
        and expected["live_forward_validated"] is False
        and is_sha256(expected["reviewed_contract_sha256"])
        and manifest_id is not None
        and expected.get("catalog_manifest_binding_id") == manifest_id
        and c10.catalog_manifest.experiment_id == scope.producer_id
        and c10.catalog_manifest.source_sha256 == audit.source("c10_catalog_manifest")
        and c10.catalog_manifest.accessibility == "ACCESSIBLE"
        and c10.catalog_manifest.verification_status == "VERIFIED"
        and type(artifact_hashes) is dict
        and all(is_sha256(value) for value in artifact_hashes.values())
        and artifact_hashes.get(_OOF) == c10.source_sha256 == audit.source("c10_oof")
        and _TRAINING in artifact_hashes
        and _valid_sequence(expected, artifact_hashes),
        "Expected canonical C10 metadata, source identities, and ordered sequence binding",
    )
    checkpoints = _fold_lineage(expected, scope, truth) if expected is not None else None
    audit.require(
        "c10_fold_lineage",
        checkpoints is not None
        and expected is not None
        and type(c10.unscored_member_origins) is int
        and c10.unscored_member_origins == expected["unscored_member_origins"]
        and type(c10.unscored_hours) is int
        and c10.unscored_hours == expected["unscored_hours"],
    )
    source = predictions.rows
    if audit.require(
        "c10_schema",
        _valid_table(source, _C10_SCHEMA) and source.schema.metadata is None,
    ):
        observed = _read_rows(source, "fold", "score_TCN_L24")
        audit.require("c10_rows", observed == truth, compared=len(observed))
        if (
            checkpoints is not None
            and type(artifact_hashes) is dict
            and _TRAINING in artifact_hashes
        ):
            audit.require(
                "c10_row_lineage",
                all(
                    checkpoints.get(row.fold) == value
                    for row, value in zip(
                        observed, source["checkpoint_sha256"].to_pylist(), strict=True
                    )
                )
                and all(
                    value == artifact_hashes[_TRAINING]
                    for value in source["contract_sha256"].to_pylist()
                ),
                compared=len(observed),
            )

    projected = scores.rows
    if audit.require("c11_schema", _valid_table(projected, _C11_SCHEMA)):
        observed = _read_rows(projected, "window", "score")
        audit.require(
            "c11_rows",
            observed == truth
            and all(value == scope.model_id for value in projected["model_id"].to_pylist())
            and all(value == scope.arm_id for value in projected["arm_id"].to_pylist()),
            compared=len(observed),
        )
        if all(0 <= row.fold <= 255 for row in observed):
            audit.payload(_row_digest(observed))
        expected_projection = (
            {
                "schema_version": 1,
                "arm_id": scope.arm_id,
                "model_id": scope.model_id,
                "source_sha256": audit.source("c10_oof"),
                "logical_sha256": logical,
                "prediction_binding_id": "sha256:"
                + _sha(evidence.expected_prediction_metadata_json),
                "prediction_binding": expected,
            }
            if expected is not None
            else None
        )
        audit.require(
            "c11_metadata",
            expected_projection is not None
            and type(scores.metadata_json) is bytes
            and scores.metadata_json == _canonical_json(expected_projection)
            and _sha(scores.metadata_json) == audit.source("c11_metadata")
            and projected.schema.metadata == {b"crypto_quant.c11": scores.metadata_json}
            and scores.logical_sha256 == logical,
            "Expected the independently rebuilt metadata, schema receipt, and logical digest",
        )
    return audit.report(
        {
            "folds": len(scope.folds),
            "truth_rows": len(truth),
            "c10_rows": len(source) if isinstance(source, pa.Table) else 0,
            "c11_rows": len(projected) if isinstance(projected, pa.Table) else 0,
        }
    )
