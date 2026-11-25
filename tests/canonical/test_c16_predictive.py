"""Independent C16 checks against a synthetic C10 intake and C11 projection."""

import hashlib
import json
from dataclasses import asdict, replace

import pyarrow as pa
import pytest
from test_c10_c11 import ELIGIBILITY, FEATURES, OOF, TRAINING, _set
from test_c10_c11 import sealed as sealed

from crypto_quant.provenance.contracts import ArtifactBindingV1, binding_id

PRODUCER = "SYNTHETIC_C16_PREDICTIVE"
MODEL = "SYNTHETIC_C16_MODEL"
ARM = "SYNTHETIC_C16_RAW"
START_NS = 1_656_633_600_000_000_000
HOUR_NS = 3_600_000_000_000
CATALOG_ID = "SP_0000000000000016"
SEQUENCE_FILES = {
    "source_keys_sha256": "tcn_source_keys.parquet",
    "source_values_sha256": "tcn_source_values.npy",
    "window_indices_sha256": "tcn_window_indices.npy",
    "source_reader_sha256": "historical_reader.py",
    "eligibility_sha256": ELIGIBILITY,
    "timing_amendment_sha256": "regime_timing_amendment.json",
}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def bound(request, monkeypatch):
    from crypto_quant.historical.catalog.contracts import lookup_state
    from crypto_quant.verification.contracts import (
        FoldScope,
        VerificationBinding,
        VerificationScope,
    )
    from crypto_quant.verification.independent_predictive_training import (
        PredictiveEvidence,
        PredictiveRow,
    )

    c10, c11, root, write, reseal, oof, _, _, training = request.getfixturevalue("sealed")
    for module in (c10, c11):
        monkeypatch.setattr(module, "MODEL_ID", MODEL)
        monkeypatch.setattr(module, "ARM_ID", ARM)
    monkeypatch.setattr(c10, "EXPERIMENT_ID", PRODUCER)
    monkeypatch.setattr(c10, "PACKAGE_ID", CATALOG_ID)
    builder = _sha(b"synthetic sequence builder identity")
    reviewed = _sha(b"synthetic reviewed contract receipt")
    monkeypatch.setattr(c10, "_BUILDER_SHA256", builder)
    monkeypatch.setattr(c10, "REVIEWED_CONTRACT_SHA256", reviewed)

    manifest_sha = write("synthetic_manifest.bin", b"synthetic fixture catalog receipt")
    manifest = ArtifactBindingV1(
        schema_version=1,
        experiment_id=PRODUCER,
        source_kind="GIT_BLOB",
        source_commit="0" * 40,
        source_path="synthetic_manifest.bin",
        blob="1" * 40,
        source_sha256=manifest_sha,
        container=None,
        member=None,
        unit="source_bytes",
        verification_status="VERIFIED",
        accessibility="ACCESSIBLE",
        feature_schema_id=None,
        sequence_id=None,
        trainer_id=None,
        checkpoint_sha256=None,
        oof_sha256=None,
        accounting_id=None,
        period_id="SYNTHETIC_THREE_HOURS",
    )
    catalog_path = root / "synthetic_catalog.json"
    write(
        catalog_path.name,
        _json(
            {
                "schema_version": 1,
                "worktrees": [],
                "packages": [
                    {
                        "package_id": CATALOG_ID,
                        "experiment_label": PRODUCER,
                        "ref": "refs/heads/archive/synthetic-c16-fixture",
                        "commit": "0" * 40,
                        "parent": None,
                        "tree": "2" * 40,
                        "source_paths": ["synthetic_manifest.bin"],
                        "artifact_bindings": [asdict(manifest)],
                        "status": {},
                        "security": "synthetic",
                    }
                ],
            }
        ),
    )
    manifest_id = binding_id(manifest)
    monkeypatch.setattr(c10, "_ARCHIVE_MANIFEST_ID", manifest_id)
    monkeypatch.setattr(c10, "lookup_state", lambda key, _: lookup_state(key, catalog_path))

    for name, _ in c10._RELEASE.files:
        if not (root / name).exists():
            reseal(name, f"synthetic receipt for {name}".encode())
    files = dict(c10._RELEASE.files)
    training["experiment"] = PRODUCER
    training["training_inputs"]["repaired_builder_sha256"] = builder
    for field, name in SEQUENCE_FILES.items():
        if field != "timing_amendment_sha256":
            training["training_inputs"][field] = files[name]
    reseal(TRAINING, _json(training))
    contract_sha = _sha((root / TRAINING).read_bytes())
    oof = _set(oof, "contract_sha256", [contract_sha] * 4)
    oof = _set(oof, "score_TCN_L24", [0.75, float.fromhex("0x0.0000000000001p-1022"), 0.75, -0.0])
    reseal(OOF, oof)

    predictions = c10.load_sp550_predictions(root, arm_id=ARM, verify_checkpoint_bytes=True)
    scores = c11.project_sp550_raw_scores(predictions)
    expected = (
        PredictiveRow(START_NS, "A", 0, 0, START_NS + HOUR_NS, 0x8000000000000000),
        PredictiveRow(START_NS, "LUNAUSDT", 1, 0, START_NS + HOUR_NS, 0x0000000000000001),
        PredictiveRow(
            START_NS + 2 * HOUR_NS, "A", 4, 1, START_NS + 3 * HOUR_NS, 0x3FE8000000000000
        ),
        PredictiveRow(
            START_NS + 2 * HOUR_NS, "LUNAUSDT", 5, 1, START_NS + 3 * HOUR_NS, 0x3FE8000000000000
        ),
    )
    artifacts = {name: _sha((root / name).read_bytes()) for name, _ in c10._RELEASE.files}
    sequence = {
        "length": 24,
        "features": FEATURES,
        "regime_lag_hours": 48,
        "slot_key": "EXACT_ARCHIVAL_SYMBOL_AND_HOUR",
        "builder_sha256": builder,
        **{field: artifacts[name] for field, name in SEQUENCE_FILES.items()},
    }
    folds = [
        {
            "window": i,
            "outer_train_start": "2020-01-01T00:00:00+00:00",
            "outer_train_end_exclusive": train_end,
            "outer_validation_start": start,
            "outer_validation_end_exclusive": end,
            "inner_train_start": "2020-01-01T00:00:00+00:00",
            "inner_train_end_exclusive": inner_end,
            "inner_validation_start": inner_start,
            "inner_validation_end_exclusive": train_end,
            "purge_hours": 73,
            "inner_purge_hours": 73,
            "inner_validation_days": 90,
            "checkpoint_sha256": _sha(f"opaque {i}".encode()),
            "mask_sha256": _sha((root / f"oof_origin_indices_w{i}.npy").read_bytes()),
            "scheduled_hours": i + 1,
            "scheduled_origins": 3,
            "scored_hours": 1,
            "scored_rows": 2,
        }
        for i, start, end, train_end, inner_start, inner_end in (
            (
                0,
                "2022-07-01T00:00:00+00:00",
                "2022-07-01T01:00:00+00:00",
                "2022-06-27T23:00:00+00:00",
                "2022-03-29T23:00:00+00:00",
                "2022-03-26T22:00:00+00:00",
            ),
            (
                1,
                "2022-07-01T01:00:00+00:00",
                "2022-07-01T03:00:00+00:00",
                "2022-06-28T00:00:00+00:00",
                "2022-03-30T00:00:00+00:00",
                "2022-03-26T23:00:00+00:00",
            ),
        )
    ]
    metadata = {
        "schema_version": 1,
        "experiment_id": PRODUCER,
        "package_id": CATALOG_ID,
        "model_id": MODEL,
        "arm_id": ARM,
        "reviewed_contract_sha256": reviewed,
        "source_kind": "FROZEN_EXTERNAL_PARQUET",
        "market_id": "BINANCE_USDT_PERPETUAL",
        "symbol_identity": "ARCHIVED_SYMBOL_WITHOUT_VERIFIED_ECONOMIC_EPOCH",
        "catalog_manifest_binding_id": manifest_id,
        "classification": "RETROSPECTIVE_EXPLORATORY_EVENT_TIME_PROXY_REPLICATION",
        "strict_PIT_verified": False,
        "untouched_holdout": False,
        "live_forward_validated": False,
        "forecast_decision_offset_hours": 1,
        "artifact_sha256": artifacts,
        "sequence": sequence,
        "sequence_id": "sha256:" + _sha(_json(sequence)),
        "folds": folds,
        "min_lag48_ready_members": 2,
        "unscored_member_origins": 2,
        "unscored_hours": 1,
    }
    # Precomputed independently for the four literal signed-zero, subnormal, and equal scores.
    logical = "8c0f64da7f7694a27d214226b2d92d062a244f5c511fff3c6639609bebbef82b"
    expected_projection = {
        "schema_version": 1,
        "model_id": MODEL,
        "arm_id": ARM,
        "logical_sha256": logical,
        "source_sha256": artifacts[OOF],
        "prediction_binding_id": "sha256:" + _sha(_json(metadata)),
        "prediction_binding": metadata,
    }
    source_pins = tuple(
        sorted(
            {
                "c10_oof": artifacts[OOF],
                "c10_catalog_manifest": manifest_sha,
                "c10_binding_metadata": _sha(_json(metadata)),
                "c11_metadata": _sha(_json(expected_projection)),
            }.items()
        )
    )
    return VerificationBinding(
        scope=VerificationScope(
            producer_id=PRODUCER,
            model_id=MODEL,
            arm_id=ARM,
            target_policy_id=None,
            folds=(
                FoldScope(0, START_NS, START_NS + HOUR_NS),
                FoldScope(1, START_NS + HOUR_NS, START_NS + 3 * HOUR_NS),
            ),
            source_availability="SYNTHETIC_VERIFIED",
        ),
        expected_sources=source_pins,
        actual_sources=source_pins,
        expected_payload_sha256=logical,
        evidence=PredictiveEvidence(expected, _json(metadata), predictions, scores),
    )


def test_verifies_genuine_synthetic_projection(bound):
    from crypto_quant.verification.independent_predictive_training import verify_predictive

    result = verify_predictive(bound)
    assert result.disposition == "PASS", result
    assert result.observed_payload_sha256 == bound.expected_payload_sha256
    assert dict(result.counts) == {"truth_rows": 4, "c10_rows": 4, "c11_rows": 4, "folds": 2}


def test_verifier_does_not_call_the_producers(bound, monkeypatch):
    from crypto_quant.predictions import contracts as c10
    from crypto_quant.scores import contracts as c11
    from crypto_quant.verification.independent_predictive_training import verify_predictive

    def producer_called(*args, **kwargs):
        pytest.fail("C16 must use its own verification formulas")

    for name in ("load_sp550_predictions", "canonical_metadata_bytes", "_sequence_identity"):
        monkeypatch.setattr(c10, name, producer_called)
    for name in ("project_sp550_raw_scores", "canonical_metadata_bytes", "_logical_sha256"):
        monkeypatch.setattr(c11, name, producer_called)
    assert verify_predictive(bound).disposition == "PASS"


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("signed_zero", "c11_rows"),
        ("tiny_score", "c11_rows"),
        ("tied_order", "c11_rows"),
        ("equal_size_support_swap", "c11_rows"),
        ("fold_at_origin_boundary", "c11_rows"),
        ("decision_shifted_one_nanosecond", "c11_rows"),
        ("wrong_embedded_arm", "c11_rows"),
        ("c11_metadata_claim", "c11_metadata"),
        ("c11_schema_metadata", "c11_metadata"),
        ("outcome_column", "c11_schema"),
        ("checkpoint_wrong_fold", "c10_row_lineage"),
        ("wrong_contract_hash", "c10_row_lineage"),
        ("checkpoint_bytes_unverified", "c10_checkpoint_custody"),
        ("reordered_features", "c10_metadata"),
        ("swapped_sequence_hash", "c10_metadata"),
    ],
)
def test_fails_closed_on_tampered_predictive_evidence(bound, defect, reason):
    from crypto_quant.predictions import contracts as c10
    from crypto_quant.verification.independent_predictive_training import verify_predictive

    evidence = bound.evidence
    predictions = evidence.predictions
    scores = evidence.scores
    rows = scores.rows
    if defect == "signed_zero":
        scores = replace(
            scores, rows=_set(rows, "score", [0.0, rows["score"][1].as_py(), 0.75, 0.75])
        )
    elif defect == "tiny_score":
        scores = replace(scores, rows=_set(rows, "score", [-0.0, 0.0, 0.75, 0.75]))
    elif defect == "tied_order":
        scores = replace(scores, rows=rows.take([0, 1, 3, 2]))
    elif defect == "equal_size_support_swap":
        scores = replace(scores, rows=_set(rows, "origin_index", [0, 1, 4, 6]))
    elif defect == "fold_at_origin_boundary":
        scores = replace(scores, rows=_set(rows, "window", [1, 0, 1, 1]))
    elif defect == "decision_shifted_one_nanosecond":
        values = rows["decision_timestamp_utc"].cast(pa.int64()).to_pylist()
        values[1] += 1
        scores = replace(scores, rows=_set(rows, "decision_timestamp_utc", values))
    elif defect == "wrong_embedded_arm":
        scores = replace(scores, rows=_set(rows, "arm_id", [ARM, ARM, "SYNTHETIC_ELSEWHERE", ARM]))
    elif defect == "c11_metadata_claim":
        metadata = json.loads(scores.metadata_json)
        metadata["logical_sha256"] = "f" * 64
        payload = _json(metadata)
        scores = replace(
            scores,
            metadata_json=payload,
            rows=rows.replace_schema_metadata({b"crypto_quant.c11": payload}),
        )
        sources = dict(bound.actual_sources)
        sources["c11_metadata"] = _sha(payload)
        bound = replace(
            bound, expected_sources=tuple(sources.items()), actual_sources=tuple(sources.items())
        )
    elif defect == "c11_schema_metadata":
        scores = replace(scores, rows=rows.replace_schema_metadata(None))
    elif defect == "outcome_column":
        scores = replace(scores, rows=rows.append_column("outcome", pa.array([0.0] * 4)))
    elif defect in {"checkpoint_wrong_fold", "wrong_contract_hash", "checkpoint_bytes_unverified"}:
        oof = predictions.rows
        if defect == "checkpoint_wrong_fold":
            values = oof["checkpoint_sha256"].to_pylist()
            values[0] = values[2]
            oof = _set(oof, "checkpoint_sha256", values)
        elif defect == "wrong_contract_hash":
            oof = _set(oof, "contract_sha256", ["a" * 64] * 4)
        predictions = c10.AuthenticatedPredictions(
            oof,
            predictions.binding,
            defect != "checkpoint_bytes_unverified",
            _proof=c10._AUTHENTICATED,
        )
    else:
        canonical = predictions.binding
        metadata = json.loads(canonical.metadata_json)
        sequence = metadata["sequence"]
        if defect == "reordered_features":
            sequence["features"].reverse()
        else:
            sequence["window_indices_sha256"] = sequence["source_keys_sha256"]
        metadata["sequence_id"] = "sha256:" + _sha(_json(sequence))
        payload = _json(metadata)
        sources = dict(bound.actual_sources)
        sources["c10_binding_metadata"] = _sha(payload)
        bound = replace(
            bound, expected_sources=tuple(sources.items()), actual_sources=tuple(sources.items())
        )
        predictions = c10.AuthenticatedPredictions(
            predictions.rows,
            replace(canonical, metadata_json=payload),
            True,
            _proof=c10._AUTHENTICATED,
        )

    result = verify_predictive(
        replace(bound, evidence=replace(evidence, predictions=predictions, scores=scores))
    )
    assert result.disposition == "FAIL"
    assert any(check.name == reason and check.status == "FAIL" for check in result.checks), result


def test_requires_independent_pin_for_exact_rows(bound):
    from crypto_quant.verification.independent_predictive_training import verify_predictive

    evidence = bound.evidence
    corrupt = replace(evidence.expected_rows[0], score_bits=0)
    evidence = replace(evidence, expected_rows=(corrupt, *evidence.expected_rows[1:]))
    result = verify_predictive(replace(bound, evidence=evidence))
    assert result.disposition == "FAIL"


def test_missing_synthetic_receipt_is_incomplete(bound):
    from crypto_quant.verification.independent_predictive_training import verify_predictive

    assert verify_predictive(replace(bound, actual_sources=None)).disposition == "INCOMPLETE"


@pytest.mark.parametrize("defect", ["outcome_metadata", "wrong_feature_count", "historical_flags"])
def test_rejects_invalid_metadata_even_when_all_receipts_and_expected_truth_match(bound, defect):
    from crypto_quant.predictions import contracts as c10
    from crypto_quant.scores import contracts as c11
    from crypto_quant.verification.independent_predictive_training import verify_predictive

    evidence = bound.evidence
    predictions = evidence.predictions
    metadata = json.loads(evidence.expected_prediction_metadata_json)
    if defect == "outcome_metadata":
        metadata["outcome"] = [0.25]
    elif defect == "wrong_feature_count":
        metadata["sequence"]["features"] = metadata["sequence"]["features"][:-1]
        metadata["sequence_id"] = "sha256:" + _sha(_json(metadata["sequence"]))
    else:
        metadata["untouched_holdout"] = True
    metadata_json = _json(metadata)
    changed_predictions = c10.AuthenticatedPredictions(
        predictions.rows,
        replace(predictions.binding, metadata_json=metadata_json),
        True,
        _proof=c10._AUTHENTICATED,
    )
    scores = c11.project_sp550_raw_scores(changed_predictions)
    receipts = dict(bound.expected_sources)
    receipts.update(
        c10_binding_metadata=_sha(metadata_json),
        c11_metadata=_sha(scores.metadata_json),
    )
    result = verify_predictive(
        replace(
            bound,
            expected_sources=tuple(receipts.items()),
            actual_sources=tuple(receipts.items()),
            evidence=replace(
                evidence,
                expected_prediction_metadata_json=metadata_json,
                predictions=changed_predictions,
                scores=scores,
            ),
        )
    )
    assert result.disposition == "FAIL"
    assert any(check.name == "c10_metadata" and check.status == "FAIL" for check in result.checks)
