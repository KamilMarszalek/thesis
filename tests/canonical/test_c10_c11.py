"""Adversarial C10/C11 tests using locally sealed synthetic inputs."""

import hashlib
import importlib.util
import json
import struct
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ORIGIN = datetime(2022, 7, 1, tzinfo=UTC)
ARM = "SP550_B1_TCN_L24_REPAIRED_RAW_V1"
OOF = "corrected_oof_predictions.parquet"
CALENDAR = "canonical_scheduled_calendar.parquet"
ELIGIBILITY = "tcn_eligibility_and_supervision.parquet"
TRAINING = "exploratory_replication_contract_v1.json"
FIREWALL = "historical_source_firewall.json"
KEYS = ["timestamp", "symbol", "origin_index"]
PROJECTION = KEYS + ["lag48_temporal_eligible", "input_ready"]
OOF_TYPES = [
    ("timestamp", pa.timestamp("ns", "UTC")),
    ("symbol", pa.large_string()),
    ("origin_index", pa.int32()),
    ("fold", pa.int64()),
    ("decision_timestamp_utc", pa.timestamp("ns", "UTC")),
    ("score_TCN_L24", pa.float64()),
    ("checkpoint_sha256", pa.large_string()),
    ("contract_sha256", pa.large_string()),
]
FEATURES = (
    "return_1h_rank return_6h_rank return_24h_rank return_168h_rank residual_return_24h_rank "
    "residual_return_168h_rank market_beta_720h_rank idiosyncratic_volatility_168h_rank "
    "volatility_24h_rank log_quote_volume_z_720h_rank turnover_rank distance_from_high_168h_rank "
    "trade_count_z_720h_rank btc_oi_log_diff_24h btc_oi_log_diff_168h btc_retail_ratio_z_168h "
    "btc_top_trader_ratio_z_168h btc_sentiment_divergence_z btc_taker_ratio_24h "
    "eth_oi_log_diff_24h eth_retail_ratio_z_168h metrics_available"
).split()


def test_c10_c11_packages_are_importable():
    assert importlib.util.find_spec("crypto_quant.predictions")
    assert importlib.util.find_spec("crypto_quant.scores")


def _write_mask(root, window, values):
    name = f"oof_origin_indices_w{window}.npy"
    np.save(root / name, values, allow_pickle=False)
    return hashlib.sha256((root / name).read_bytes()).hexdigest()


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    from crypto_quant.predictions import contracts as c10
    from crypto_quant.scores import contracts as c11

    def write(name, value):
        path = tmp_path / name
        if isinstance(value, pa.Table):
            pq.write_table(value, path)
        else:
            path.write_bytes(value)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # Two half-open OOF folds and one scheduled empty hour. Folds change at hours 1 and 3.
    hours = [ORIGIN + timedelta(hours=i) for i in range(3)]
    stamps = [hours[i] for i in (0, 0, 0, 1, 2, 2)]
    assets = ["A", "LUNAUSDT", "Z", "A", "A", "LUNAUSDT"]
    eligibility = pa.table(
        {
            "timestamp": pa.array(stamps, type=pa.timestamp("ns", "UTC")),
            "symbol": pa.array(assets, type=pa.large_string()),
            "origin_index": pa.array(range(6), type=pa.int32()),
            "lag48_temporal_eligible": [True, True, False, True, True, True],
            "input_ready": [True, True, False, False, True, True],
        }
    )
    calendar = pa.table(
        {"fold": [0, 1, 1], "timestamp": pa.array(hours, type=pa.timestamp("us", "UTC"))}
    )
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    checkpoint_sha = [
        write(f"checkpoints/model_tcn_l24_repaired_w{i}.pt", f"opaque {i}".encode())
        for i in range(2)
    ]
    mask_sha = [
        _write_mask(tmp_path, i, np.array(indices, dtype=np.int32))
        for i, indices in enumerate(([0, 1], [4, 5]))
    ]
    release = c10._RELEASE
    training = {
        "experiment": c10.EXPERIMENT_ID,
        "training": {"feature_order": FEATURES},
        "training_inputs": {
            "indices_shape": [6, 24],
            "repaired_builder_sha256": c10._BUILDER_SHA256,
            "source_keys_sha256": dict(release.files)["tcn_source_keys.parquet"],
            "source_values_sha256": dict(release.files)["tcn_source_values.npy"],
            "window_indices_sha256": dict(release.files)["tcn_window_indices.npy"],
            "eligibility_sha256": write(ELIGIBILITY, eligibility),
            "source_reader_sha256": dict(release.files)["historical_reader.py"],
            "masks": [
                {"fold": i, "part": "oof", "rows": 2, "sha256": sha}
                for i, sha in enumerate(mask_sha)
            ],
        },
    }
    files = dict(release.files)
    files[ELIGIBILITY] = training["training_inputs"]["eligibility_sha256"]
    files[TRAINING] = write(TRAINING, json.dumps(training).encode())
    files[FIREWALL] = write(FIREWALL, b'{"market":"BINANCE_USDT_PERPETUAL"}')
    files[CALENDAR] = write(CALENDAR, calendar)
    fold_counts = [(3, 1, 2), (3, 1, 2)]
    folds = tuple(
        c10._Fold(
            start,
            end,
            "2020-01-01",
            scheduled_origins,
            scored_hours,
            scored_rows,
            checkpoint,
            mask,
        )
        for (start, end), (scheduled_origins, scored_hours, scored_rows), checkpoint, mask in zip(
            ((hours[0], hours[1]), (hours[1], hours[2] + timedelta(hours=1))),
            fold_counts,
            checkpoint_sha,
            mask_sha,
            strict=True,
        )
    )
    score_rows = []
    for i, value in ((5, 0.75), (1, 0.0), (4, 0.75), (0, -0.0)):
        window = int(i >= 4)
        score_rows.append(
            (
                stamps[i],
                assets[i],
                i,
                window,
                stamps[i] + timedelta(hours=1),
                value,
                checkpoint_sha[window],
                files[TRAINING],
            )
        )
    oof = pa.Table.from_pylist(
        [dict(zip((field for field, _ in OOF_TYPES), row, strict=True)) for row in score_rows],
        schema=pa.schema(OOF_TYPES),
    )
    files[OOF] = write(OOF, oof)
    # Other independently pinned metadata receipts need only opaque synthetic bytes here.
    for name in release.metadata_receipts:
        if name not in (TRAINING, FIREWALL):
            files[name] = write(name, b"synthetic sealed receipt")
    authentic = replace(release, files=tuple(files.items()), folds=folds, min_members=2)
    monkeypatch.setattr(c10, "_RELEASE", authentic)

    def reseal(name, value):
        new_files = dict(c10._RELEASE.files)
        new_files[name] = write(name, value)
        monkeypatch.setattr(c10, "_RELEASE", replace(c10._RELEASE, files=tuple(new_files.items())))

    return c10, c11, tmp_path, write, reseal, oof, eligibility, calendar, training


def test_intake_preserves_fold_right_edge_and_archival_keys(sealed):
    c10, _, root, *_ = sealed
    value = c10.load_sp550_predictions(root, verify_checkpoint_bytes=True)
    rows = value.rows
    assert rows["origin_index"].to_pylist() == [0, 1, 4, 5]
    assert rows["fold"].to_pylist() == [0, 0, 1, 1]
    assert rows["decision_timestamp_utc"][0].as_py() == ORIGIN + timedelta(hours=1)
    assert rows["decision_timestamp_utc"][-1].as_py() == ORIGIN + timedelta(hours=3)
    assert rows["symbol"].to_pylist() == ["A", "LUNAUSDT", "A", "LUNAUSDT"]
    assert value.binding.unscored_member_origins == 2
    assert value.binding.unscored_hours == 1
    assert value.checkpoint_bytes_verified


def test_unknown_arm_is_rejected(sealed):
    c10, _, root, *_ = sealed
    with pytest.raises(ValueError, match="arm"):
        c10.load_sp550_predictions(root, arm_id="TCN_L24_CANONICAL_GHP")


@pytest.mark.parametrize("name", [OOF, CALENDAR, ELIGIBILITY, TRAINING, FIREWALL])
def test_unsealed_source_bytes_are_rejected(sealed, name):
    c10, _, root, write, *_ = sealed
    write(name, b"different bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        c10.load_sp550_predictions(root)


def test_missing_artifact_is_explicit(sealed):
    c10, _, root, *_ = sealed
    (root / OOF).unlink()
    with pytest.raises(FileNotFoundError, match=OOF):
        c10.load_sp550_predictions(root)


def test_checkpoint_file_custody_is_opaque_and_fail_closed(sealed):
    c10, _, root, write, *_ = sealed
    write("checkpoints/model_tcn_l24_repaired_w1.pt", b"other model")
    with pytest.raises(ValueError, match="SHA-256"):
        c10.load_sp550_predictions(root, verify_checkpoint_bytes=True)
    assert not c10.load_sp550_predictions(root).checkpoint_bytes_verified


def _set(table, column, values, typ=None):
    pos = table.schema.get_field_index(column)
    return table.set_column(pos, column, pa.array(values, type=typ or table.schema.field(pos).type))


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("timestamp", ORIGIN + timedelta(minutes=1), "hour"),
        ("timestamp", None, "null"),
        ("symbol", "", "symbol"),
        ("origin_index", 1, "origin_index"),
        ("origin_index", -1, "origin_index"),
        ("fold", 0, "fold"),
        ("decision_timestamp_utc", ORIGIN, "decision"),
        ("score_TCN_L24", float("nan"), "finite"),
        ("score_TCN_L24", float("inf"), "finite"),
        ("checkpoint_sha256", "0" * 64, "checkpoint"),
        ("contract_sha256", "0" * 64, "contract"),
    ],
)
def test_malformed_or_wrong_lineage_rows_are_rejected(sealed, field, value, reason):
    c10, _, root, _, reseal, oof, *_ = sealed
    values = oof[field].to_pylist()
    values[0] = value
    reseal(OOF, _set(oof, field, values))
    with pytest.raises(ValueError, match=reason):
        c10.load_sp550_predictions(root)


def test_schema_drift_is_rejected_even_with_matching_bytes(sealed):
    c10, _, root, _, reseal, oof, *_ = sealed
    reseal(OOF, _set(oof, "score_TCN_L24", oof["score_TCN_L24"].to_pylist(), pa.float32()))
    with pytest.raises(ValueError, match="schema"):
        c10.load_sp550_predictions(root)


@pytest.mark.parametrize(
    "change",
    [
        "empty",
        "omit",
        "extra",
        "equal_count_swap",
        "cross_fold_duplicate",
        "misassigned_origin_index",
    ],
)
def test_support_requires_exact_triplets(sealed, change):
    c10, _, root, _, reseal, oof, *_ = sealed
    row = oof.slice(0, 1)
    unsupported = _set(_set(row, "symbol", ["Z"]), "origin_index", [6])
    if change == "empty":
        oof = oof.slice(0, 0)
    elif change == "omit":
        oof = oof.slice(1)
    elif change == "extra":
        oof = pa.concat_tables([oof, unsupported])
    elif change == "equal_count_swap":
        oof = pa.concat_tables([unsupported, oof.slice(1)])
    elif change == "cross_fold_duplicate":
        duplicate = _set(_set(row, "fold", [0]), "origin_index", [6])
        oof = pa.concat_tables([oof, duplicate])
    else:
        oof = _set(oof, "origin_index", [4, 1, 5, 0])
    reseal(OOF, oof)
    with pytest.raises(ValueError, match="(?i)support|duplicate|fold|empty"):
        c10.load_sp550_predictions(root)


@pytest.mark.parametrize(
    "indices",
    [
        np.array([0, 2], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int64),
        np.array([[0, 1]], dtype=np.int32),
    ],
)
def test_mask_must_be_exact_unique_int32_indices(sealed, monkeypatch, indices):
    c10, _, root, _, reseal, oof, _, _, training = sealed
    sha = _write_mask(root, 0, indices)
    first, last = c10._RELEASE.folds
    monkeypatch.setattr(
        c10, "_RELEASE", replace(c10._RELEASE, folds=(replace(first, mask_sha256=sha), last))
    )
    training["training_inputs"]["masks"][0]["sha256"] = sha
    reseal(TRAINING, json.dumps(training).encode())
    reseal(OOF, _set(oof, "contract_sha256", [dict(c10._RELEASE.files)[TRAINING]] * len(oof)))
    with pytest.raises(ValueError, match="mask"):
        c10.load_sp550_predictions(root)


@pytest.mark.parametrize("defect", ["feature_order", "sequence_length", "builder"])
def test_training_contract_rejects_wrong_feature_or_sequence_identity(sealed, defect):
    c10, _, root, _, reseal, oof, _, _, training = sealed
    if defect == "feature_order":
        training["training"]["feature_order"] = FEATURES[::-1]
    elif defect == "sequence_length":
        training["training_inputs"]["indices_shape"][1] = 25
    else:
        training["training_inputs"]["repaired_builder_sha256"] = "0" * 64
    reseal(TRAINING, json.dumps(training).encode())
    reseal(OOF, _set(oof, "contract_sha256", [dict(c10._RELEASE.files)[TRAINING]] * len(oof)))
    with pytest.raises(ValueError, match="feature|sequence"):
        c10.load_sp550_predictions(root)


@pytest.mark.parametrize(
    "column,values",
    [
        ("input_ready", [True, True, False, True, True, True]),
        ("timestamp", [ORIGIN] * 6),
    ],
)
def test_support_reader_checks_label_free_readiness_and_unique_keys(sealed, column, values):
    c10, _, root, _, reseal, _, eligibility, _, training = sealed
    reseal(ELIGIBILITY, _set(eligibility, column, values))
    training["training_inputs"]["eligibility_sha256"] = dict(c10._RELEASE.files)[ELIGIBILITY]
    reseal(TRAINING, json.dumps(training).encode())
    with pytest.raises(ValueError, match="(?i)readiness|duplicate"):
        c10.load_sp550_predictions(root)


def test_calendar_fold_membership_cannot_shift(sealed):
    c10, _, root, _, reseal, _, _, calendar, _ = sealed
    reseal(CALENDAR, _set(calendar, "fold", [0, 0, 1]))
    with pytest.raises(ValueError, match="calendar"):
        c10.load_sp550_predictions(root)


def test_labels_absent_changed_shuffled_and_never_projected(sealed, monkeypatch):
    c10, c11, root, _, reseal, oof, eligibility, _, training = sealed
    reads = []
    original_read = pq.ParquetFile.read

    def observe(self, columns=None, **kwargs):
        if "input_ready" in self.schema_arrow.names:
            reads.append(columns)
            assert columns == PROJECTION
        return original_read(self, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", observe)
    original = c11.project_sp550_raw_scores(c10.load_sp550_predictions(root))
    for labels in ([None, -10.0, None, 8.0, None, 1.0], [1.0, None, 8.0, None, -10.0, None]):
        reseal(ELIGIBILITY, eligibility.append_column("exec_train_raw", pa.array(labels)))
        files = dict(c10._RELEASE.files)
        training["training_inputs"]["eligibility_sha256"] = files[ELIGIBILITY]
        reseal(TRAINING, json.dumps(training).encode())
        reseal(OOF, _set(oof, "contract_sha256", [dict(c10._RELEASE.files)[TRAINING]] * len(oof)))
        replay = c11.project_sp550_raw_scores(c10.load_sp550_predictions(root))
        assert replay.logical_sha256 == original.logical_sha256
        assert replay.rows.equals(original.rows)
    assert len(reads) == 3


def test_external_outcomes_cannot_change_raw_scores_or_binding(sealed):
    c10, c11, root, *_ = sealed
    outcomes = root / "label_feasibility_rows.parquet"
    original = c11.project_sp550_raw_scores(c10.load_sp550_predictions(root))
    for labels in ([None, 1.0, -0.5], [-0.5, 1.0, None], [1e10, -1e10, 0.0]):
        pq.write_table(pa.table({"exec_train_raw": labels}), outcomes)
        replay = c11.project_sp550_raw_scores(c10.load_sp550_predictions(root))
        assert replay.rows.equals(original.rows, check_metadata=True)
        assert replay.metadata_json == original.metadata_json


def test_raw_projection_matches_independent_signed_zero_and_tie_identity(sealed):
    c10, c11, root, *_ = sealed
    validated = c10.load_sp550_predictions(root)
    output = c11.project_sp550_raw_scores(validated)
    rows = output.rows
    epoch_ns = 1656633600000000000
    hour_ns = 3600000000000
    payload = bytearray(b"SP550_B1_RAW_SCORE_ROWS_V1\0" + (4).to_bytes(8, "big"))
    for hour, symbol, index, fold, hex_score in (
        (0, b"A", 0, 0, "8000000000000000"),
        (0, b"LUNAUSDT", 1, 0, "0000000000000000"),
        (2, b"A", 4, 1, "3fe8000000000000"),
        (2, b"LUNAUSDT", 5, 1, "3fe8000000000000"),
    ):
        payload.extend((epoch_ns + hour * hour_ns).to_bytes(8, "big", signed=True))
        payload.extend(len(symbol).to_bytes(4, "big"))
        payload.extend(symbol)
        payload.extend(index.to_bytes(4, "big", signed=True))
        payload.append(fold)
        payload.extend((epoch_ns + (hour + 1) * hour_ns).to_bytes(8, "big", signed=True))
        payload.extend(bytes.fromhex(hex_score))
    assert output.logical_sha256 == hashlib.sha256(payload).hexdigest()
    assert rows.column_names == [
        "timestamp",
        "symbol",
        "window",
        "decision_timestamp_utc",
        "score",
        "model_id",
        "arm_id",
        "origin_index",
    ]
    assert rows["window"].to_pylist() == [0, 0, 1, 1]
    assert rows["origin_index"].to_pylist() == [0, 1, 4, 5]
    assert rows["score"].combine_chunks().to_numpy().view(np.uint64).tolist() == [
        0x8000000000000000,
        0,
        0x3FE8000000000000,
        0x3FE8000000000000,
    ]
    assert rows["model_id"].to_pylist() == ["TCN_L24_REPAIRED"] * 4
    assert rows["arm_id"].to_pylist() == [ARM] * 4
    assert struct.pack(">d", rows["score"][0].as_py()).hex() == "8000000000000000"
    metadata = json.loads(output.metadata_json)
    assert metadata["arm_id"] == ARM
    assert metadata["prediction_binding_id"] == validated.binding.binding_id
    assert metadata["logical_sha256"] == output.logical_sha256
    assert metadata["source_sha256"] == hashlib.sha256((root / OOF).read_bytes()).hexdigest()
    assert output.metadata_json == json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    assert output.metadata_json == rows.schema.metadata[b"crypto_quant.c11"]
    assert memoryview(rows["score"].chunk(0).buffers()[1]).readonly


def test_projection_refuses_arbitrary_tables(sealed):
    _, c11, _, _, _, oof, *_ = sealed
    with pytest.raises(ValueError, match="authenticated"):
        c11.project_sp550_raw_scores(oof)


def test_authenticated_handle_cannot_restore_substituted_state(sealed):
    c10, _, root, _, _, original, *_ = sealed
    validated = c10.load_sp550_predictions(root)
    with pytest.raises(TypeError, match="authenticated"):
        validated.__setstate__([original, validated.binding, False])
