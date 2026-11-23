"""C10 custody and structural validation of the approved SP550 B1 OOF artifact."""

import hashlib
import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from crypto_quant.historical.catalog.contracts import lookup_state
from crypto_quant.provenance.contracts import ArtifactBinding, binding_id

EXPERIMENT_ID = "XSEC-TCN-L24-CONTROL-COMPLETION-AND-FROZEN-REPLICATION-1"
PACKAGE_ID = "SP_550a19b500d4232b"
MODEL_ID = "TCN_L24_REPAIRED"
ARM_ID = "SP550_B1_TCN_L24_REPAIRED_RAW_V1"
REVIEWED_CONTRACT_SHA256 = "184c91d89c571988a633bcbc49c6d2322d86cc741e3e544dff3381379cf80023"
_ARCHIVE_MANIFEST_ID = "sha256:4b5dda4f8dae4d8d9791dbadf776b8e9dc0120f75ec8efe15e137d62c1f3bac7"
_BUILDER_SHA256 = "06ae267002363660428e8d09379ffdced8eab2e549e3c98b3d1226e322602ee1"
_FEATURES = (
    "return_1h_rank return_6h_rank return_24h_rank return_168h_rank residual_return_24h_rank "
    "residual_return_168h_rank market_beta_720h_rank idiosyncratic_volatility_168h_rank "
    "volatility_24h_rank log_quote_volume_z_720h_rank turnover_rank distance_from_high_168h_rank "
    "trade_count_z_720h_rank btc_oi_log_diff_24h btc_oi_log_diff_168h btc_retail_ratio_z_168h "
    "btc_top_trader_ratio_z_168h btc_sentiment_divergence_z btc_taker_ratio_24h "
    "eth_oi_log_diff_24h eth_retail_ratio_z_168h metrics_available"
).split()
_HOUR_NS = 3_600_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_OOF = "corrected_oof_predictions.parquet"
_CALENDAR = "canonical_scheduled_calendar.parquet"
_ELIGIBILITY = "tcn_eligibility_and_supervision.parquet"
_TRAINING = "exploratory_replication_contract_v1.json"
_KEY = ["timestamp", "symbol", "origin_index"]
_UTC_NS = pa.timestamp("ns", "UTC")
_OOF_SCHEMA = pa.schema(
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
_CALENDAR_SCHEMA = pa.schema([("fold", pa.int64()), ("timestamp", pa.timestamp("us", "UTC"))])
_SUPPORT_SCHEMA = pa.schema(
    [
        *list(_OOF_SCHEMA)[:3],
        ("lag48_temporal_eligible", pa.bool_()),
        ("input_ready", pa.bool_()),
    ]
)
_AUTHENTICATED = object()


@dataclass(frozen=True, slots=True)
class _Fold:
    start: datetime
    end: datetime
    train_start: str
    scheduled_origins: int
    scored_hours: int
    scored_rows: int
    checkpoint_sha256: str
    mask_sha256: str

    @property
    def scheduled_hours(self) -> int:
        return (self.end - self.start) // timedelta(hours=1)


@dataclass(frozen=True, slots=True)
class _Release:
    files: tuple[tuple[str, str], ...]
    metadata_receipts: tuple[str, ...]
    folds: tuple[_Fold, ...]
    min_members: int


def _utc(date: str) -> datetime:
    return datetime.fromisoformat(date).replace(tzinfo=UTC)


# Pins come from the reviewed contract. Artifact directories supply bytes only.
_RELEASE = _Release(
    files=(
        (
            "corrected_oof_predictions.parquet",
            "dad7c20bcb62e20b561371bf2a06187a3d7ec24583f637d2985a7507b6952be1",
        ),
        (
            "canonical_scheduled_calendar.parquet",
            "219ecc91bc6bf9ea4bfda7eca0da2822b9bd3b77ca2c42d995f353dd455fc521",
        ),
        (
            "tcn_eligibility_and_supervision.parquet",
            "9cd328d2028ab8b2963952ca7abeaee1e10db701576932d51f5e27164598c5d8",
        ),
        (
            "exploratory_replication_contract_v1.json",
            "45b751709d69b7ffbe4fd51f14e9196cfb7d94d7eb6489991cee381385b1423c",
        ),
        (
            "canonical_comparison_contract.json",
            "f4ee51fa03f6e8d70ccf14e6930ace16a1d6ab40b84b92ba99a93ea7259b1795",
        ),
        (
            "training_manifest.json",
            "8bdc3206fda4ecee4afc94deabf094d12d9433f2e8f90ba6cccfad8cb16598fb",
        ),
        (
            "training_completion.json",
            "c1d63cb1711ee9eadb6adcae72ddfafff777819a5ebc9f9f1464b3c1ce1e25a0",
        ),
        ("train_six.py", "bbd257372a889432e671ec67073ef90579df3fd5a312da34c380250bf26b1a90"),
        (
            "prepare_tcn_inputs.py",
            "c44048da862b1e2ff11f20bcc2286c7e5543ffb59727e47599f9ad17a1d10381",
        ),
        (
            "historical_reader.py",
            "8b6d5b203fe4d228ffe2995df76b2a8719b9a9131e9cd9504ee4697050104bc3",
        ),
        (
            "tcn_source_keys.parquet",
            "ec44fe9fff99b869e2fded5ead12d31d7d62bc3dd2056528f08a7b4d6e359a33",
        ),
        (
            "tcn_source_values.npy",
            "ab5abbbe7a5dc006c0f483ccb90e03bcf116be827f3db248a816bac106234ffd",
        ),
        (
            "tcn_window_indices.npy",
            "146c15a77591ea4761de3b1d653e72ad96992b4b912841a9719c94da8be9c220",
        ),
        (
            "historical_source_firewall.json",
            "653a2101032b21de8d094d99c8b1e296337f1dbd284a7f839d99b9176360ce8f",
        ),
        (
            "input_source_access.json",
            "054b24b45b8287849391ee0500181111a19e8eaa577097dd308635da09afa942",
        ),
        (
            "regime_timing_amendment.json",
            "7add90155f87b3601c42a3fd6c6b1d2d2c261478832f2a20fb6d382eba7b2858",
        ),
        (
            "independent_pretraining_inputs.json",
            "b0ebe595c28c46aa08a51607dd96493589b5699db63563a0a28052e860974c01",
        ),
        (
            "independent_predictive_training.json",
            "92e374ece671808338e52155c88daa9d4fb6468e0dd617ffab51740696e4d545",
        ),
    ),
    metadata_receipts=(
        "canonical_comparison_contract.json",
        "training_manifest.json",
        "training_completion.json",
        "historical_source_firewall.json",
        "input_source_access.json",
        "regime_timing_amendment.json",
        "independent_pretraining_inputs.json",
        "independent_predictive_training.json",
    ),
    folds=(
        _Fold(
            _utc("2022-07-01"),
            _utc("2023-01-01"),
            "2019-07-01",
            319_968,
            4_416,
            317_210,
            "10258a6c628f148fec3c63b7a75f2bff4c92a981eee84ae00992e7198847df38",
            "48f691c2ab0030553cb66b3e2a1c726ee8c882c0156de8874d16cb8697b6c0c2",
        ),
        _Fold(
            _utc("2023-01-01"),
            _utc("2023-07-01"),
            "2020-01-01",
            329_880,
            4_272,
            319_026,
            "dc0f45f75001d7dbe363e0186f08851a2675b0ed394bf597c7157476b42bbc67",
            "7a39cc1a6494cce65ffc17bfca94a7edf0f41905f7536717387dd0586a703b45",
        ),
        _Fold(
            _utc("2023-07-01"),
            _utc("2024-01-01"),
            "2020-07-01",
            325_944,
            4_416,
            320_654,
            "9ad09dc7a06a35294341b15e00069b24a39f54cebc7d4d96728265ce61b7b283",
            "6aa072bcce4d73819cb3fa17450aa447cdf31f332923ce3802961052b375af52",
        ),
        _Fold(
            _utc("2024-01-01"),
            _utc("2024-07-01"),
            "2021-01-01",
            647_160,
            4_368,
            640_559,
            "51d25f0ae88b67fd01a55ebb9103e0bf88814b973e798a4ee637d9d04dec255c",
            "3395fac95bce2a21a0abba6bbf1452147027f512c391f8118586106006d21138",
        ),
        _Fold(
            _utc("2024-07-01"),
            _utc("2025-01-01"),
            "2021-07-01",
            551_280,
            4_416,
            543_756,
            "68118dc7241ebdb068313e1345114350b474798f457a7c6349845148e35fdf02",
            "e255eea21b0b715ad195f4aa6bc5cb1b134b294e4528e4e008b90d5c8f81e24b",
        ),
        _Fold(
            _utc("2025-01-01"),
            _utc("2025-07-01"),
            "2022-01-01",
            503_688,
            4_344,
            500_146,
            "5721086723c9cb65c3c2e6e5cfbbd99f5f5f968efdf23077fc7d6c1425f70ba5",
            "197820d8441d4387b0e5ab3460811d081ae664f5b06c854906500a89b917b51c",
        ),
    ),
    min_members=20,
)


def canonical_metadata_bytes(value: dict) -> bytes:
    """Use the C00 canonical JSON encoding for W4 metadata."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class PredictionBinding:
    """Identity of an entire authenticated SP550 score set and its source."""

    source_sha256: str
    catalog_manifest: ArtifactBinding
    metadata_json: bytes
    unscored_member_origins: int
    unscored_hours: int

    @property
    def binding_id(self) -> str:
        return "sha256:" + hashlib.sha256(self.metadata_json).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class AuthenticatedPredictions:
    """C10 result, issued only after the complete artifact has passed validation."""

    rows: pa.Table
    binding: PredictionBinding
    checkpoint_bytes_verified: bool

    def __init__(
        self,
        rows: pa.Table,
        binding: PredictionBinding,
        checkpoint_bytes_verified: bool,
        *,
        _proof: object,
    ) -> None:
        if _proof is not _AUTHENTICATED:
            raise ValueError("Expected authenticated SP550 predictions")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "binding", binding)
        object.__setattr__(self, "checkpoint_bytes_verified", checkpoint_bytes_verified)

    def __setstate__(self, state: object) -> None:
        raise TypeError("Reload authenticated predictions from the pinned artifacts")


def _authenticate(path: Path, expected: str) -> bytes:
    # Decode this immutable snapshot after hashing, without reopening the pathname.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _read_table(path: Path, sha: str, schema: pa.Schema, *, projected: bool = False) -> pa.Table:
    with pq.ParquetFile(pa.BufferReader(_authenticate(path, sha))) as parquet:
        # The eligibility archive also carries supervision. Never decode those columns.
        table = parquet.read(columns=schema.names if projected else None)
    if not table.schema.equals(schema):
        raise ValueError(f"Unexpected schema for {path.name}")
    table.validate(full=True)
    if any(column.null_count for column in table.columns):
        raise ValueError(f"Unexpected null value in {path.name}")
    return table.replace_schema_metadata(None)


def _sequence_identity(contract: dict, files: dict[str, str]) -> dict:
    if contract["experiment"] != EXPERIMENT_ID:
        raise ValueError("Unexpected historical training contract experiment")
    if contract["training"]["feature_order"] != _FEATURES:
        raise ValueError("Unexpected historical feature order")
    inputs = contract["training_inputs"]
    identity = {
        "length": 24,
        "features": _FEATURES,
        "regime_lag_hours": 48,
        "slot_key": "EXACT_ARCHIVAL_SYMBOL_AND_HOUR",
        "builder_sha256": _BUILDER_SHA256,
        "source_keys_sha256": files["tcn_source_keys.parquet"],
        "source_values_sha256": files["tcn_source_values.npy"],
        "window_indices_sha256": files["tcn_window_indices.npy"],
        "source_reader_sha256": files["historical_reader.py"],
        "eligibility_sha256": files[_ELIGIBILITY],
        "timing_amendment_sha256": files["regime_timing_amendment.json"],
    }
    expected = {
        key: identity[key]
        for key in (
            "source_keys_sha256",
            "source_values_sha256",
            "window_indices_sha256",
            "source_reader_sha256",
            "eligibility_sha256",
        )
    }
    expected["repaired_builder_sha256"] = _BUILDER_SHA256
    if inputs["indices_shape"][1] != 24 or any(inputs[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected historical sequence binding")
    return identity


def _numpy(table: pa.Table, column: str) -> np.ndarray:
    return table[column].to_numpy()


def _nanoseconds(value: datetime) -> int:
    return ((value - _EPOCH) // timedelta(seconds=1)) * 1_000_000_000


def _time_ns(table: pa.Table, column: str = "timestamp") -> np.ndarray:
    return pc.cast(table[column], pa.int64()).to_numpy()


def _sorted(table: pa.Table) -> pa.Table:
    indices = pc.call_function(
        "sort_indices",
        [table],
        options=pc.SortOptions([("timestamp", "ascending"), ("symbol", "ascending")]),
    )
    ordered = indices.to_numpy()
    if len(ordered) < 2 or np.all(ordered[1:] > ordered[:-1]):
        return table
    return table.take(indices)


def _check_keys(table: pa.Table) -> None:
    if not len(table):
        raise ValueError("Empty score or support projection")
    stamps = _time_ns(table)
    if np.any(stamps % _HOUR_NS):
        raise ValueError("Expected exact UTC hour origins")
    if pc.call_function("any", [pc.call_function("equal", [table["symbol"], ""])]).as_py():
        raise ValueError("Empty archival symbol")
    indices = _numpy(table, "origin_index")
    if np.any(indices < 0) or len(np.unique(indices)) != len(indices):
        raise ValueError("Invalid or duplicate origin_index")
    symbols = table["symbol"]
    same_symbol = pc.call_function("equal", [symbols.slice(1), symbols.slice(0, len(table) - 1)])
    if np.any((stamps[1:] == stamps[:-1]) & same_symbol.to_numpy()):
        raise ValueError("Duplicate archival timestamp/symbol key")


def _calendar(root: Path, files: dict[str, str], folds: tuple[_Fold, ...]) -> None:
    table = _read_table(root / _CALENDAR, files[_CALENDAR], _CALENDAR_SCHEMA)
    expected_us = (
        np.concatenate(
            [
                np.arange(
                    _nanoseconds(fold.start), _nanoseconds(fold.end), _HOUR_NS, dtype=np.int64
                )
                for fold in folds
            ]
        )
        // 1000
    )
    expected_folds = np.repeat(np.arange(len(folds)), [fold.scheduled_hours for fold in folds])
    if not (
        np.array_equal(_time_ns(table), expected_us)
        and np.array_equal(_numpy(table, "fold"), expected_folds)
    ):
        raise ValueError("Scheduled calendar differs from the bound UTC fold plan")


def _fold_membership(stamps: np.ndarray, folds: tuple[_Fold, ...]) -> np.ndarray:
    starts = np.array([_nanoseconds(fold.start) for fold in folds])
    ends = np.array([_nanoseconds(fold.end) for fold in folds])
    index = np.searchsorted(starts, stamps, side="right") - 1
    return np.where((index >= 0) & (stamps < ends[index]), index, -1)


def _read_mask(path: Path, expected_sha: str) -> np.ndarray:
    data = _authenticate(path, expected_sha)
    if not data.startswith(b"\x93NUMPY"):
        raise ValueError(f"Invalid NPY support mask: {path.name}")
    with io.BytesIO(data) as stream:
        try:
            indices = np.load(stream, allow_pickle=False)
        except (ValueError, EOFError) as error:
            raise ValueError(f"Invalid NPY support mask: {path.name}") from error
        if stream.read(1) or indices.ndim != 1 or indices.dtype != np.dtype("<i4"):
            raise ValueError(f"Invalid int32 support mask: {path.name}")
    return indices


def _expected_support(
    root: Path,
    files: dict[str, str],
    release: _Release,
    inputs: dict,
) -> pa.Table:
    eligibility = _sorted(
        _read_table(
            root / _ELIGIBILITY,
            files[_ELIGIBILITY],
            _SUPPORT_SCHEMA,
            projected=True,
        )
    )
    _check_keys(eligibility)
    if len(eligibility) != inputs["indices_shape"][0]:
        raise ValueError("Eligibility count differs from historical sequence origin axis")
    stamps = _time_ns(eligibility)
    lag_ready = _numpy(eligibility, "lag48_temporal_eligible")
    _, hours = np.unique(stamps, return_inverse=True)
    ready = lag_ready & (
        np.bincount(hours[lag_ready], minlength=hours.max() + 1)[hours] >= release.min_members
    )
    if not np.array_equal(ready, _numpy(eligibility, "input_ready")):
        raise ValueError("Published input readiness differs from label-free lag48 breadth")
    fold_index = _fold_membership(stamps, release.folds)
    published_masks = [mask for mask in inputs["masks"] if mask["part"] == "oof"]
    declaration = [(mask["fold"], mask["rows"], mask["sha256"]) for mask in published_masks]
    expected_masks = [
        (i, fold.scored_rows, fold.mask_sha256) for i, fold in enumerate(release.folds)
    ]
    if sorted(declaration) != expected_masks:
        raise ValueError("Historical training contract support mask binding mismatch")
    indices = _numpy(eligibility, "origin_index")
    for i, fold in enumerate(release.folds):
        scheduled = fold_index == i
        supported = scheduled & ready
        if (
            np.count_nonzero(scheduled) != fold.scheduled_origins
            or np.count_nonzero(supported) != fold.scored_rows
            or len(np.unique(stamps[supported])) != fold.scored_hours
        ):
            raise ValueError(f"Published support counts differ in fold {i}")
        mask = _read_mask(root / f"oof_origin_indices_w{i}.npy", fold.mask_sha256)
        if not np.array_equal(np.sort(mask), np.sort(indices[supported])):
            raise ValueError(f"Published support mask indices differ in fold {i}")
    return eligibility.select(_KEY).filter(pa.array((fold_index >= 0) & ready))


def _validate_scores(scores: pa.Table, expected: pa.Table, release: _Release) -> None:
    _check_keys(scores)
    stamps = _time_ns(scores)
    fold_index = _fold_membership(stamps, release.folds)
    if np.any(fold_index < 0) or not np.array_equal(fold_index, _numpy(scores, "fold")):
        raise ValueError("Wrong historical OOF fold for origin")
    if not np.array_equal(_time_ns(scores, "decision_timestamp_utc"), stamps + _HOUR_NS):
        raise ValueError("Wrong decision timestamp: expected origin plus one hour")
    if not np.all(np.isfinite(_numpy(scores, "score_TCN_L24"))):
        raise ValueError("Expected finite original binary64 scores")
    checkpoint_set = pa.array([fold.checkpoint_sha256 for fold in release.folds], pa.large_string())
    row_checkpoints = pc.call_function(
        "index_in", [scores["checkpoint_sha256"]], options=pc.SetLookupOptions(checkpoint_set)
    ).to_numpy()
    if not np.array_equal(row_checkpoints, fold_index):
        raise ValueError("Wrong OOF checkpoint binding")
    matches_contract = pc.call_function(
        "equal", [scores["contract_sha256"], dict(release.files)[_TRAINING]]
    )
    if not pc.call_function("all", [matches_contract]).as_py():
        raise ValueError("Wrong OOF training contract binding")
    if not scores.select(_KEY).equals(expected):
        raise ValueError("OOF key set differs from the complete published support projection")


def _immutable(table: pa.Table) -> pa.Table:
    # Arrow decoders allocate writable buffers even though a Table has no mutating methods.
    # C11 can reuse these same columns safely once the backing buffers are immutable.
    columns = []
    for column in table.columns:
        chunks = [
            pa.Array.from_buffers(
                chunk.type,
                len(chunk),
                [
                    pa.py_buffer(bytes(buffer)) if buffer is not None else None
                    for buffer in chunk.buffers()
                ],
                null_count=0,
                offset=chunk.offset,
            )
            for chunk in column.chunks
        ]
        columns.append(pa.chunked_array(chunks, type=column.type))
    return pa.Table.from_arrays(columns, schema=table.schema)


def _binding(release: _Release, sequence: dict, manifest: ArtifactBinding) -> PredictionBinding:
    forecasts = []
    for i, fold in enumerate(release.folds):
        train_end = fold.start - timedelta(hours=73)
        inner_start = train_end - timedelta(days=90)
        forecasts.append(
            {
                "window": i,
                "outer_train_start": _utc(fold.train_start).isoformat(),
                "outer_train_end_exclusive": train_end.isoformat(),
                "outer_validation_start": fold.start.isoformat(),
                "outer_validation_end_exclusive": fold.end.isoformat(),
                "inner_train_start": _utc(fold.train_start).isoformat(),
                "inner_train_end_exclusive": (inner_start - timedelta(hours=73)).isoformat(),
                "inner_validation_start": inner_start.isoformat(),
                "inner_validation_end_exclusive": train_end.isoformat(),
                "purge_hours": 73,
                "inner_purge_hours": 73,
                "inner_validation_days": 90,
                "checkpoint_sha256": fold.checkpoint_sha256,
                "mask_sha256": fold.mask_sha256,
                "scheduled_hours": fold.scheduled_hours,
                "scheduled_origins": fold.scheduled_origins,
                "scored_hours": fold.scored_hours,
                "scored_rows": fold.scored_rows,
            }
        )
    files = dict(release.files)
    unscored_origins = sum(fold.scheduled_origins - fold.scored_rows for fold in release.folds)
    unscored_hours = sum(fold.scheduled_hours - fold.scored_hours for fold in release.folds)
    sequence_id = "sha256:" + hashlib.sha256(canonical_metadata_bytes(sequence)).hexdigest()
    return PredictionBinding(
        source_sha256=files[_OOF],
        catalog_manifest=manifest,
        unscored_member_origins=unscored_origins,
        unscored_hours=unscored_hours,
        metadata_json=canonical_metadata_bytes(
            {
                "schema_version": 1,
                "experiment_id": EXPERIMENT_ID,
                "package_id": PACKAGE_ID,
                "model_id": MODEL_ID,
                "arm_id": ARM_ID,
                "reviewed_contract_sha256": REVIEWED_CONTRACT_SHA256,
                "source_kind": "FROZEN_EXTERNAL_PARQUET",
                "market_id": "BINANCE_USDT_PERPETUAL",
                "symbol_identity": "ARCHIVED_SYMBOL_WITHOUT_VERIFIED_ECONOMIC_EPOCH",
                "catalog_manifest_binding_id": binding_id(manifest),
                "classification": "RETROSPECTIVE_EXPLORATORY_EVENT_TIME_PROXY_REPLICATION",
                "strict_PIT_verified": False,
                "untouched_holdout": False,
                "live_forward_validated": False,
                "forecast_decision_offset_hours": 1,
                "artifact_sha256": files,
                "sequence": sequence,
                "sequence_id": sequence_id,
                "folds": forecasts,
                "min_lag48_ready_members": release.min_members,
                "unscored_member_origins": unscored_origins,
                "unscored_hours": unscored_hours,
            }
        ),
    )


def load_sp550_predictions(
    artifact_root: Path,
    *,
    arm_id: str = ARM_ID,
    verify_checkpoint_bytes: bool = False,
) -> AuthenticatedPredictions:
    """Authenticate and admit the entire pinned SP550 score artifact or raise.

    The eligibility Parquet is hashed whole and decoded only through its label-free
    columns. Model checkpoints are never deserialized. Optional custody verification
    also hashes the six opaque checkpoint files at their fixed relative paths.
    """
    if arm_id != ARM_ID:
        raise ValueError("Unsupported W4 score arm")
    release = _RELEASE
    files = dict(release.files)
    root = Path(artifact_root)
    catalog = Path(__file__).resolve().parents[1] / "historical/catalog/catalog.json"
    record = lookup_state(PACKAGE_ID, catalog)
    if len(record.artifact_bindings) != 1 or binding_id(record.artifact_bindings[0]) != (
        _ARCHIVE_MANIFEST_ID
    ):
        raise ValueError("Wrong SP550 catalog manifest binding")
    contract = json.loads(_authenticate(root / _TRAINING, files[_TRAINING]))
    for name in release.metadata_receipts:
        _authenticate(root / name, files[name])
    sequence = _sequence_identity(contract, files)
    _calendar(root, files, release.folds)
    if verify_checkpoint_bytes:
        for i, fold in enumerate(release.folds):
            path = root / "checkpoints" / f"model_tcn_l24_repaired_w{i}.pt"
            _authenticate(path, fold.checkpoint_sha256)
    scores = _sorted(_read_table(root / _OOF, files[_OOF], _OOF_SCHEMA))
    _validate_scores(
        scores, _expected_support(root, files, release, contract["training_inputs"]), release
    )
    return AuthenticatedPredictions(
        _immutable(scores),
        _binding(release, sequence, record.artifact_bindings[0]),
        verify_checkpoint_bytes,
        _proof=_AUTHENTICATED,
    )
