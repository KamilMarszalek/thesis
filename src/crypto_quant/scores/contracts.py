"""C11 deterministic, lossless projection of the approved raw SP550 B1 scores."""

import hashlib
import json
import struct
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from crypto_quant.predictions.contracts import (
    ARM_ID,
    MODEL_ID,
    AuthenticatedPredictions,
    canonical_metadata_bytes,
)

_ROW_HEADER = struct.Struct(">qI")
_ROW_TAIL = struct.Struct(">iBqQ")
_DIGEST_DOMAIN = b"SP550_B1_RAW_SCORE_ROWS_V1\0"


@dataclass(frozen=True, slots=True)
class RawScores:
    """C11 score columns and canonical provenance for the independently hashed rows."""

    rows: pa.Table
    logical_sha256: str
    metadata_json: bytes


def _logical_sha256(rows: pa.Table) -> str:
    digest = hashlib.sha256(_DIGEST_DOMAIN)
    digest.update(len(rows).to_bytes(8, "big"))
    columns = rows.select(
        ["timestamp", "symbol", "origin_index", "window", "decision_timestamp_utc", "score"]
    )
    for batch in columns.to_batches(max_chunksize=65_536):
        stamps, symbols, indices, windows, decisions, scores = batch.columns
        record_fields = zip(
            pc.cast(stamps, pa.int64()).to_numpy(),
            symbols.to_pylist(),
            indices.to_numpy(),
            windows.to_numpy(),
            pc.cast(decisions, pa.int64()).to_numpy(),
            scores.to_numpy().view(np.uint64),
            strict=True,
        )
        for timestamp, symbol, index, window, decision, score_bits in record_fields:
            encoded_symbol = symbol.encode("utf-8")
            digest.update(_ROW_HEADER.pack(timestamp, len(encoded_symbol)))
            digest.update(encoded_symbol)
            digest.update(_ROW_TAIL.pack(index, window, decision, score_bits))
    return digest.hexdigest()


def _constant_column(value: str, size: int) -> pa.DictionaryArray:
    # Dictionary encoding keeps the repeated identity metadata compact and immutable.
    encoded = value.encode("utf-8")
    dictionary = pa.Array.from_buffers(
        pa.string(),
        1,
        [None, pa.py_buffer(struct.pack("<ii", 0, len(encoded))), pa.py_buffer(encoded)],
    )
    indices = pa.Array.from_buffers(pa.int8(), size, [None, pa.py_buffer(bytes(size))])
    return pa.DictionaryArray.from_arrays(indices, dictionary)


def project_sp550_raw_scores(predictions: AuthenticatedPredictions) -> RawScores:
    """Project only authenticated C10 rows in their validated timestamp/symbol order."""
    if type(predictions) is not AuthenticatedPredictions:
        raise ValueError("Expected authenticated SP550 predictions")
    source = predictions.rows
    projected = pa.Table.from_arrays(
        [
            source["timestamp"],
            source["symbol"],
            source["fold"],
            source["decision_timestamp_utc"],
            source["score_TCN_L24"],
            _constant_column(MODEL_ID, len(source)),
            _constant_column(ARM_ID, len(source)),
            source["origin_index"],
        ],
        names=[
            "timestamp",
            "symbol",
            "window",
            "decision_timestamp_utc",
            "score",
            "model_id",
            "arm_id",
            "origin_index",
        ],
    )
    logical_sha256 = _logical_sha256(projected)
    binding = predictions.binding
    metadata = canonical_metadata_bytes(
        {
            "schema_version": 1,
            "arm_id": ARM_ID,
            "model_id": MODEL_ID,
            "source_sha256": binding.source_sha256,
            "logical_sha256": logical_sha256,
            "prediction_binding_id": binding.binding_id,
            "prediction_binding": json.loads(binding.metadata_json),
        }
    )
    return RawScores(
        rows=projected.replace_schema_metadata({b"crypto_quant.c11": metadata}),
        logical_sha256=logical_sha256,
        metadata_json=metadata,
    )
