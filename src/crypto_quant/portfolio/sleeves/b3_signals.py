"""Use the frozen positive return_168h_rank anchors on SP550 B1 shared support."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from crypto_quant.scores.contracts import RawScores

from .persistence import FoldSchedule, validate_wide
from .sizing import size_target
from .xsec_weights import (
    FuturesSupport,
    TargetWeights,
    _combine_rows,
    _rows_at,
    authenticated_futures_support,
)

B3_ANCHOR_SHA256 = "f0b380b1521d59a5ac25a692e46420ab1948b29f0b166029dab328f5ffd922f3"
_ANCHOR_COLUMNS = ["fold", "timestamp", "symbol", "B3_WEEKLY"]


def load_b3_anchors(path: Path) -> pa.Table:
    """Validate the completed anchor file before decoding the authenticated bytes."""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != B3_ANCHOR_SHA256:
        raise ValueError("Invalid frozen B3 anchor digest")
    return pq.read_table(pa.BufferReader(payload), columns=_ANCHOR_COLUMNS)


def weights_from_anchors(support: FuturesSupport, anchors: pd.DataFrame) -> TargetWeights:
    """Validate the published H72 join, then apply equal-weight B3 legs on live support."""
    validate_wide(anchors, "h")
    aligned = anchors.reindex(index=support.ranks.index, columns=support.ranks.columns)
    if (support.ranks.notna() & ~np.isfinite(aligned)).to_numpy().any():
        raise ValueError("Missing or nonfinite B3 anchor for an H72-ready origin")
    out = []
    for stamp in pd.DatetimeIndex(support.members.index):
        members = support.members.loc[stamp]
        sized = size_target(aligned.loc[stamp, members])
        if not sized.empty:
            out.append(_rows_at(stamp, sized))
    return TargetWeights(support.schedule, "B3", _combine_rows(out), support.binding())


def build_b3(
    path: Path,
    scores: RawScores,
    schedule: FoldSchedule,
    closes: pd.DataFrame,
    archive_available: Mapping[str, pd.Timestamp],
    as_of: pd.Timestamp,
) -> TargetWeights:
    """Build B3 from its unmodified anchors on the same authenticated B1 support."""
    support = authenticated_futures_support(scores, schedule, closes, archive_available, as_of)
    anchors = load_b3_anchors(path)
    folds = anchors["fold"]
    selected = anchors.filter(
        pc.call_function("equal", [folds, pa.scalar(schedule.fold, type=folds.type)])
    )
    part = selected.to_pandas()
    return weights_from_anchors(
        support, part.pivot(index="timestamp", columns="symbol", values="B3_WEEKLY")
    )
