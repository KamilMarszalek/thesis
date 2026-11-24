"""SP550 XSEC and joint futures targets. Clocks use UTC candle-open labels."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from crypto_quant.predictions.contracts import _RELEASE, ARM_ID, MODEL_ID, canonical_metadata_bytes
from crypto_quant.scores.contracts import RawScores, _logical_sha256

from .persistence import HOUR, FoldSchedule, persistent_signals, utc_stamp, validate_wide
from .sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256, size_target

SCORE_SHA256 = "2e73b10704098c1e9a6f9eb69ee641e834ab17131161f78020335b2a4ecffd6b"
_PREDICTION_BINDING_ID = "sha256:08fda51936e1a45366edf5c29968530b2577fe72efa284095946cdc7cb8cd1ec"
_SOURCE_SHA256 = "dad7c20bcb62e20b561371bf2a06187a3d7ec24583f637d2985a7507b6952be1"
_N_SCORES = 2_641_351
_TARGET_INDEX = ["timestamp", "symbol"]


class TargetClock(NamedTuple):
    forecast_available: pd.Timestamp
    admission_and_finalization: pd.Timestamp
    earliest_desired_row: pd.Timestamp
    earliest_use: pd.Timestamp


@dataclass(frozen=True, slots=True)
class SupportBinding:
    finalized_origins: int
    sha256: str


@dataclass(frozen=True, slots=True)
class TargetWeights:
    schedule: FoldSchedule
    arm: str
    weights: pd.Series
    support: SupportBinding | None = None

    def __post_init__(self) -> None:
        index = self.weights.index
        if not isinstance(index, pd.MultiIndex) or list(index.names) != _TARGET_INDEX:
            raise ValueError("Expected target (timestamp, symbol) keys")
        if index.has_duplicates or not np.isfinite(self.weights).all():
            raise ValueError("Duplicate target key or nonfinite weight")
        weights = self.weights.copy()
        if len(index):
            stamps = index.get_level_values("timestamp")
            if not isinstance(stamps, pd.DatetimeIndex) or stamps.tz is None:
                raise ValueError("Target origins must be timezone-aware")
            if not stamps.isin(self.schedule.grid).all():
                raise ValueError("Target origins fall outside the fold")
            if any(not isinstance(s, str) or not s for s in index.get_level_values("symbol")):
                raise ValueError("Expected nonempty archived symbols")
            weights.index = pd.MultiIndex.from_arrays(
                [stamps.tz_convert("UTC"), index.get_level_values("symbol")], names=_TARGET_INDEX
            )
        object.__setattr__(self, "weights", weights.sort_index())

    def clock(self, origin: pd.Timestamp) -> TargetClock:
        """Forecast time, second close, earliest desired row label, earliest use at its close."""
        t = utc_stamp(origin)
        if t not in self.schedule.grid:
            raise ValueError("Target origin falls outside the fold")
        return TargetClock(t + HOUR, t + 2 * HOUR, t + 2 * HOUR, t + 3 * HOUR)

    def serialize(self) -> bytes:
        keys = cast(list[tuple[pd.Timestamp, str]], self.weights.index.to_list())
        return canonical_metadata_bytes(
            {
                "schema": "SP550_B1_FUTURES_SIGNAL_TARGET_V2",
                "tie_policy_id": CAUSAL_TIE_POLICY_ID,
                "tie_policy_sha256": CAUSAL_TIE_POLICY_SHA256,
                "arm": self.arm,
                "fold": self.schedule.fold,
                "start": self.schedule.start.isoformat(),
                "end_exclusive": self.schedule.end_exclusive.isoformat(),
                "support": None if self.support is None else self.support.sha256,
                "rows": [
                    [t.isoformat(), s, float(w).hex()]
                    for (t, s), w in zip(keys, self.weights, strict=True)
                ],
            }
        )

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.serialize()).hexdigest()


@dataclass(frozen=True, slots=True)
class FuturesSupport:
    """Frozen calculation prefix. Scoring H72 readiness remains separate from admission."""

    schedule: FoldSchedule
    ranks: pd.DataFrame
    strength: pd.DataFrame
    members: pd.DataFrame

    def binding(self) -> SupportBinding:
        ready = self.ranks.notna()
        active = ready.any(axis=0)
        symbols = ready.columns[active].to_list()
        finalized = len(ready)
        digest = hashlib.sha256(
            canonical_metadata_bytes(
                {
                    "schema": "SP550_B1_C12_SHARED_SUPPORT_V1",
                    "symbols": symbols,
                    "finalized_origins": finalized,
                }
            )
        )
        for support in (ready, self.members):
            digest.update(np.packbits(support.loc[:, symbols].to_numpy(dtype=bool)).tobytes())
        return SupportBinding(finalized, digest.hexdigest())


def prepare_futures(
    scores: pd.DataFrame,
    schedule: FoldSchedule,
    closes: pd.DataFrame,
    archive_available: Mapping[str, pd.Timestamp],
    as_of: pd.Timestamp,
) -> FuturesSupport:
    """Pure mechanics. Input closes are sanitized perpetual bars keyed by candle open.

    The producer must leave invalid OHLC rows missing, as in WT00. Each bar closes at the
    next hour. The archive input supplies evidence by symbol. A retrospective receipt
    may establish archive presence without establishing strict historical availability.
    """
    now = utc_stamp(as_of)
    validate_wide(scores, "h")
    validate_wide(closes, "h")
    candidates = schedule.grid[:-2]  # The final two origins have no in-fold cohort use.
    finalized = candidates[candidates + 2 * HOUR <= now]
    ranks, strength = persistent_signals(scores.reindex(finalized))
    clock = pd.Series(finalized + 2 * HOUR, index=finalized)
    close0 = closes.reindex(index=finalized, columns=ranks.columns)
    close1 = closes.reindex(index=finalized + HOUR, columns=ranks.columns)
    close1.index = finalized
    raw_prices = np.isfinite(close0) & (close0 > 0) & np.isfinite(close1) & (close1 > 0)
    archive = pd.Series(
        {
            symbol: utc_stamp(archive_available[symbol])
            for symbol in ranks.columns
            if symbol in archive_available
        },
        dtype="datetime64[ns, UTC]",
    ).reindex(ranks.columns)
    archive_known = pd.DataFrame(
        clock.to_numpy()[:, None] >= archive.to_numpy()[None, :],
        index=finalized,
        columns=ranks.columns,
    )
    members = ranks.notna() & raw_prices & archive_known
    return FuturesSupport(schedule, ranks, strength, members)


def _rows_at(stamp: pd.Timestamp, weights: pd.Series) -> pd.Series:
    index = pd.MultiIndex.from_product([[stamp], weights.index], names=_TARGET_INDEX)
    return pd.Series(weights.to_numpy(), index=index, dtype=float)


def _combine_rows(rows: list[pd.Series]) -> pd.Series:
    return (
        pd.concat(rows)
        if rows
        else pd.Series(dtype=float, index=pd.MultiIndex.from_arrays([[], []], names=_TARGET_INDEX))
    )


def weights_from_support(support: FuturesSupport) -> TargetWeights:
    """Size finite H72 XSEC strengths after close and archive admission."""
    out = []
    for stamp in pd.DatetimeIndex(support.members.index):
        members = support.members.loc[stamp]
        scores = support.ranks.loc[stamp, members]
        sized = size_target(scores, support.strength.loc[stamp, members])
        if not sized.empty:
            out.append(_rows_at(stamp, sized))
    return TargetWeights(support.schedule, "XSEC", _combine_rows(out), support.binding())


def authenticated_futures_support(
    scores: RawScores,
    schedule: FoldSchedule,
    closes: pd.DataFrame,
    archive_available: Mapping[str, pd.Timestamp],
    as_of: pd.Timestamp,
) -> FuturesSupport:
    """Bind the public historical route to the reviewed C11 release and original fold."""
    if type(scores) is not RawScores or scores.logical_sha256 != SCORE_SHA256:
        raise ValueError("Expected the frozen C11 SP550 score release")
    metadata = json.loads(scores.metadata_json)
    pins = {
        "arm_id": ARM_ID,
        "model_id": MODEL_ID,
        "logical_sha256": SCORE_SHA256,
        "prediction_binding_id": _PREDICTION_BINDING_ID,
        "source_sha256": _SOURCE_SHA256,
    }
    if (
        not isinstance(metadata, dict)
        or any(metadata.get(key) != value for key, value in pins.items())
        or scores.rows.schema.metadata != {b"crypto_quant.c11": scores.metadata_json}
        or len(scores.rows) != _N_SCORES
    ):
        raise ValueError("Invalid frozen C11 score identity")
    if not 0 <= schedule.fold < len(_RELEASE.folds):
        raise ValueError("Unknown frozen C11 fold")
    fold = _RELEASE.folds[schedule.fold]
    if (schedule.start, schedule.end_exclusive) != (fold.start, fold.end):
        raise ValueError("Schedule does not match the frozen C11 fold")

    columns = ["timestamp", "symbol", "origin_index", "window", "decision_timestamp_utc", "score"]
    if not set(columns) <= set(scores.rows.column_names):
        raise ValueError("Missing frozen C11 logical columns")
    logical_rows = scores.rows.select(columns)
    if (
        any(
            buffer is not None and buffer.is_mutable
            for column in logical_rows.columns
            for chunk in column.chunks
            for buffer in chunk.buffers()
        )
        or _logical_sha256(logical_rows) != SCORE_SHA256
    ):
        raise ValueError("Invalid frozen C11 row digest or mutable input")
    windows = logical_rows["window"]
    selected = logical_rows.filter(
        pc.call_function("equal", [windows, pa.scalar(schedule.fold, type=windows.type)])
    )
    long = selected.select(["timestamp", "symbol", "score"]).to_pandas()
    wide = long.pivot(index="timestamp", columns="symbol", values="score")
    return prepare_futures(wide, schedule, closes, archive_available, as_of)


def build_xsec(
    scores: RawScores,
    schedule: FoldSchedule,
    closes: pd.DataFrame,
    archive_available: Mapping[str, pd.Timestamp],
    as_of: pd.Timestamp,
) -> TargetWeights:
    """Build XSEC targets from the frozen W4 release."""
    return weights_from_support(
        authenticated_futures_support(scores, schedule, closes, archive_available, as_of)
    )


def blend_targets(xsec: TargetWeights, b3: TargetWeights) -> TargetWeights:
    """Blend at the signal target level before the shared futures tracker."""
    if not isinstance(xsec, TargetWeights) or not isinstance(b3, TargetWeights):
        raise ValueError("Expected causal C12 target components")
    if xsec.schedule != b3.schedule:
        raise ValueError("Target components must have the same fold schedule")
    if xsec.support != b3.support:
        raise ValueError("XSEC and B3 targets must share the same finalized support")
    if (xsec.arm, b3.arm) != ("XSEC", "B3"):
        raise ValueError("Expected XSEC and B3 targets in that order")
    blended = (0.5 * xsec.weights).add(0.5 * b3.weights, fill_value=0.0)
    return TargetWeights(xsec.schedule, "XSEC+B3", blended[blended != 0], xsec.support)


def desired_futures(
    targets: TargetWeights, as_of: pd.Timestamp, *, symbols: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Twelve same-fold contributions at offsets 2..13. The row is used at its close."""
    if not isinstance(targets, TargetWeights):
        raise ValueError("Expected causal C12 targets")
    now = utc_stamp(as_of)
    grid = targets.schedule.grid
    grid = grid[grid + HOUR <= now]
    if targets.support is not None and len(grid) - 2 > targets.support.finalized_origins:
        raise ValueError("Requested desired rows exceed the finalized target prefix")
    known = targets.weights[
        targets.weights.index.get_level_values("timestamp").isin(grid - 2 * HOUR)
    ]
    wide = known.unstack("symbol").reindex(grid)
    if symbols is not None:
        if len(set(symbols)) != len(symbols) or not wide.columns.isin(symbols).all():
            raise ValueError("Invalid desired book roster")
        wide = wide.reindex(columns=sorted(symbols))
    wide = wide.fillna(0.0)
    cumulative = wide.cumsum()
    return ((cumulative.shift(2) - cumulative.shift(14).fillna(0.0)) / 12).fillna(0.0)
