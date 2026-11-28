"""Prospective and retrospective strict prediction-input admission on an exact hourly grid."""

from collections.abc import Iterable
from dataclasses import InitVar, dataclass
from enum import StrEnum

import pandas as pd

from crypto_quant.provenance.features import (
    Feature,
    FeatureKey,
    FeatureTiming,
    validate_dependency_revisions,
)
from crypto_quant.provenance.observations import provenance_id, require_identifier, utc_timestamp

HOUR = pd.Timedelta(hours=1)
_ASSEMBLED = object()


class InputMode(StrEnum):
    RETROSPECTIVE = "RETROSPECTIVE"
    PROSPECTIVE = "PROSPECTIVE"


@dataclass(frozen=True, slots=True)
class TemporalInput:
    """Decision input issued by assemble_temporal_input, with oldest-to-newest feature rows."""

    schema_id: str
    channel_ids: tuple[str, ...]
    instrument_id: str
    origin: pd.Timestamp
    cutoff: pd.Timestamp
    mode: InputMode
    rows: tuple[tuple[Feature, ...], ...]
    _proof: InitVar[object | None] = None

    def __post_init__(self, _proof: object | None) -> None:
        if _proof is not _ASSEMBLED:
            raise ValueError("Temporal inputs must be issued by the assembler")

    def __setstate__(self, state: object) -> None:
        raise TypeError("Reassemble temporal inputs from their validated feature dependencies")

    @property
    def binding_id(self) -> str:
        return provenance_id(
            {
                "schema": "CRYPTO_QUANT_TEMPORAL_INPUT_V1",
                "input_schema_id": self.schema_id,
                "channel_ids": self.channel_ids,
                "instrument_id": self.instrument_id,
                "origin_ns": self.origin.value,
                "cutoff_ns": self.cutoff.value,
                "mode": self.mode.value,
                "features": [[feature.binding_id for feature in row] for row in self.rows],
            }
        )

    @property
    def values(self) -> tuple[tuple[float, ...], ...]:
        """Return channel-major values, with slots oldest to newest."""
        return tuple(
            tuple(feature.value for feature in column) for column in zip(*self.rows, strict=True)
        )


def assemble_temporal_input(
    features: Iterable[Feature],
    *,
    schema_id: str,
    channel_ids: tuple[str, ...],
    instrument_id: str,
    origin: pd.Timestamp,
    cutoff: pd.Timestamp,
    hours: int,
    mode: InputMode,
) -> TemporalInput:
    """Require one exact, admissible feature per channel and hour.

    Passed a feature snapshot computed from as-of observation selection. Multiple distinct
    admissible feature bindings per slot are ambiguous and must be resolved by the producer.
    """
    require_identifier(schema_id)
    require_identifier(instrument_id)
    origin, cutoff = utc_timestamp(origin), utc_timestamp(cutoff)
    if origin != origin.floor("h") or origin > cutoff:
        raise ValueError("Expected an exact hourly origin at or before the decision cutoff")
    if type(hours) is not int or hours < 1 or type(mode) is not InputMode:
        raise ValueError("Expected a positive window and typed input mode")
    if type(channel_ids) is not tuple or not channel_ids:
        raise ValueError("Expected a nonempty channel tuple")
    for channel in channel_ids:
        require_identifier(channel)
    if len(set(channel_ids)) != len(channel_ids):
        raise ValueError("Expected unique channel IDs")

    slots = tuple(origin - offset * HOUR for offset in range(hours - 1, -1, -1))
    required = tuple(
        tuple(FeatureKey(channel, instrument_id, slot) for channel in channel_ids) for slot in slots
    )
    keys = {key for row in required for key in row}
    selected: dict[FeatureKey, Feature] = {}
    for feature in features:
        if type(feature) is not Feature:
            raise ValueError("Expected a typed feature")
        if feature.key not in keys or feature.usable_at > cutoff:
            continue
        if mode is InputMode.PROSPECTIVE and feature.timing is not FeatureTiming.PROSPECTIVE:
            continue
        prior = selected.get(feature.key)
        if prior is not None and prior.binding_id != feature.binding_id:
            raise ValueError(f"Conflicting admissible feature revisions for {feature.key}")
        selected[feature.key] = feature
    for required_row in required:
        for key in required_row:
            if key not in selected:
                raise ValueError(f"Missing admissible exact feature: {key}")

    rows = tuple(tuple(selected[key] for key in row) for row in required)
    validate_dependency_revisions(selected.values(), cutoff)
    return TemporalInput(
        schema_id, channel_ids, instrument_id, origin, cutoff, mode, rows, _ASSEMBLED
    )
