"""Exact dependency bindings and separate information and feature production clocks."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

import pandas as pd

from crypto_quant.provenance.observations import (
    ObservationKey,
    ObservationVersion,
    provenance_id,
    require_identifier,
    require_sha256,
    select_as_of,
    utc_timestamp,
)


class FeatureTiming(StrEnum):
    RETROSPECTIVE = "RETROSPECTIVE"
    PROSPECTIVE = "PROSPECTIVE"


@dataclass(frozen=True, slots=True)
class FeatureKey:
    """Versioned recipe, stable instrument, and exact feature slot."""

    feature_id: str
    instrument_id: str
    event_at: pd.Timestamp

    def __post_init__(self) -> None:
        require_identifier(self.feature_id)
        require_identifier(self.instrument_id)
        object.__setattr__(self, "event_at", utc_timestamp(self.event_at))


@dataclass(frozen=True, slots=True)
class CrossSection:
    """Required time-specific roster identity and common peer-feature recipe."""

    roster_key: ObservationKey
    peer_feature_id: str

    def __post_init__(self) -> None:
        if type(self.roster_key) is not ObservationKey:
            raise ValueError("Expected a typed roster key")
        require_identifier(self.peer_feature_id)


@dataclass(frozen=True, slots=True)
class Feature:
    """Bind finite output and all required immutable dependencies in recipe order."""

    key: FeatureKey
    value: float
    dependencies: tuple[ObservationVersion | Feature, ...]
    timing: FeatureTiming = FeatureTiming.RETROSPECTIVE
    computed_at: pd.Timestamp | None = None
    published_at: pd.Timestamp | None = None
    production_receipt_sha256: str | None = None
    cross_section: CrossSection | None = None
    information_at: pd.Timestamp = field(init=False)
    usable_at: pd.Timestamp = field(init=False)
    binding_id: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.key) is not FeatureKey or type(self.timing) is not FeatureTiming:
            raise ValueError("Expected a typed feature key and timing mode")
        if type(self.value) is not float or not isfinite(self.value):
            raise ValueError("Expected a finite feature value")
        if type(self.dependencies) is not tuple or not self.dependencies:
            raise ValueError("A feature requires an immutable, nonempty tuple of dependencies")
        self._validate_cross_section()

        information_clocks: list[pd.Timestamp] = []
        usable_clocks: list[pd.Timestamp] = []
        for dependency in self.dependencies:
            if type(dependency) is ObservationVersion:
                available = dependency.strictly_available_at
                if available is None or dependency.value is None:
                    raise ValueError(
                        "Feature observations must have admissible evidence and values"
                    )
                if isinstance(dependency.value, tuple) and self.cross_section is None:
                    raise ValueError("Roster dependencies require a cross-section declaration")
                information_clocks.append(available)
                usable_clocks.append(available)
            elif type(dependency) is Feature:
                if (
                    self.timing is FeatureTiming.PROSPECTIVE
                    and dependency.timing is not FeatureTiming.PROSPECTIVE
                ):
                    raise ValueError(
                        "Prospective features require prospective feature dependencies"
                    )
                information_clocks.append(dependency.information_at)
                usable_clocks.append(dependency.usable_at)
            else:
                raise ValueError("Expected typed observation or feature dependencies")
            if dependency.key.event_at > self.key.event_at:
                raise ValueError("Dependency event is after the feature slot")

        information_at = max(information_clocks)
        validate_dependency_revisions(self.dependencies, information_at)
        computed_at = None if self.computed_at is None else utc_timestamp(self.computed_at)
        published_at = None if self.published_at is None else utc_timestamp(self.published_at)
        dependency_ready = max(usable_clocks)
        if computed_at is not None and computed_at < dependency_ready:
            raise ValueError("Computation predates dependency availability")
        if self.timing is FeatureTiming.PROSPECTIVE:
            if published_at is None or computed_at is None or published_at < computed_at:
                raise ValueError(
                    "Prospective computation and publication clocks are required in order"
                )
            if self.production_receipt_sha256 is None:
                raise ValueError("Prospective publication requires a production receipt digest")
            require_sha256(self.production_receipt_sha256)
        elif published_at is not None or self.production_receipt_sha256 is not None:
            raise ValueError("Retrospective calculation cannot assert prospective publication")

        object.__setattr__(self, "computed_at", computed_at)
        object.__setattr__(self, "published_at", published_at)
        object.__setattr__(self, "information_at", information_at)
        object.__setattr__(
            self, "usable_at", dependency_ready if published_at is None else published_at
        )
        object.__setattr__(
            self,
            "binding_id",
            provenance_id(
                {
                    "schema": "CRYPTO_QUANT_FEATURE_INFORMATION_V1",
                    "feature_id": self.key.feature_id,
                    "instrument_id": self.key.instrument_id,
                    "event_ns": self.key.event_at.value,
                    "value": self.value.hex(),
                    "dependencies": [dependency.binding_id for dependency in self.dependencies],
                    "cross_section_peer_feature_id": (
                        None if self.cross_section is None else self.cross_section.peer_feature_id
                    ),
                    "timing": self.timing.value,
                    "computed_ns": (
                        computed_at.value
                        if published_at is not None and computed_at is not None
                        else None
                    ),
                    "published_ns": published_at.value if published_at is not None else None,
                    "production_receipt_sha256": self.production_receipt_sha256,
                }
            ),
        )

    def _validate_cross_section(self) -> None:
        if self.cross_section is None:
            return
        if type(self.cross_section) is not CrossSection:
            raise ValueError("Expected a typed cross-section declaration")
        roster, *peers = self.dependencies
        if (
            type(roster) is not ObservationVersion
            or roster.key != self.cross_section.roster_key
            or roster.key.event_at != self.key.event_at
            or not isinstance(roster.value, tuple)
            or self.key.instrument_id not in roster.value
        ):
            raise ValueError("Expected the exact-slot roster containing the target")
        expected = tuple(
            FeatureKey(self.cross_section.peer_feature_id, member, self.key.event_at)
            for member in roster.value
        )
        if len(peers) != len(expected) or any(
            type(peer) is not Feature or peer.key != key
            for peer, key in zip(peers, expected, strict=True)
        ):
            raise ValueError("Expected one exact peer feature per roster member, in roster order")


def validate_dependency_revisions(
    dependencies: Iterable[ObservationVersion | Feature], cutoff: pd.Timestamp
) -> None:
    """Apply the observation conflict rule jointly to a selected dependency graph."""
    seen: set[str] = set()
    versions: defaultdict[ObservationKey, list[ObservationVersion]] = defaultdict(list)
    pending = list(dependencies)
    while pending:
        dependency = pending.pop()
        if dependency.binding_id in seen:
            continue
        seen.add(dependency.binding_id)
        if isinstance(dependency, ObservationVersion):
            versions[dependency.key].append(dependency)
        else:
            pending.extend(dependency.dependencies)
    for key, records in versions.items():
        if len(records) > 1:
            select_as_of(records, key, cutoff)
