"""Strict receipt-bearing preparation at the Python LSTM scaler and batch boundary."""

from collections.abc import Iterable
from dataclasses import InitVar, asdict, dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

from crypto_quant.predictions.pit import HOUR, InputMode, assemble_temporal_input
from crypto_quant.provenance.features import CrossSection, Feature, FeatureKey
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationVersion,
    provenance_id,
    require_identifier,
    require_sha256,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    LedgerCheckpoint,
    LedgerSnapshot,
    SnapshotPolicy,
)
from research.features.technical import enrich_technical_indicators
from research.models.constants import SEQUENCE_LENGTH
from research.models.dataset import get_feature_columns
from research.serving.export import ScalerBundle, apply_scaler, features_hash, model_input_batch

_LAYOUT = "BATCH_TIME_FEATURE_FLOAT32_LE_V1"
_PREPARED = object()
TECHNICAL_RECIPE_PREFIX = "canonical-technical-ohlcv-v1/"
LSTM_TECHNICAL_COLUMNS = (
    "log_return_1h",
    "log_return_3h",
    "log_return_6h",
    "log_return_12h",
    "log_return_24h",
    "log_return_168h",
    "hl_range",
    "oc_return",
    "upper_shadow",
    "lower_shadow",
    "volatility_24h",
    "volatility_168h",
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",
    "rsi",
    "bb_width",
    "bb_position",
    "atr_pct",
    "taker_buy_ratio",
)
_BAR_FIELDS = ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_vol")


@dataclass(frozen=True, slots=True)
class ObservationRequirement:
    source_id: str
    lag_hours: int = 0
    instrument_id: str | None = None
    hourly_bar: bool = False

    def __post_init__(self) -> None:
        require_identifier(self.source_id)
        if self.instrument_id is not None:
            require_identifier(self.instrument_id)
        if (
            type(self.lag_hours) is not int
            or self.lag_hours < 0
            or type(self.hourly_bar) is not bool
        ):
            raise ValueError("Expected a nonnegative exact observation lag and measurement rule")


def _require_rules(rules: tuple[ObservationRequirement, ...]) -> None:
    if type(rules) is not tuple or any(type(rule) is not ObservationRequirement for rule in rules):
        raise ValueError("Expected typed immutable observation requirements")


@dataclass(frozen=True, slots=True)
class RosterRequirement:
    source_id: str
    scope_id: str
    peer_recipe_id: str
    peer_observations: tuple[ObservationRequirement, ...]

    def __post_init__(self) -> None:
        for identity in (self.source_id, self.scope_id, self.peer_recipe_id):
            require_identifier(identity)
        _require_rules(self.peer_observations)
        if not self.peer_observations:
            raise ValueError("Each roster peer requires an observation rule")


@dataclass(frozen=True, slots=True)
class Channel:
    column: str
    recipe_id: str
    observations: tuple[ObservationRequirement, ...]
    roster: RosterRequirement | None = None

    def __post_init__(self) -> None:
        require_identifier(self.column)
        require_identifier(self.recipe_id)
        _require_rules(self.observations)
        if self.roster is not None and type(self.roster) is not RosterRequirement:
            raise ValueError("Expected a typed roster requirement")
        if not self.observations and self.roster is None:
            raise ValueError("A channel requires observation or roster dependencies")


@dataclass(frozen=True, slots=True)
class LSTMInputSchema:
    """Trusted model-channel, recipe and scaler configuration for the strict boundary."""

    instrument_id: str
    sequence_length: int
    channels: tuple[Channel, ...]
    scaler_sha256: str

    def __post_init__(self) -> None:
        require_identifier(self.instrument_id)
        require_sha256(self.scaler_sha256)
        if type(self.sequence_length) is not int or self.sequence_length < 1:
            raise ValueError("Expected a positive model sequence length")
        if (
            type(self.channels) is not tuple
            or not self.channels
            or any(type(channel) is not Channel for channel in self.channels)
        ):
            raise ValueError("Expected ordered typed channels")
        if len(set(self.columns)) != len(self.channels) or len(set(self.recipe_ids)) != len(
            self.channels
        ):
            raise ValueError("Expected unique LSTM columns and feature recipes")

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(channel.column for channel in self.channels)

    @property
    def recipe_ids(self) -> tuple[str, ...]:
        return tuple(channel.recipe_id for channel in self.channels)

    @property
    def binding_id(self) -> str:
        return provenance_id({"schema": _LAYOUT, "model_input": asdict(self)})


@dataclass(frozen=True, slots=True)
class VerifiedLSTMInput:
    binding_id: str
    temporal_binding_id: str
    features_sha256: str
    tensor_sha256: str
    checkpoint: LedgerCheckpoint
    policy: SnapshotPolicy
    shape: tuple[int, int, int]
    _tensor_bytes: bytes
    _proof: InitVar[object | None] = None

    def __post_init__(self, _proof: object | None) -> None:
        if _proof is not _PREPARED:
            raise ValueError("Rebuild the batch through the verified handoff")

    def __setstate__(self, state: object) -> None:
        raise TypeError("Rebuild the batch through the verified handoff")

    @property
    def batch(self) -> np.ndarray:
        """The exact batch authorized by this receipt."""
        return np.frombuffer(self._tensor_bytes, dtype="<f4").reshape(self.shape)


def _validated_scaler(bundle: ScalerBundle) -> ScalerBundle:
    if type(bundle) is not ScalerBundle:
        raise ValueError("Expected a canonical scaler bundle")
    columns = list(bundle.feature_cols)
    for column in columns:
        require_identifier(column)
    mean = np.array(bundle.mean, copy=True)
    scale = np.array(bundle.scale, copy=True)
    if (
        not columns
        or len(set(columns)) != len(columns)
        or mean.shape != (len(columns),)
        or scale.shape != mean.shape
        or mean.dtype != np.dtype(np.float32)
        or scale.dtype != mean.dtype
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Expected aligned finite float32 scaler parameters with positive scales")
    return ScalerBundle(columns, mean, scale)


def _scaler_digest(bundle: ScalerBundle) -> str:
    return provenance_id(
        {
            "schema": "CRYPTO_QUANT_LSTM_SCALER_V1",
            "features_sha256": features_hash(bundle.feature_cols),
            "mean": bundle.mean.astype("<f4", copy=False).tobytes().hex(),
            "scale": bundle.scale.astype("<f4", copy=False).tobytes().hex(),
        }
    ).removeprefix("sha256:")


def scaler_sha256(bundle: ScalerBundle) -> str:
    """Fingerprint scaler metadata for the trusted input configuration."""
    return _scaler_digest(_validated_scaler(bundle))


def _require_observations(feature: Feature, rules: tuple[ObservationRequirement, ...]) -> None:
    matching: dict[ObservationKey, list[ObservationVersion]] = {}
    seen: set[str] = set()
    pending = list(feature.dependencies)
    while pending:
        node = pending.pop()
        if node.binding_id in seen:
            continue
        seen.add(node.binding_id)
        if isinstance(node, ObservationVersion):
            matching.setdefault(node.key, []).append(node)
        else:
            pending.extend(node.dependencies)
    for rule in rules:
        instrument = feature.key.instrument_id if rule.instrument_id is None else rule.instrument_id
        event = feature.key.event_at - rule.lag_hours * HOUR
        key = ObservationKey(rule.source_id, instrument, event)
        kind = MeasurementKind.COMPLETED_PERIOD if rule.hourly_bar else MeasurementKind.POINT
        versions = matching.get(key, ())
        if not any(
            version.measurement_kind is kind
            and (
                not rule.hourly_bar
                or (version.period_start == event and version.period_end == event + HOUR)
            )
            for version in versions
        ):
            raise ValueError(f"Missing required observation with the configured measurement: {key}")


def _verify_channel(feature: Feature, channel: Channel) -> None:
    if channel.observations:
        _require_observations(feature, channel.observations)
    rule = channel.roster
    if rule is None:
        if feature.cross_section is not None:
            raise ValueError("Unexpected roster for this model channel")
        return
    roster_key = ObservationKey(rule.source_id, rule.scope_id, feature.key.event_at)
    if feature.cross_section != CrossSection(roster_key, rule.peer_recipe_id):
        raise ValueError("Model channel requires the configured exact-slot roster")
    for peer in feature.dependencies[1:]:
        if not isinstance(peer, Feature):
            raise ValueError("Model roster requires typed peer features")
        _require_observations(peer, rule.peer_observations)


def prepare_verified_lstm_input(
    features: Iterable[Feature],
    *,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    schema: LSTMInputSchema,
    bundle: ScalerBundle,
    origin: pd.Timestamp,
    cutoff: pd.Timestamp,
    policy: SnapshotPolicy,
) -> VerifiedLSTMInput:
    """Verify declared lineage of features from a configured recipe producer."""
    if type(ledger) is not CaptureLedger or type(schema) is not LSTMInputSchema:
        raise ValueError("Expected a configured capture ledger and LSTM input schema")
    if type(policy) is not SnapshotPolicy:
        raise ValueError("Expected an explicit snapshot policy")
    if any(recipe.startswith(TECHNICAL_RECIPE_PREFIX) for recipe in schema.recipe_ids):
        raise ValueError("Canonical technical recipes require the ledger-backed technical entry")
    return _prepare_lstm_input(
        features, ledger.open_snapshot(checkpoint), schema, bundle, origin, cutoff, policy
    )


def _prepare_lstm_input(
    features: Iterable[Feature],
    snapshot: LedgerSnapshot,
    schema: LSTMInputSchema,
    bundle: ScalerBundle,
    origin: pd.Timestamp,
    cutoff: pd.Timestamp,
    policy: SnapshotPolicy,
) -> VerifiedLSTMInput:
    scaler = _validated_scaler(bundle)
    if tuple(scaler.feature_cols) != schema.columns:
        raise ValueError("Scaler feature order differs from the model input schema")
    if _scaler_digest(scaler) != schema.scaler_sha256:
        raise ValueError("Scaler does not match the trusted model input fingerprint")

    cutoff = snapshot.require_coverage(cutoff)
    temporal = assemble_temporal_input(
        features,
        schema_id=schema.binding_id,
        channel_ids=schema.recipe_ids,
        instrument_id=schema.instrument_id,
        origin=origin,
        cutoff=cutoff,
        hours=schema.sequence_length,
        mode=InputMode.RETROSPECTIVE
        if policy is SnapshotPolicy.COHERENT
        else InputMode.PROSPECTIVE,
    )
    snapshot.verify_features((feature for row in temporal.rows for feature in row), cutoff, policy)
    for row in temporal.rows:
        for feature, channel in zip(row, schema.channels, strict=True):
            _verify_channel(feature, channel)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw = np.asarray(
            [[feature.value for feature in row] for row in temporal.rows], dtype=np.float32
        )
        batch = model_input_batch(apply_scaler(raw, scaler))
    shape = (1, schema.sequence_length, len(schema.channels))
    if batch.shape != shape or not np.isfinite(raw).all() or not np.isfinite(batch).all():
        raise ValueError("Expected an exact and finite float32 LSTM batch")
    tensor = batch.astype("<f4", copy=False).tobytes(order="C")
    tensor_sha = sha256(tensor).hexdigest()
    return VerifiedLSTMInput(
        binding_id=provenance_id(
            {
                "schema": _LAYOUT,
                "snapshot_policy": policy.value,
                "temporal_input": temporal.binding_id,
                "tensor_sha256": tensor_sha,
            }
        ),
        temporal_binding_id=temporal.binding_id,
        features_sha256=features_hash(scaler.feature_cols),
        tensor_sha256=tensor_sha,
        checkpoint=snapshot.checkpoint,
        policy=policy,
        shape=shape,
        _tensor_bytes=tensor,
        _proof=_PREPARED,
    )


def prepare_verified_technical_lstm_input(
    *,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    source_id: str,
    instrument_id: str,
    history_start: pd.Timestamp,
    origin: pd.Timestamp,
    cutoff: pd.Timestamp,
    bundle: ScalerBundle,
    expected_scaler_sha256: str,
    sequence_length: int = SEQUENCE_LENGTH,
) -> VerifiedLSTMInput:
    """Compute the active technical channel matrix from a coherent authenticated OHLCV prefix."""
    if type(ledger) is not CaptureLedger:
        raise ValueError("Expected a configured capture ledger")
    rule = ObservationRequirement(source_id, hourly_bar=True)
    schema = LSTMInputSchema(
        instrument_id,
        sequence_length,
        tuple(
            Channel(column, TECHNICAL_RECIPE_PREFIX + column, (rule,))
            for column in LSTM_TECHNICAL_COLUMNS
        ),
        expected_scaler_sha256,
    )
    history_start, origin = utc_timestamp(history_start), utc_timestamp(origin)
    if (
        history_start != history_start.floor("h")
        or origin != origin.floor("h")
        or history_start > origin
    ):
        raise ValueError("Expected an exact hourly feature history prefix")
    if origin - history_start < (sequence_length + 167) * HOUR:
        raise ValueError("Incomplete canonical technical warm-up and model window")
    snapshot = ledger.open_snapshot(checkpoint)
    cutoff = snapshot.require_coverage(cutoff)
    if origin > cutoff:
        raise ValueError("Decision cutoff precedes the model origin")
    slots = pd.date_range(history_start, origin, freq=HOUR)
    observations = []
    candles = []
    for slot in slots:
        version = snapshot.require_observation(
            ObservationKey(source_id, instrument_id, slot), cutoff
        )
        if (
            version.measurement_kind is not MeasurementKind.COMPLETED_PERIOD
            or version.period_start != slot
            or version.period_end != slot + HOUR
        ):
            raise ValueError("Canonical technical features require an exact completed hourly bar")
        fields = snapshot.numeric_fields(version)
        if any(field not in fields for field in _BAR_FIELDS):
            raise ValueError("Canonical technical input requires every authenticated OHLCV field")
        opening, high, low, close, volume, taker = (fields[field] for field in _BAR_FIELDS)
        if (
            version.value != close
            or min(opening, high, low, close) <= 0
            or high < max(opening, close)
            or low > min(opening, close)
            or not 0 <= taker <= volume
        ):
            raise ValueError("Invalid authenticated canonical OHLCV values")
        observations.append(version)
        candles.append((opening, high, low, close, volume, taker))

    frame = enrich_technical_indicators(
        pd.DataFrame(candles, columns=list(_BAR_FIELDS), index=slots)
    )
    if tuple(get_feature_columns(frame)) != schema.columns or tuple(
        frame.index[-sequence_length:]
    ) != tuple(slots[-sequence_length:]):
        raise ValueError("Incomplete exact canonical technical output schema or window")
    features = []
    for offset, (slot, values) in enumerate(
        zip(
            frame.index[-sequence_length:],
            frame[list(schema.columns)].to_numpy()[-sequence_length:],
            strict=True,
        ),
        start=len(slots) - sequence_length,
    ):
        dependency = Feature(
            FeatureKey("canonical-ohlcv-prefix-v1", instrument_id, slot),
            candles[offset][3],
            tuple(observations[: offset + 1]),
        )
        features.extend(
            Feature(FeatureKey(recipe, instrument_id, slot), float(value), (dependency,))
            for recipe, value in zip(schema.recipe_ids, values, strict=True)
        )
    return _prepare_lstm_input(
        features, snapshot, schema, bundle, origin, cutoff, SnapshotPolicy.COHERENT
    )
