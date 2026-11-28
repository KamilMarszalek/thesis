"""Strict CPU inference of the canonical Python LSTM on the verified technical input boundary.

A bound model is admitted only with its pinned architecture, checkpoint content, scaler, channel
order, initialization prefix and an authenticated activation receipt. Inference accepts only a
``VerifiedLSTMInput`` issued by ``prepare_verified_technical_lstm_input``; there is no raw-array
route.
"""

from dataclasses import InitVar, asdict, dataclass
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crypto_quant.provenance.observations import (
    ObservationKey,
    provenance_id,
    require_identifier,
    require_sha256,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerCheckpoint
from research.models.constants import SEQUENCE_LENGTH
from research.models.lstm_config import LSTMArchConfig
from research.models.lstm_model import LSTMModel
from research.serving.export import ScalerBundle, features_hash, load_checkpoint, reconstruct_model
from research.serving.pit import (
    LSTM_TECHNICAL_COLUMNS,
    VerifiedLSTMInput,
    prepare_verified_technical_lstm_input,
    scaler_sha256,
)
from research.training.provenance import tensor_identity
from research.training.runtime import TrainingRuntime

HOUR = pd.Timedelta(hours=1)
SYNTHETIC_ENGINEERING_FIXTURE = "SYNTHETIC_ENGINEERING_FIXTURE"
# research/features/labels.py: target = 1[log(close[t+h] / close[t]) > threshold], trained with
# BCEWithLogitsLoss, so the single output is a logit of that conditional probability.
OUTPUT_SEMANTICS = "BCE_LOGIT_P_FUTURE_LOG_RETURN_ABOVE_THRESHOLD_V1"
ACTIVATION_SCHEMA = "W9_6A_MODEL_ACTIVATION_V1"
# Technical warm-up: 168 rows are consumed by log_return_168h and volatility_168h.
TECHNICAL_WARMUP_BARS = 168
_LOADED = object()


def checkpoint_sha256(
    arch: LSTMArchConfig, input_size: int, state_dict: dict[str, torch.Tensor]
) -> str:
    """Content identity of an LSTM checkpoint: architecture and exact parameter bytes."""
    if type(input_size) is not int or input_size < 1:
        raise ValueError("Expected a positive model input size")
    tensors = []
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if type(tensor) is not torch.Tensor or tensor.device.type != "cpu":
            raise ValueError("Expected CPU checkpoint tensors")
        tensors.append((name, tensor_identity(tensor)))
    return provenance_id(
        {
            "schema": "W9_6A_LSTM_CHECKPOINT_V1",
            "model_class": "research.models.lstm_model.LSTMModel",
            "arch": asdict(arch),
            "input_size": input_size,
            "tensors": tensors,
        }
    ).removeprefix("sha256:")


@dataclass(frozen=True, slots=True)
class LSTMModelBinding:
    """Trusted model-specific configuration for the integrated technical LSTM route."""

    model_id: str
    artifact_class: str
    hidden_size: int
    num_layers: int
    dropout: float
    output_size: int
    input_size: int
    checkpoint_sha256: str
    source_id: str
    sequence_length: int
    feature_columns: tuple[str, ...]
    scaler_sha256: str
    history_bars: int
    output_semantics: str
    label_horizon_hours: int
    label_threshold: float
    activation_source_id: str
    activation_at: pd.Timestamp
    inference_latency_ns: int
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name in (self.model_id, self.artifact_class, self.source_id):
            require_identifier(name)
        require_identifier(self.activation_source_id)
        require_sha256(self.checkpoint_sha256)
        require_sha256(self.scaler_sha256)
        object.__setattr__(self, "activation_at", utc_timestamp(self.activation_at))
        sizes = (self.hidden_size, self.num_layers, self.output_size, self.input_size)
        if (
            any(type(size) is not int or size < 1 for size in sizes)
            or type(self.dropout) is not float
            or not 0.0 <= self.dropout < 1.0
            or type(self.feature_columns) is not tuple
        ):
            raise ValueError("Expected exact typed LSTM architecture fields")
        if (
            self.feature_columns != LSTM_TECHNICAL_COLUMNS
            or self.input_size != len(self.feature_columns)
            or self.sequence_length != SEQUENCE_LENGTH
        ):
            raise ValueError("The technical route requires the canonical channels and window")
        if self.history_bars != self.sequence_length + TECHNICAL_WARMUP_BARS:
            raise ValueError("The initialization prefix must be the exact canonical warm-up")
        if (
            self.output_size != 1
            or self.output_semantics != OUTPUT_SEMANTICS
            or type(self.label_horizon_hours) is not int
            or self.label_horizon_hours < 1
            or type(self.label_threshold) is not float
            or not isfinite(self.label_threshold)
        ):
            raise ValueError("Expected the canonical single-logit directional output semantics")
        if type(self.inference_latency_ns) is not int or self.inference_latency_ns < 0:
            raise ValueError("Expected a nonnegative modeled inference latency")
        if self.device != "cpu":
            raise ValueError("This qualification binds CPU inference only")

    @property
    def architecture(self) -> LSTMArchConfig:
        return LSTMArchConfig(self.hidden_size, self.num_layers, self.dropout, self.output_size)

    @property
    def features_sha256(self) -> str:
        return features_hash(list(self.feature_columns))

    @property
    def activation_key(self) -> ObservationKey:
        return ObservationKey(self.activation_source_id, self.model_id, self.activation_at)

    @property
    def activation_value(self) -> tuple[str, ...]:
        fields = dict(
            schema=ACTIVATION_SCHEMA,
            model=self.model_id,
            checkpoint=self.checkpoint_sha256,
            scaler=self.scaler_sha256,
        )
        return tuple(sorted(f"{name}={value}" for name, value in fields.items()))

    @property
    def binding_id(self) -> str:
        fields = {name: getattr(self, name) for name in self.__slots__}
        fields["activation_at"] = self.activation_at.value
        fields["label_threshold"] = float(self.label_threshold).hex()
        fields["dropout"] = float(self.dropout).hex()
        return provenance_id({"schema": "W9_6A_LSTM_MODEL_BINDING_V1", **fields})


@dataclass(frozen=True, slots=True)
class LoadedLSTM:
    """Canonical LSTM reconstructed from a checkpoint that matches its binding."""

    binding: LSTMModelBinding
    _model: LSTMModel
    scaler: ScalerBundle
    runtime: TrainingRuntime
    _proof: InitVar[object | None] = None

    def __post_init__(self, _proof: object | None) -> None:
        if _proof is not _LOADED:
            raise ValueError("Load bound models through load_bound_lstm")


def load_bound_lstm(
    binding: LSTMModelBinding,
    checkpoint_path: Path,
    scaler: ScalerBundle,
    runtime: TrainingRuntime,
) -> LoadedLSTM:
    """Reconstruct the canonical model and refuse any artifact the binding does not pin."""
    if type(binding) is not LSTMModelBinding or type(runtime) is not TrainingRuntime:
        raise ValueError("Expected a trusted model binding and an initialized runtime")
    runtime.validate()
    if runtime.device.type != "cpu":
        raise ValueError("This qualification binds CPU inference only")
    arch, state_dict = load_checkpoint(Path(checkpoint_path))
    if asdict(arch) != asdict(binding.architecture):
        raise ValueError("Checkpoint architecture differs from the bound model configuration")
    first = state_dict.get("lstm.weight_ih_l0")
    if type(first) is not torch.Tensor or first.ndim != 2:
        raise ValueError("Checkpoint lacks the canonical LSTM input projection")
    input_size = int(first.shape[1])
    if input_size != binding.input_size:
        raise ValueError("Checkpoint input width differs from the bound channel schema")
    if checkpoint_sha256(arch, input_size, state_dict) != binding.checkpoint_sha256:
        raise ValueError("Checkpoint identity differs from the bound model artifact")
    if (
        type(scaler) is not ScalerBundle
        or tuple(scaler.feature_cols) != binding.feature_columns
        or scaler_sha256(scaler) != binding.scaler_sha256
    ):
        raise ValueError("Scaler differs from the bound model input configuration")
    model = reconstruct_model(arch, input_size=input_size, state_dict=state_dict)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return LoadedLSTM(binding, model, scaler, runtime, _LOADED)


def _forward_verified(loaded: LoadedLSTM, verified: VerifiedLSTMInput) -> float:
    """Run the canonical forward pass on the technical batch prepared inside predict."""
    if type(loaded) is not LoadedLSTM:
        raise ValueError("Expected a bound and loaded canonical LSTM")
    if type(verified) is not VerifiedLSTMInput:
        raise ValueError(
            "Strict inference requires a VerifiedLSTMInput; the raw-array route is not admitted"
        )
    binding = loaded.binding
    loaded.runtime.validate()
    batch = verified.batch
    shape = (1, binding.sequence_length, binding.input_size)
    if (
        verified.shape != shape
        or batch.shape != shape
        or batch.dtype != np.dtype("<f4")
        or verified.features_sha256 != binding.features_sha256
        or sha256(batch.tobytes(order="C")).hexdigest() != verified.tensor_sha256
        or not np.isfinite(batch).all()
    ):
        raise ValueError("Verified batch differs from the bound model input contract")
    model = loaded._model
    if (
        checkpoint_sha256(binding.architecture, binding.input_size, model.state_dict())
        != binding.checkpoint_sha256
    ):
        raise ValueError("Checkpoint identity differs from the bound model artifact at inference")
    model.eval()
    if model.training or any(module.training for module in model.modules()):
        raise ValueError("Inference requires evaluation mode")
    with torch.inference_mode():
        output = model(torch.from_numpy(batch.copy()))
    if output.shape != (1,) or output.dtype != torch.float32 or not torch.isfinite(output).all():
        raise ValueError("Model produced an invalid output")
    return float(output[0])


def probability(logit: float) -> float:
    """Logistic link of the BCE logit, as in engine/src/lstm_strategy.rs ``sigmoid``."""
    if type(logit) is not float or not isfinite(logit):
        raise ValueError("Expected a finite logit")
    return 1.0 / (1.0 + exp(-logit)) if logit >= -700 else 0.0


@dataclass(frozen=True, slots=True)
class LSTMPrediction:
    """One model output computed during the run, bound to its exact model and input."""

    model_binding_id: str
    checkpoint_sha256: str
    activation_receipt_id: str
    signal_instrument_id: str
    origin: pd.Timestamp
    cutoff: pd.Timestamp
    information_at: pd.Timestamp
    available_at: pd.Timestamp
    input_binding_id: str
    temporal_binding_id: str
    tensor_sha256: str
    features_sha256: str
    ledger_position: int
    ledger_head_sha256: str
    source_window_sha256: str
    source_bars: int
    output_semantics: str
    logit: float
    probability: float

    @property
    def prediction_id(self) -> str:
        return provenance_id(
            {
                "schema": "W9_6A_LSTM_PREDICTION_V1",
                "model": self.model_binding_id,
                "checkpoint": self.checkpoint_sha256,
                "activation": self.activation_receipt_id,
                "instrument": self.signal_instrument_id,
                "origin_ns": self.origin.value,
                "cutoff_ns": self.cutoff.value,
                "information_ns": self.information_at.value,
                "available_ns": self.available_at.value,
                "input": self.input_binding_id,
                "tensor_sha256": self.tensor_sha256,
                "source_window_sha256": self.source_window_sha256,
                "semantics": self.output_semantics,
                "logit": float(self.logit).hex(),
                "probability": float(self.probability).hex(),
            }
        )


def predict(
    loaded: LoadedLSTM,
    *,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    instrument_id: str,
    origin: pd.Timestamp,
    cutoff: pd.Timestamp,
) -> LSTMPrediction:
    """Admit the activated model and verified input at ``cutoff``, then run inference."""
    if type(loaded) is not LoadedLSTM or type(ledger) is not CaptureLedger:
        raise ValueError("Expected a loaded bound model and an authenticated capture ledger")
    binding = loaded.binding
    origin, cutoff = utc_timestamp(origin), utc_timestamp(cutoff)
    snapshot = ledger.open_snapshot(checkpoint)
    cutoff = snapshot.require_coverage(cutoff)
    if origin + HOUR > cutoff:
        raise ValueError("The origin bar is not complete at the decision cutoff")
    try:
        activation = snapshot.require_observation(binding.activation_key, cutoff)
    except ValueError as error:
        raise ValueError(f"Model activation evidence is unavailable: {error}") from error
    if activation.value != binding.activation_value:
        raise ValueError("Activation receipt does not activate the bound model artifact")
    history_start = origin - (binding.history_bars - 1) * HOUR
    verified = prepare_verified_technical_lstm_input(
        ledger=ledger,
        checkpoint=checkpoint,
        source_id=binding.source_id,
        instrument_id=instrument_id,
        history_start=history_start,
        origin=origin,
        cutoff=cutoff,
        bundle=loaded.scaler,
        expected_scaler_sha256=binding.scaler_sha256,
        sequence_length=binding.sequence_length,
    )
    # Re-select the source prefix with the boundary's as-of rule to bind its receipts.
    sources = tuple(
        snapshot.require_observation(ObservationKey(binding.source_id, instrument_id, slot), cutoff)
        for slot in pd.date_range(history_start, origin, freq=HOUR)
    )
    clocks = [x.strictly_available_at for x in (*sources, activation)]
    if any(clock is None or clock > cutoff for clock in clocks):
        raise ValueError("Prediction input is not admissible at its cutoff")
    logit = _forward_verified(loaded, verified)
    return LSTMPrediction(
        binding.binding_id,
        binding.checkpoint_sha256,
        activation.binding_id,
        instrument_id,
        origin,
        cutoff,
        max(clock for clock in clocks if clock is not None),
        cutoff + pd.Timedelta(binding.inference_latency_ns, unit="ns"),
        verified.binding_id,
        verified.temporal_binding_id,
        verified.tensor_sha256,
        verified.features_sha256,
        checkpoint.position,
        checkpoint.head_sha256,
        provenance_id({"sources": [x.binding_id for x in sources]}),
        len(sources),
        binding.output_semantics,
        logit,
        probability(logit),
    )
