"""Actual SP550-layout TCN inference and canonical XSEC capital replay."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crypto_quant.accounting.capital_account import AccountInstrument, RiskPolicy
from crypto_quant.execution.capital_replay import (
    CapitalReplay,
    CapitalTarget,
    replay_capital_account,
)
from crypto_quant.execution.fill_replay import ExecutionPolicy
from crypto_quant.execution.instruments import CatalogRecord
from crypto_quant.portfolio.sleeves.persistence import HOUR, MIN_NAMES, FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_SHA256
from crypto_quant.portfolio.sleeves.xsec_weights import (
    FuturesSupport,
    TargetWeights,
    desired_futures,
    prepare_futures,
    weights_from_support,
)
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
    provenance_id,
    require_identifier,
    require_sha256,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerCheckpoint
from research.serving.tcn_features import (
    FEATURES,
    SEQUENCE_LENGTH,
    TCNFeatureSources,
    TCNInput,
    prepare_tcn_inputs,
)
from research.serving.tcn_model import TCNRankNet
from research.training.provenance import tensor_identity
from research.training.runtime import TrainingRuntime

# Raw bytes of the sealed W8.6B source/models.py. research/serving/tcn_model.py is a
# formatter-only copy whose Python 3.14 AST dump is identical (ARCHITECTURE_AST_SHA256).
ARCHITECTURE_SOURCE_SHA256 = "6cba152c022739668563fbc5ea4cc56f494860ecf5db295cab6e6e535dd213a0"
ARCHITECTURE_AST_SHA256 = "2235d91e911c1f54c0da472f2bee00640d9ae355ce6e773ea768c8f8ba9d5e45"
ARCHITECTURE_ID = "SP550_TCN_L24_22x24_16_DILATIONS_1_2_4_GELU_RANKNET_V1"
MODEL_SEMANTICS = "UNCONSTRAINED_CROSS_SECTIONAL_RANK_SCORE"
# W8.3 accepted SP550 hour step: discretionary turnover is capped at 24 times unit capital a year.
SP550_TURNOVER_CAP = 24 / 8760
SP550_TRACKER = "SP550_W8_3_UNIT_CAPITAL_HOUR_STEP_24X_V1"
UNCAPPED_DIAGNOSTIC = "UNCAPPED_C12_DESIRED_DIAGNOSTIC_V1"
_SYNTHETIC_MODEL = "SYNTHETIC_ENGINEERING_FIXTURE"
_LOADED = object()


def build_tcn() -> TCNRankNet:
    """The W8-authorized B1 architecture, independent of any historical checkpoint."""
    return TCNRankNet(
        in_channels=22, hidden_channels=16, sequence_length=24, dilations=[1, 2, 4], dropout=0.1
    )


def tcn_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    if any(
        type(tensor) is not torch.Tensor
        or tensor.device.type != "cpu"
        or tensor.dtype is not torch.float32
        or not torch.isfinite(tensor).all().item()
        for tensor in state.values()
    ):
        raise ValueError("Expected finite CPU float32 TCN state tensors")
    return provenance_id(
        {
            "architecture": ARCHITECTURE_ID,
            "parameters": tuple(
                (name, tensor_identity(tensor)) for name, tensor in sorted(state.items())
            ),
        }
    ).removeprefix("sha256:")


@dataclass(frozen=True, slots=True)
class TCNBinding:
    model_id: str
    checkpoint_sha256: str
    state_sha256: str
    feature_source_id: str
    activation_key: ObservationKey
    inference_latency_ns: int = 0

    def __post_init__(self) -> None:
        require_identifier(self.model_id)
        require_sha256(self.checkpoint_sha256)
        require_sha256(self.state_sha256)
        if self.activation_key.instrument_id != self.model_id:
            raise ValueError("Activation key does not bind this model")
        require_sha256(self.feature_source_id.removeprefix("sha256:"))
        if (
            type(self.inference_latency_ns) is not int
            or not 0 <= self.inference_latency_ns < HOUR.value
        ):
            raise ValueError("Invalid modeled TCN inference latency")

    @property
    def binding_id(self) -> str:
        return provenance_id(
            {
                "architecture": ARCHITECTURE_ID,
                "source": ARCHITECTURE_SOURCE_SHA256,
                "model": self.model_id,
                "checkpoint": self.checkpoint_sha256,
                "state": self.state_sha256,
                "features": FEATURES,
                "normalize": "SP550_PER_CHANNEL_NO_FITTED_SCALER",
                "shape": [22, SEQUENCE_LENGTH],
                "semantics": MODEL_SEMANTICS,
                "sources": self.feature_source_id,
                "latency_ns": self.inference_latency_ns,
                "activation": [self.activation_key.source_id, self.activation_key.event_at.value],
                "artifact_class": _SYNTHETIC_MODEL,
            }
        )

    @property
    def activation_value(self) -> tuple[str, ...]:
        return ("SP550_TCN_ACTIVATION_V1", self.binding_id)


class LoadedTCN:
    """Public handle leaves the actual network private to the supported inference route."""

    __slots__ = ("_binding", "_model", "_runtime")

    def __init__(
        self, binding: TCNBinding, model: TCNRankNet, runtime: TrainingRuntime, proof: object
    ) -> None:
        if proof is not _LOADED:
            raise ValueError("Use load_tcn")
        self._binding = binding
        self._model = model
        self._runtime = runtime

    @property
    def binding(self) -> TCNBinding:
        return self._binding


def require_unhooked(model: LoadedTCN) -> None:
    """Refuse module hooks that could replace outputs under an unchanged state identity."""
    for module in model._model.modules():
        if any(
            getattr(module, name, None)
            for name in (
                "_forward_hooks",
                "_forward_pre_hooks",
                "_backward_hooks",
                "_state_dict_hooks",
                "_load_state_dict_pre_hooks",
            )
        ):
            raise ValueError("Loaded TCN modules must not carry hooks")
    # torch.nn.modules.module keeps process-wide hooks in private dictionaries.
    from torch.nn.modules import module as torch_module

    if any(
        getattr(torch_module, name, None)
        for name in ("_global_forward_hooks", "_global_forward_pre_hooks")
    ):
        raise ValueError("Process-wide module forward hooks are not admitted")


def load_tcn(binding: TCNBinding, checkpoint: Path, runtime: TrainingRuntime) -> LoadedTCN:
    """Load only a caller-pinned synthetic state dictionary into the authentic architecture."""
    from io import BytesIO

    runtime.validate()
    if runtime.device.type != "cpu":
        raise ValueError("SP550 synthetic TCN qualification is CPU only")
    data = checkpoint.read_bytes()
    if sha256(data).hexdigest() != binding.checkpoint_sha256:
        raise ValueError("TCN checkpoint bytes differ from binding")
    document = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
    if not isinstance(document, dict) or document.get("artifact_class") != _SYNTHETIC_MODEL:
        raise ValueError("This boundary requires a synthetic TCN checkpoint")
    state = document.get("state_dict")
    if not isinstance(state, dict) or tcn_state_sha256(state) != binding.state_sha256:
        raise ValueError("TCN state identity differs from binding")
    model = build_tcn()
    expected = model.state_dict()
    if set(expected) != set(state) or any(
        expected[name].shape != state[name].shape for name in expected
    ):
        raise ValueError("TCN state layout differs from authenticated SP550 architecture")
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(False)
    return LoadedTCN(binding, model, runtime, _LOADED)


@dataclass(frozen=True, slots=True)
class TCNScore:
    origin: pd.Timestamp
    cutoff: pd.Timestamp
    available_at: pd.Timestamp
    symbol: str
    score: float
    tensor_id: str
    source_members: tuple[str, ...]
    ready_roster: tuple[str, ...]
    activation_id: str
    binding_id: str
    runtime_id: str

    @property
    def prediction_id(self) -> str:
        return provenance_id(
            {
                "schema": "SP550_TCN_PREDICTION_V1",
                "origin": self.origin.value,
                "cutoff": self.cutoff.value,
                "available_at": self.available_at.value,
                "symbol": self.symbol,
                "score": float(self.score).hex(),
                "tensor": self.tensor_id,
                "members": self.source_members,
                "ready": self.ready_roster,
                "activation": self.activation_id,
                "binding": self.binding_id,
                "runtime": self.runtime_id,
                "semantics": MODEL_SEMANTICS,
            }
        )


@dataclass(frozen=True, slots=True)
class XSECTargetBook:
    support: FuturesSupport
    sleeves: TargetWeights
    desired: pd.DataFrame
    capital_targets: tuple[CapitalTarget, ...]
    turnover_policy: str = UNCAPPED_DIAGNOSTIC
    tracked: pd.DataFrame | None = None


def sp550_tracked_weights(
    desired: pd.DataFrame, prices: pd.DataFrame, cap: float = SP550_TURNOVER_CAP
) -> pd.DataFrame:
    """Post-trade unit-capital notionals of the W8.3 SP550 hour step, one row per desired label.

    Row u trades at its close with the completed bar close at open u. Untradable holdings are
    force-exited outside the cap, otherwise alpha = min(1, cap / sum |desired - held|).
    """
    if not 0 < cap < float("inf"):
        raise ValueError("Expected a positive finite turnover cap")
    index = desired.index
    if len(index) and (index[1:] - index[:-1] != HOUR).any():
        raise ValueError("The SP550 tracker requires consecutive hourly desired rows")
    columns = desired.columns
    price = prices.reindex(index=index, columns=columns).to_numpy(dtype="float64")
    target = desired.to_numpy(dtype="float64")
    quantity = np.zeros(len(columns))
    mark = np.zeros(len(columns))
    post = np.zeros(target.shape)
    for row in range(len(index)):
        tradable = np.isfinite(price[row]) & (price[row] > 0)
        mark = np.where(tradable, price[row], mark)
        quantity = np.where(tradable, quantity, 0.0)
        gap = np.where(tradable, target[row] - quantity * mark, 0.0)
        wanted = float(np.abs(gap).sum())
        alpha = 1.0 if wanted <= cap else cap / wanted
        trade = alpha * gap
        quantity = quantity + np.divide(trade, mark, out=np.zeros_like(trade), where=tradable)
        post[row] = quantity * mark
    return pd.DataFrame(post, index=index, columns=columns)


def build_xsec_capital_targets(
    scores: pd.DataFrame,
    schedule: FoldSchedule,
    closes: pd.DataFrame,
    archive_available: Mapping[str, pd.Timestamp],
    *,
    prediction_ids: Mapping[tuple[pd.Timestamp, str], str],
    strategy_id: str,
    clocks: tuple[pd.Timestamp, ...],
    admission_ids: Mapping[tuple[pd.Timestamp, str], str] | None = None,
    turnover_policy: str = UNCAPPED_DIAGNOSTIC,
) -> XSECTargetBook:
    """Use canonical C12 H72 membership, signed sleeves and earliest-use clocks.

    SP550_TRACKER submits the W8.3 turnover-capped unit-capital book, sized against
    decision-time equity. UNCAPPED_DIAGNOSTIC submits the C12 desired book directly.
    """
    require_identifier(strategy_id)
    if turnover_policy not in (SP550_TRACKER, UNCAPPED_DIAGNOSTIC):
        raise ValueError("Unknown XSEC turnover policy")
    clocks = tuple(map(utc_timestamp, clocks))
    if (
        not clocks
        or clocks != tuple(sorted(set(clocks)))
        or any(t - HOUR not in schedule.grid for t in clocks)
    ):
        raise ValueError("Decision clocks must be unique, sorted canonical C12 use clocks")
    if not scores.index.isin(schedule.grid).all():
        raise ValueError("Score keys outside finalized fold support")
    assets = tuple(sorted(scores.columns))
    finite_scores = scores.where(np.isfinite(scores)).stack().dropna().sort_index()
    if set(finite_scores.index) != set(prediction_ids) or any(
        not value for value in prediction_ids.values()
    ):
        raise ValueError("Prediction IDs must describe exact finite score support")
    support = prepare_futures(scores, schedule, closes, archive_available, clocks[-1])
    sleeves = weights_from_support(support)
    desired = desired_futures(sleeves, clocks[-1], symbols=assets)
    tracked = (
        sp550_tracked_weights(desired, closes.reindex(columns=list(assets)))
        if turnover_policy == SP550_TRACKER
        else None
    )
    submitted = desired if tracked is None else tracked
    confirmations = admission_ids or {}
    finalized = iter(pd.DatetimeIndex(support.members.index))
    next_origin = next(finalized, None)
    rolling = sha256()
    targets = []
    for clock in clocks:
        # A sleeve from t is admitted after the t+1 candle closes and first used at t+3.
        while next_origin is not None and next_origin + 3 * HOUR <= clock:
            score_row = scores.reindex(index=[next_origin]).iloc[0]
            evidence = [
                [
                    name,
                    prediction_ids.get((next_origin, name)),
                    float(score_row[name]).hex(),
                    confirmations.get((next_origin, name)),
                    confirmations.get((next_origin + HOUR, name)),
                    bool(support.members.loc[next_origin, name]),
                ]
                for name in assets
            ]
            rolling.update(
                provenance_id({"stamp": next_origin.value, "support": evidence}).encode()
            )
            next_origin = next(finalized, None)
        label = clock - HOUR
        for symbol, weight in submitted.loc[label].items():
            value = Fraction(str(float(weight)))
            source = provenance_id(
                {
                    "schema": "SP550_XSEC_CAPITAL_USE_V1",
                    "fold": schedule.fold,
                    "strategy": strategy_id,
                    "origin_prefix": rolling.hexdigest(),
                    "roster": assets,
                    "tie_policy": CAUSAL_TIE_POLICY_SHA256,
                    "turnover_policy": turnover_policy,
                    "decision": clock.value,
                    "symbol": symbol,
                    "weight": str(value),
                }
            )
            targets.append(CapitalTarget(source, str(symbol), label, clock, value))
    return XSECTargetBook(support, sleeves, desired, tuple(targets), turnover_policy, tracked)


@dataclass(frozen=True, slots=True)
class TCNCapitalRun:
    predictions: tuple[TCNScore, ...]
    inputs: tuple[TCNInput, ...]
    target_book: XSECTargetBook
    replay: CapitalReplay


def run_tcn_capital_pipeline(
    model: LoadedTCN,
    sources: TCNFeatureSources,
    schedule: FoldSchedule,
    *,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    roster: Mapping[str, AccountInstrument],
    admission_source: str,
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    execution_policy: ExecutionPolicy,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    decision_clocks: tuple[pd.Timestamp, ...],
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
    turnover_policy: str = UNCAPPED_DIAGNOSTIC,
) -> TCNCapitalRun:
    """Score authenticated synthetic inputs and submit the canonical signed XSEC targets."""
    if type(model) is not LoadedTCN or model.binding.feature_source_id != sources.source_id:
        raise ValueError("TCN bound to a different feature source")
    require_unhooked(model)
    model._runtime.validate()
    runtime_id = provenance_id(model._runtime.receipt())
    decision_clocks = tuple(map(utc_timestamp, decision_clocks))
    if not decision_clocks:
        raise ValueError("Missing C12 decision clocks")
    grid = schedule.grid
    origins = tuple(grid[(grid + 2 * HOUR <= max(decision_clocks)) & (grid < grid[-2])])
    snapshot = ledger.open_snapshot(checkpoint)
    inputs = prepare_tcn_inputs(
        snapshot,
        sources,
        origins,
        {symbol: instrument.route.signal.instrument_id for symbol, instrument in roster.items()},
    )
    require_unhooked(model)
    if tcn_state_sha256(model._model.state_dict()) != model.binding.state_sha256:
        raise ValueError("Loaded TCN parameter integrity changed")
    if any(module.training for module in model._model.modules()):
        raise ValueError("TCN model must remain in evaluation mode")
    predictions = []
    for batch in inputs:
        available_at = batch.cutoff + pd.Timedelta(model.binding.inference_latency_ns, unit="ns")
        if available_at > batch.origin + 2 * HOUR:
            raise ValueError("TCN output misses C12 sleeve finalization")
        activated = snapshot.require_observation(model.binding.activation_key, batch.cutoff)
        if (
            activated.value != model.binding.activation_value
            or activated.measurement_kind is not MeasurementKind.POINT
        ):
            raise ValueError("TCN model not activated under this binding")
        if len(batch.symbols) < MIN_NAMES:
            continue
        with torch.inference_mode():
            outputs = model._model(torch.from_numpy(batch.values.copy()))
        if (
            outputs.shape != (len(batch.symbols), 1)
            or outputs.dtype != torch.float32
            or not torch.isfinite(outputs).all().item()
        ):
            raise ValueError("Invalid TCN ranking scores")
        for symbol, score in zip(batch.symbols, outputs[:, 0].tolist(), strict=True):
            predictions.append(
                TCNScore(
                    batch.origin,
                    batch.cutoff,
                    available_at,
                    symbol,
                    float(score),
                    batch.tensor_id,
                    batch.members,
                    batch.symbols,
                    activated.binding_id,
                    model.binding.binding_id,
                    runtime_id,
                )
            )
    scores = pd.DataFrame(np.nan, index=pd.DatetimeIndex(origins), columns=sorted(roster))
    for score in predictions:
        scores.loc[score.origin, score.symbol] = score.score

    # C12 admits a name only after both completed perpetual bars are available.
    closes = pd.DataFrame(
        np.nan, index=pd.DatetimeIndex((*origins, origins[-1] + HOUR)), columns=sorted(roster)
    )
    admission_ids = {}
    for stamp in closes.index:
        for symbol, instrument in roster.items():
            key = ObservationKey(admission_source, instrument.instrument.instrument_id, stamp)
            found = snapshot.select(key, stamp + HOUR)
            row = found.observation
            if found.status is not ObservationStatus.AVAILABLE or row is None:
                continue
            if (
                row.measurement_kind is not MeasurementKind.COMPLETED_PERIOD
                or row.period_end != stamp + HOUR
                or row.period_start != stamp
                or type(row.value) is not float
            ):
                raise ValueError("C12 admission requires authenticated completed perpetual closes")
            closes.loc[stamp, symbol] = row.value
            admission_ids[stamp, symbol] = row.binding_id
    book = build_xsec_capital_targets(
        scores,
        schedule,
        closes,
        dict.fromkeys(roster, schedule.start),
        prediction_ids={(row.origin, row.symbol): row.prediction_id for row in predictions},
        strategy_id=model.binding.binding_id,
        clocks=decision_clocks,
        admission_ids=admission_ids,
        turnover_policy=turnover_policy,
    )
    replay = replay_capital_account(
        ledger,
        checkpoint,
        catalog_source_id=catalog_source_id,
        catalog_records=catalog_records,
        targets=book.capital_targets,
        instruments=roster,
        execution_policy=execution_policy,
        risk_policy=risk_policy,
        book_scope_id=book_scope_id,
        valuation_times=valuation_times,
        funding_edges=funding_edges,
    )
    return TCNCapitalRun(tuple(predictions), inputs, book, replay)
