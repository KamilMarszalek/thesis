"""Integrated route: actual LSTM predictions to targets, W9.5B sizing, IOC fills and accounting.

Order of one decision: authenticated observations usable at the cutoff, canonical technical
features and the verified tensor, actual inference, the banded signal, then a target that becomes
executable at the prediction's modeled availability. ``replay_capital_account`` then sizes each
target from decision-time account state, admits and executes it, and recognizes funding.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from math import isfinite

import pandas as pd

from crypto_quant.accounting.capital_account import AccountInstrument, RiskPolicy
from crypto_quant.execution.capital_replay import (
    CapitalReplay,
    CapitalTarget,
    replay_capital_account,
)
from crypto_quant.execution.fill_replay import ExecutionPolicy
from crypto_quant.execution.instruments import CatalogRecord
from crypto_quant.provenance.observations import provenance_id, require_identifier, utc_timestamp
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerCheckpoint
from research.serving.inference import HOUR, LoadedLSTM, LSTMPrediction, predict


class Signal(StrEnum):
    ENTER = "ENTER"
    EXIT = "EXIT"
    HOLD = "HOLD"


@dataclass(frozen=True, slots=True)
class BandedLongFlatPolicy:
    """The existing banded LSTM decision rule, frozen as fixture parameters.

    As in ``engine/src/strategy.rs`` ``band_signal`` and the position rule of
    ``engine/src/backtest.rs``: a probability at or above ``p_hi`` enters long, one at or below
    ``p_lo`` exits to flat, and any other holds the previous desired state (initially flat).
    The long state targets ``long_weight`` of decision-time equity in the instrument. The
    probability is never used as an expected return or a ranking score.
    """

    p_lo: float
    p_hi: float
    long_weight: Fraction
    cutoff_delay_ns: int

    def __post_init__(self) -> None:
        if (
            type(self.p_lo) is not float
            or type(self.p_hi) is not float
            or not isfinite(self.p_lo)
            or not isfinite(self.p_hi)
            or not 0.0 < self.p_lo <= self.p_hi < 1.0
        ):
            raise ValueError("Expected finite probability thresholds 0 < p_lo <= p_hi < 1")
        if type(self.long_weight) is not Fraction or not 0 < self.long_weight <= 1:
            raise ValueError("Expected an exact long weight in (0, 1]")
        if type(self.cutoff_delay_ns) is not int or self.cutoff_delay_ns < 0:
            raise ValueError("Expected a nonnegative cutoff delay after the origin bar closes")

    @property
    def policy_id(self) -> str:
        return provenance_id(
            {
                "schema": "W9_6A_BANDED_LONG_FLAT_V1",
                "p_lo": float(self.p_lo).hex(),
                "p_hi": float(self.p_hi).hex(),
                "long_weight": str(self.long_weight),
                "cutoff_delay_ns": self.cutoff_delay_ns,
                "initial_state": "FLAT",
            }
        )

    def signal(self, probability: float) -> Signal:
        if type(probability) is not float or not 0.0 <= probability <= 1.0:
            raise ValueError("Expected a probability")
        if probability >= self.p_hi:
            return Signal.ENTER
        if probability <= self.p_lo:
            return Signal.EXIT
        return Signal.HOLD

    def cutoff(self, origin: pd.Timestamp) -> pd.Timestamp:
        return utc_timestamp(origin) + HOUR + pd.Timedelta(self.cutoff_delay_ns, unit="ns")


@dataclass(frozen=True, slots=True)
class ModelTarget:
    """Desired weight derived from one actual prediction under the frozen policy."""

    symbol: str
    execution_instrument_id: str
    prediction: LSTMPrediction
    policy_id: str
    signal: Signal
    long: bool
    weight: Fraction
    previous_target_id: str | None

    @property
    def target_id(self) -> str:
        return provenance_id(
            {
                "schema": "W9_6A_MODEL_TARGET_V1",
                "symbol": self.symbol,
                "signal_instrument": self.prediction.signal_instrument_id,
                "execution_instrument": self.execution_instrument_id,
                "prediction": self.prediction.prediction_id,
                "model": self.prediction.model_binding_id,
                "policy": self.policy_id,
                "signal": self.signal.value,
                "long": self.long,
                "weight": str(self.weight),
                "previous": self.previous_target_id,
                "finalized_ns": self.prediction.available_at.value,
            }
        )

    @property
    def capital_target(self) -> CapitalTarget:
        # Executable from the prediction's modeled availability, never earlier.
        at = self.prediction.available_at
        return CapitalTarget(self.target_id, self.symbol, at, at, self.weight)


def decide(
    policy: BandedLongFlatPolicy,
    symbol: str,
    binding: AccountInstrument,
    prediction: LSTMPrediction,
    previous: ModelTarget | None,
) -> ModelTarget:
    """Map one prediction to the next desired state of the instrument it was computed for."""
    if type(policy) is not BandedLongFlatPolicy or type(prediction) is not LSTMPrediction:
        raise ValueError("Expected the frozen policy and an actual model prediction")
    if type(binding) is not AccountInstrument:
        raise ValueError("Expected a typed account instrument")
    if prediction.signal_instrument_id != binding.route.signal.instrument_id:
        raise ValueError("Prediction instrument differs from the mapped signal instrument")
    if previous is not None and (
        previous.symbol != symbol or previous.prediction.available_at >= prediction.available_at
    ):
        raise ValueError("Expected the previous decision of the same instrument")
    signal = policy.signal(prediction.probability)
    held = previous is not None and previous.long
    long = signal is Signal.ENTER or (signal is Signal.HOLD and held)
    execution = binding.route.execution or binding.route.signal
    return ModelTarget(
        symbol,
        execution.instrument_id,
        prediction,
        policy.policy_id,
        signal,
        long,
        policy.long_weight if long else Fraction(0),
        None if previous is None else previous.target_id,
    )


@dataclass(frozen=True, slots=True)
class ModelCapitalRun:
    model_binding_id: str
    policy_id: str
    runtime_receipt: dict
    predictions: tuple[LSTMPrediction, ...]
    targets: tuple[ModelTarget, ...]
    replay: CapitalReplay

    @property
    def inference_count(self) -> int:
        return len(self.predictions)

    def lineage(self) -> tuple[dict, ...]:
        """One row per target: observations to tensor, prediction, sizing, order and fill."""
        sizing = {row.target.source_target_id: row for row in self.replay.sizing}
        orders = {x.order.target.source_target_id: x for x in self.replay.execution.orders}
        changes = {x.fill.fill_id: x for x in self.replay.execution.history.changes}
        rows = []
        for target in self.targets:
            p = target.prediction
            size = sizing[target.target_id]
            order = orders.get(size.sizing_id)
            fill = None if order is None else order.fill
            change = None if fill is None else changes[fill.fill_id]
            rows.append(
                {
                    "symbol": target.symbol,
                    "source_window_sha256": p.source_window_sha256,
                    "source_bars": p.source_bars,
                    "ledger_position": p.ledger_position,
                    "information_at": p.information_at,
                    "cutoff": p.cutoff,
                    "input_binding_id": p.input_binding_id,
                    "tensor_sha256": p.tensor_sha256,
                    "model_binding_id": p.model_binding_id,
                    "checkpoint_sha256": p.checkpoint_sha256,
                    "activation_receipt_id": p.activation_receipt_id,
                    "prediction_id": p.prediction_id,
                    "prediction_available_at": p.available_at,
                    "logit": p.logit,
                    "probability": p.probability,
                    "signal": target.signal.value,
                    "desired_long": target.long,
                    "weight": str(target.weight),
                    "target_id": target.target_id,
                    "decision_at": size.target.decision_at,
                    "decision_account_state_id": size.account.state_id,
                    "decision_equity": None
                    if size.account.equity is None
                    else str(size.account.equity),
                    "sizing_id": size.sizing_id,
                    "sizing_reason": size.reason,
                    "requested_quantity": None
                    if size.requested_quantity is None
                    else str(size.requested_quantity),
                    "admitted_target_quantity": None
                    if size.admitted_target_quantity is None
                    else str(size.admitted_target_quantity),
                    "order_status": None if order is None else order.status.value,
                    "order_reason": None if order is None else order.reason,
                    "order_attempt_at": None if order is None else order.order.attempt_at,
                    "fill_id": None if fill is None else fill.fill_id,
                    "fill_executed_at": None if fill is None else fill.executed_at,
                    "fill_quantity": None if fill is None else str(fill.quantity),
                    "fill_price": None if fill is None else str(fill.price),
                    "fill_fee": None if fill is None else str(fill.fee),
                    "post_position_id": None if change is None else change.post_position_id,
                    "post_quantity": None if change is None else str(change.post_quantity),
                }
            )
        return tuple(rows)


def _verify_linkage(targets: tuple[ModelTarget, ...], replay: CapitalReplay) -> None:
    """Every sizing, order and fill descends from a model target, in causal clock order."""
    by_id = {x.target_id: x for x in targets}
    if len(by_id) != len(targets) or len(replay.sizing) != len(targets):
        raise ValueError("Capital replay sizing does not cover exactly the model targets")
    sized = {}
    for row in replay.sizing:
        target = by_id.get(row.target.source_target_id)
        if target is None or row.target != target.capital_target:
            raise ValueError("Sizing decision is not derived from a model target")
        p = target.prediction
        if not p.information_at <= p.cutoff <= p.available_at <= row.target.decision_at:
            raise ValueError("Prediction became available after its target decision")
        sized[row.sizing_id] = row
    fills = set()
    for order in replay.execution.orders:
        row = sized.get(order.order.target.source_target_id)
        if row is None or order.order.target.submitted_at != row.target.decision_at:
            raise ValueError("Order is not derived from an admitted model sizing decision")
        if order.order.attempt_at < row.target.decision_at:
            raise ValueError("Order attempt precedes its decision")
        if order.fill is not None:
            if order.fill.executed_at < order.order.attempt_at:
                raise ValueError("Fill precedes execution eligibility")
            fills.add(order.fill.fill_id)
    if {x.fill.fill_id for x in replay.execution.history.changes} != fills:
        raise ValueError("Inventory changed without a model-derived order fill")


def run_lstm_capital_pipeline(
    model: LoadedLSTM,
    policy: BandedLongFlatPolicy,
    *,
    ledger: CaptureLedger,
    checkpoint: LedgerCheckpoint,
    origins: tuple[pd.Timestamp, ...],
    roster: Mapping[str, AccountInstrument],
    catalog_source_id: str,
    catalog_records: tuple[CatalogRecord, ...],
    execution_policy: ExecutionPolicy,
    risk_policy: RiskPolicy,
    book_scope_id: str,
    valuation_times: tuple[pd.Timestamp, ...],
    funding_edges: tuple[pd.Timestamp, ...],
) -> ModelCapitalRun:
    """Run actual inference at every scheduled origin and replay the derived targets.

    Every scheduled prediction must be admissible; a missing, late or corrupted input,
    model or activation aborts the run rather than silently skipping a decision.
    """
    if type(model) is not LoadedLSTM or type(policy) is not BandedLongFlatPolicy:
        raise ValueError("Expected a loaded bound model and the frozen decision policy")
    stamps = tuple(map(utc_timestamp, origins))
    if not stamps or stamps != tuple(sorted(set(stamps))) or any(x != x.floor("h") for x in stamps):
        raise ValueError("Expected strictly increasing exact hourly decision origins")
    instruments = dict(roster)
    for symbol in instruments:
        require_identifier(symbol)
    signals = [x.route.signal.instrument_id for x in instruments.values()]
    if len(set(signals)) != len(signals):
        raise ValueError("Each account symbol requires its own signal instrument")
    predictions: list[LSTMPrediction] = []
    targets: list[ModelTarget] = []
    previous: dict[str, ModelTarget | None] = dict.fromkeys(instruments)
    for origin in stamps:
        cutoff = policy.cutoff(origin)
        for symbol in sorted(instruments):
            binding = instruments[symbol]
            prediction = predict(
                model,
                ledger=ledger,
                checkpoint=checkpoint,
                instrument_id=binding.route.signal.instrument_id,
                origin=origin,
                cutoff=cutoff,
            )
            target = decide(policy, symbol, binding, prediction, previous[symbol])
            predictions.append(prediction)
            targets.append(target)
            previous[symbol] = target
    replay = replay_capital_account(
        ledger,
        checkpoint,
        catalog_source_id=catalog_source_id,
        catalog_records=catalog_records,
        targets=tuple(x.capital_target for x in targets),
        instruments=instruments,
        execution_policy=execution_policy,
        risk_policy=risk_policy,
        book_scope_id=book_scope_id,
        valuation_times=valuation_times,
        funding_edges=funding_edges,
    )
    _verify_linkage(tuple(targets), replay)
    return ModelCapitalRun(
        model.binding.binding_id,
        policy.policy_id,
        model.runtime.receipt(),
        tuple(predictions),
        tuple(targets),
        replay,
    )
