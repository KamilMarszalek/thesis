"""Offline W9.6A exercise. Every market, model parameter, receipt and clock here is invented.

Authenticated synthetic spot OHLCV feeds the canonical technical features and the W9.3B verified
tensor. A deterministically initialized synthetic checkpoint of the canonical LSTM runs actual
CPU inference; the banded long/flat rule turns each probability into a target for a mapped linear
perpetual; the W9.5B route sizes, admits, fills and accounts for it. The checkpoint is a
SYNTHETIC ENGINEERING FIXTURE, not a trained or validated model, and no result here says anything
about profitability.
"""

import hashlib
import json
import tempfile
from dataclasses import asdict, replace
from decimal import ROUND_FLOOR, Decimal
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crypto_quant.execution.instruments import (
    InstrumentIdentity,
    InstrumentMapping,
    InstrumentMetadata,
    InstrumentRoute,
    MarketClass,
    Payoff,
    QuantityUnit,
)
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import Delivery, observation_payload
from research.features.technical import enrich_technical_indicators
from research.models.constants import SEQUENCE_LENGTH
from research.models.lstm_config import LSTMArchConfig
from research.models.lstm_model import LSTMModel
from research.scripts.w9_5b_capital_demo import CapitalScenario, at, describe, hours
from research.serving.export import ScalerBundle
from research.serving.inference import (
    OUTPUT_SEMANTICS,
    SYNTHETIC_ENGINEERING_FIXTURE,
    TECHNICAL_WARMUP_BARS,
    LoadedLSTM,
    LSTMModelBinding,
    checkpoint_sha256,
    load_bound_lstm,
)
from research.serving.model_capital import (
    BandedLongFlatPolicy,
    ModelCapitalRun,
    Signal,
    run_lstm_capital_pipeline,
)
from research.serving.pit import LSTM_TECHNICAL_COLUMNS, scaler_sha256
from research.training.runtime import TrainingRuntime

D = Decimal
HOUR_S = 3600
SYMBOLS = ("AAA", "BBB")
SPOT_SOURCE = "invented-spot-ohlcv"
ACTIVATION_SOURCE = "model-activation"
MODEL_ID = "w9-6a-synthetic-lstm-fixture"
# Fixture parameters, all fixed before any qualification run and never fitted to outcomes.
FIXTURE_SEED = 7
INTERVENTION_SEED = 20261128
# Widen the logit range of the random fixture so the probability band is exercised, then set the
# output bias so that the standardized-mean (all-zero) input maps to logit 0. Data-independent.
OUTPUT_GAIN = 24.0
PATHS = {"AAA": (101, 100.0, 96, 0.004, 0.0), "BBB": (202, 200.0, 150, 0.003, 1.3)}
FIRST_SLOT = -(SEQUENCE_LENGTH + TECHNICAL_WARMUP_BARS) + 1  # first bar of the first prefix
LAST_SLOT = 71
BAR_DELAY_S = 5
CUTOFF_DELAY_S = 10
INFERENCE_LATENCY_S = 20
ORIGINS = tuple(range(0, 65, 8))
EDGES = tuple(range(8, 73, 8))
VALUATION_HOURS = tuple(range(0, 73, 8))
RATES = {"AAA": {48: "-0.0001"}, "BBB": {}}
BASE_RATE = {"AAA": "0.0001", "BBB": "0.00015"}
CORRECTION = ("AAA", 40, "0.0004", 44)  # symbol, edge, corrected rate, received hour
LIQUIDITY = {(32, "BBB"): "5"}  # (origin hour, symbol) -> executable ask size
POLICY = BandedLongFlatPolicy(0.45, 0.55, Fraction(2, 5), CUTOFF_DELAY_S * 10**9)
PERTURB_AT_HOUR = 38


def closes(symbol: str) -> np.ndarray:
    seed, base, period, amplitude, phase = PATHS[symbol]
    rng = np.random.default_rng(seed)
    count = LAST_SLOT - FIRST_SLOT + 1
    t = np.arange(count)
    drift = amplitude * np.sin(2 * np.pi * t / period + phase)
    return base * np.exp(np.cumsum(drift + rng.normal(0, 0.006, count)))


@cache
def bars(symbol: str) -> dict[int, dict[str, float]]:
    """Invented completed hourly bars keyed by slot hour."""
    seed = PATHS[symbol][0]
    rng = np.random.default_rng(seed + 1)
    close = closes(symbol)
    rows = {}
    for index, slot in enumerate(range(FIRST_SLOT, LAST_SLOT + 1)):
        c = float(close[index])
        o = float(close[index - 1]) if index else c
        high = max(o, c) * (1 + abs(float(rng.normal(0, 0.002))))
        low = min(o, c) * (1 - abs(float(rng.normal(0, 0.002))))
        volume = 1e6 * (1 + 0.3 * abs(float(rng.normal())))
        taker = volume * min(0.95, max(0.05, 0.5 + 20 * float(np.log(c / o))))
        rows[slot] = dict(
            open=o, high=high, low=low, close=c, quote_volume=volume, taker_buy_quote_vol=taker
        )
    return rows


def cents(value: float) -> Decimal:
    return D(repr(value)).quantize(D("0.01"), rounding=ROUND_FLOOR)


def mark_at(symbol: str, hour: int) -> Decimal:
    """The reference mark at hour h is the close of the bar that completed at h."""
    return cents(bars(symbol)[hour - 1]["close"])


def fixture_scaler() -> ScalerBundle:
    """Invented scaler: moments of the pre-decision warm-up features of both instruments."""
    rows = []
    for symbol in SYMBOLS:
        frame = pd.DataFrame.from_dict(
            {slot: row for slot, row in bars(symbol).items() if slot < 0}, orient="index"
        )
        frame.index = pd.DatetimeIndex([at(hours(slot)) for slot in frame.index])
        rows.append(enrich_technical_indicators(frame)[list(LSTM_TECHNICAL_COLUMNS)])
    values = pd.concat(rows).to_numpy(np.float64)
    return ScalerBundle(
        list(LSTM_TECHNICAL_COLUMNS),
        values.mean(axis=0).astype(np.float32),
        np.maximum(values.std(axis=0), 1e-6).astype(np.float32),
    )


def write_synthetic_checkpoint(path: Path, seed: int) -> str:
    """Deterministic invented parameters for the canonical LSTM, saved in train_lstm format."""
    arch = LSTMArchConfig()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LSTMModel(len(LSTM_TECHNICAL_COLUMNS), **asdict(arch))
    model.eval()
    with torch.no_grad():
        model.fc.weight.mul_(OUTPUT_GAIN)
        model.fc.bias.zero_()
        neutral = model(torch.zeros(1, SEQUENCE_LENGTH, len(LSTM_TECHNICAL_COLUMNS)))
        model.fc.bias.sub_(neutral)
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    torch.save(
        {
            "state_dict": state,
            "arch_config": asdict(arch),
            "artifact_class": SYNTHETIC_ENGINEERING_FIXTURE,
            "fixture_recipe": {
                "torch_seed": seed,
                "fc_gain": OUTPUT_GAIN,
                "fc_bias": "minus the logit of the all-zero standardized input",
            },
        },
        path,
    )
    return checkpoint_sha256(arch, len(LSTM_TECHNICAL_COLUMNS), state)


def model_binding(checkpoint: str, scaler: ScalerBundle, **changes) -> LSTMModelBinding:
    arch = LSTMArchConfig()
    binding = LSTMModelBinding(
        MODEL_ID,
        SYNTHETIC_ENGINEERING_FIXTURE,
        arch.hidden_size,
        arch.num_layers,
        float(arch.dropout),
        arch.output_size,
        len(LSTM_TECHNICAL_COLUMNS),
        checkpoint,
        SPOT_SOURCE,
        SEQUENCE_LENGTH,
        LSTM_TECHNICAL_COLUMNS,
        scaler_sha256(scaler),
        SEQUENCE_LENGTH + TECHNICAL_WARMUP_BARS,
        OUTPUT_SEMANTICS,
        24,
        0.0,
        ACTIVATION_SOURCE,
        at(-HOUR_S),
        INFERENCE_LATENCY_S * 10**9,
    )
    return replace(binding, **changes) if changes else binding


class ModelScenario(CapitalScenario):
    """W9.5B account fixture with spot signal instruments mapped to linear perpetuals."""

    def __init__(self, directory: Path, **options) -> None:
        super().__init__(directory, symbols=SYMBOLS, **options)
        self.spot: dict[str, InstrumentIdentity] = {}
        for symbol in SYMBOLS:
            perp = self.metadata[symbol]
            spot_id = InstrumentIdentity("invented-venue", MarketClass.SPOT, symbol, "spot-1")
            spot = InstrumentMetadata(
                spot_id,
                f"native-spot-{symbol}",
                symbol,
                self.settlement,
                None,
                None,
                None,
                QuantityUnit.BASE_ASSET,
                Payoff.NONE,
                perp.listed_at,
                None,
                perp.valid_from,
                perp.valid_to,
                SPOT_SOURCE,
                None,
                "c" * 64,
            )
            mapping = InstrumentMapping(
                spot.scope_id,
                perp.scope_id,
                spot.record_id,
                perp.record_id,
                perp.valid_from,
                perp.valid_to,
                "d" * 64,
            )
            for record in (spot, mapping):
                self.records.append(record)
                self.entry("catalog", record.scope_id, -2 * HOUR_S, -HOUR_S, (record.record_id,))
            self.spot[symbol] = spot_id
            row = self.instruments[symbol]
            self.instruments[symbol] = replace(
                row, route=InstrumentRoute(spot_id, self.identity[symbol])
            )

    def bar(self, symbol: str, slot: int, fields: dict[str, float], *, revision=0, received=None):
        key = ObservationKey(SPOT_SOURCE, self.spot[symbol].instrument_id, at(hours(slot)))
        payload = observation_payload(
            key,
            f"revision-{revision}",
            revision,
            fields["close"],
            MeasurementKind.COMPLETED_PERIOD,
            period_start=key.event_at,
            period_end=key.event_at + pd.Timedelta(hours=1),
            numeric_fields=fields,
        )
        clock = hours(slot + 1, BAR_DELAY_S) if received is None else received
        self.deliveries.append(Delivery(payload, at(clock), at(clock)))

    def activate(self, binding: LSTMModelBinding, received: int) -> None:
        payload = observation_payload(
            binding.activation_key,
            "activation-0",
            0,
            binding.activation_value,
            MeasurementKind.POINT,
        )
        self.deliveries.append(Delivery(payload, at(received), at(received)))


def decision_clock(origin: int) -> int:
    return hours(origin + 1, CUTOFF_DELAY_S + INFERENCE_LATENCY_S)


def build(
    directory: Path,
    binding: LSTMModelBinding,
    *,
    filename: str = "w9_6a.sqlite",
    activate: bool = True,
    drop_terminal_witnesses: bool = False,
    quote_shift: dict[tuple[int, str], str] | None = None,
    future: bool = False,
    omit_bar: tuple[str, int] | None = None,
    scenario_options: dict[str, str] | None = None,
) -> ModelScenario:
    scenario = ModelScenario(directory, filename=filename, **(scenario_options or {}))
    for symbol in SYMBOLS:
        for slot, fields in bars(symbol).items():
            # Bars received after the terminal coverage barrier stay outside the ledger.
            if (symbol, slot) != omit_bar and slot < VALUATION_HOURS[-1] - 1:
                scenario.bar(symbol, slot, fields)
        for hour in range(0, 73):
            scenario.mark(symbol, hours(hour), mark_at(symbol, hour))
        for origin in ORIGINS:
            mid = mark_at(symbol, origin + 1)
            bid = (mid * D("0.9998")).quantize(D("0.01"), rounding=ROUND_FLOOR)
            ask = bid + max(D("0.01"), (mid * D("0.0004")).quantize(D("0.01")))
            shift = D((quote_shift or {}).get((origin, symbol), "0"))
            scenario.quote(
                symbol,
                decision_clock(origin) + 2,
                bid=bid + shift,
                ask=ask + shift,
                ask_size=LIQUIDITY.get((origin, symbol), "500"),
            )
        events: dict[int, list[str]] = {}
        for edge in EDGES:
            received = hours(edge) if edge == EDGES[-1] else hours(edge, 10)
            rate = RATES[symbol].get(edge, BASE_RATE[symbol])
            events[edge] = [
                scenario.funding(
                    symbol, hours(edge), mark_at(symbol, edge), D(rate), received=received
                )
            ]
        name, edge, rate, received = CORRECTION
        if name == symbol:
            scenario.funding(
                symbol,
                hours(edge),
                mark_at(symbol, edge),
                D(rate),
                received=hours(received),
                revision=1,
            )
        for edge, roster in events.items():
            if drop_terminal_witnesses and edge == EDGES[-1]:
                continue
            received = hours(edge) if edge == EDGES[-1] else hours(edge, 60)
            scenario.witness(symbol, hours(edge - 8), hours(edge), *roster, received=received)
    if activate:
        scenario.activate(binding, -HOUR_S + 60)
    if future:
        add_future_evidence(scenario)
    return scenario


def add_future_evidence(scenario: ModelScenario) -> None:
    """Later revisions and evidence, all received after the perturbation clock."""
    late = hours(PERTURB_AT_HOUR, 30)
    revised = dict(bars("AAA")[30])  # copy: bars() is cached
    revised["close"] = revised["close"] * 1.05
    revised["high"] = max(revised["high"], revised["close"])
    scenario.bar("AAA", 30, revised, revision=1, received=late)
    scenario.funding("AAA", hours(32), mark_at("AAA", 32), D("0.0009"), received=late, revision=1)
    scenario.mark("BBB", hours(50), mark_at("BBB", 50) + 1, received=hours(51), revision=1)


def run(
    scenario: ModelScenario, model: LoadedLSTM, *, scope_id: str = "w9-6a-account"
) -> ModelCapitalRun:
    checkpoint = scenario.seal(hours(VALUATION_HOURS[-1]))
    return run_lstm_capital_pipeline(
        model,
        POLICY,
        ledger=scenario.ledger,
        checkpoint=checkpoint,
        origins=tuple(at(hours(h)) for h in ORIGINS),
        roster=scenario.instruments,
        catalog_source_id="catalog",
        catalog_records=tuple(scenario.records),
        execution_policy=scenario.execution_policy,
        risk_policy=scenario.risk_policy,
        book_scope_id=scope_id,
        valuation_times=tuple(at(hours(h)) for h in VALUATION_HOURS),
        funding_edges=tuple(at(hours(h)) for h in EDGES),
    )


class Fixture:
    """Fixture checkpoints, scaler, bindings and one CPU inference runtime."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.scaler = fixture_scaler()
        self.checkpoint_path = self.directory / "synthetic_lstm.pt"
        self.intervention_path = self.directory / "synthetic_lstm_intervention.pt"
        self.checkpoint_sha256 = write_synthetic_checkpoint(self.checkpoint_path, FIXTURE_SEED)
        self.intervention_sha256 = write_synthetic_checkpoint(
            self.intervention_path, INTERVENTION_SEED
        )
        self.binding = model_binding(self.checkpoint_sha256, self.scaler)
        self.intervention_binding = model_binding(self.intervention_sha256, self.scaler)
        torch.set_num_threads(1)
        self.runtime = TrainingRuntime(seed=0, device="cpu")
        self.model = load_bound_lstm(self.binding, self.checkpoint_path, self.scaler, self.runtime)
        self.intervention_model = load_bound_lstm(
            self.intervention_binding, self.intervention_path, self.scaler, self.runtime
        )

    def scenario(self, filename: str, binding: LSTMModelBinding | None = None, **options):
        return build(self.directory, binding or self.binding, filename=filename, **options)


# ---------------------------------------------------------------------------- reporting
def _digest(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _names(scenario: ModelScenario) -> dict[str, str]:
    return {s: i.instrument_id for s, i in scenario.identity.items()}


def report(result: ModelCapitalRun, scenario: ModelScenario) -> dict:
    return {
        "lineage": list(result.lineage()),
        "account": describe(result.replay, _names(scenario)),
    }


def _before(result: ModelCapitalRun, clock: pd.Timestamp) -> dict:
    """Every identity of the run whose clock precedes ``clock``."""
    replay = result.replay
    return {
        "predictions": [x.prediction_id for x in result.predictions if x.cutoff < clock],
        "tensors": [x.tensor_sha256 for x in result.predictions if x.cutoff < clock],
        "targets": [x.target_id for x in result.targets if x.capital_target.decision_at < clock],
        "sizing": [
            (x.sizing_id, x.account.state_id) for x in replay.sizing if x.target.decision_at < clock
        ],
        "orders": [
            (x.order.target.target_id, x.status.value, None if x.fill is None else x.fill.fill_id)
            for x in replay.execution.orders
            if x.order.attempt_at < clock
        ],
        "states": [x.state_id for x in replay.timeline if x.cutoff < clock],
        "valuations": [x.state_id for x in replay.valuations if x.cutoff < clock],
    }


def checks(fixture: Fixture) -> dict:
    """Run every variant and return the named qualification results."""
    main_s = fixture.scenario("main.sqlite")
    main = run(main_s, fixture.model)
    main_report = report(main, main_s)
    replay = main.replay
    fills = [x for x in replay.execution.orders if x.fill is not None]
    funded = [x for x in replay.reconciled_funding.cashflows if x.amount != 0]

    # Model intervention: another synthetic checkpoint, everything else identical.
    alt_s = fixture.scenario("intervention.sqlite", fixture.intervention_binding)
    alt = run(alt_s, fixture.intervention_model)
    changed = [
        (a, b)
        for a, b in zip(main.targets, alt.targets, strict=True)
        if a.prediction.logit != b.prediction.logit
    ]
    signal_changed = [(a, b) for a, b in changed if a.signal != b.signal]
    weight_changed = [(a, b) for a, b in changed if a.weight != b.weight]

    def fill_path(orders) -> list:
        return [(x.order.target.finalized_at, x.fill.quantity) for x in orders if x.fill]

    main_fills = fill_path(replay.execution.orders)
    alt_fills = fill_path(alt.replay.execution.orders)

    # Capital feedback: a worse first fill price, same model and inputs.
    first = fills[0]
    origin = next(h for h in ORIGINS if at(decision_clock(h)) == first.order.target.submitted_at)
    symbol = next(s for s, i in main_s.identity.items() if i == first.order.target.route.execution)
    feedback_s = fixture.scenario("feedback.sqlite", quote_shift={(origin, symbol): "1.5"})
    feedback = run(feedback_s, fixture.model)
    altered = first.order.attempt_at  # the only changed receipt; later receipt IDs are chained
    later = [
        (a, b)
        for a, b in zip(replay.sizing, feedback.replay.sizing, strict=True)
        if a.target.decision_at > first.order.target.submitted_at
    ]
    sizing_moved = [
        (a, b) for a, b in later if a.admitted_target_quantity != b.admitted_target_quantity
    ]

    # Future perturbation: revisions and evidence received after the perturbation clock.
    perturb = at(hours(PERTURB_AT_HOUR, 30))
    future_s = fixture.scenario("future.sqlite", future=True)
    future = run(future_s, fixture.model)
    earlier_equal = _before(main, perturb) == _before(future, perturb)
    later_prediction_changed = any(
        a.tensor_sha256 != b.tensor_sha256
        for a, b in zip(main.predictions, future.predictions, strict=True)
        if a.cutoff > perturb
    )
    reconciled_changed = any(
        a.funding != b.funding
        for a, b in zip(replay.reconciled, future.replay.reconciled, strict=True)
        if a.timestamp < perturb
    )
    decision_kept = [x.state_id for x in replay.valuations if x.cutoff < perturb] == [
        x.state_id for x in future.replay.valuations if x.cutoff < perturb
    ]

    # Incomplete evidence: the terminal coverage witnesses are never received.
    incomplete_s = fixture.scenario("incomplete.sqlite", drop_terminal_witnesses=True)
    incomplete = run(incomplete_s, fixture.model)
    perf, missing = main.replay.performance, incomplete.replay.performance
    return {
        "main": main,
        "main_scenario": main_s,
        "main_report": main_report,
        "incomplete": incomplete,
        "incomplete_scenario": incomplete_s,
        "alt": alt,
        "feedback": feedback,
        "future": future,
        "results": {
            "actual_inference_count": main.inference_count,
            "distinct_logits": len({x.logit for x in main.predictions}),
            "signals": {s.value: sum(x.signal is s for x in main.targets) for s in Signal},
            "fills": len(fills),
            "partial_fills": sum(x.status.value == "PARTIAL" for x in fills),
            "nonzero_funding_on_actual_positions": len(funded),
            "max_gross": str(perf.max_gross),
            "intervention_changed_predictions": len(changed),
            "intervention_changed_signals": len(signal_changed),
            "intervention_changed_weights": len(weight_changed),
            "intervention_changed_fills": main_fills != alt_fills,
            "feedback_model_outputs_identical": [
                (x.tensor_sha256, float(x.logit).hex()) for x in main.predictions
            ]
            == [(x.tensor_sha256, float(x.logit).hex()) for x in feedback.predictions],
            "feedback_target_weights_identical": [
                (x.symbol, x.signal, x.weight) for x in main.targets
            ]
            == [(x.symbol, x.signal, x.weight) for x in feedback.targets],
            "feedback_earlier_identities_identical": _before(main, altered)
            == _before(feedback, altered),
            "feedback_later_sizing_changed": len(sizing_moved),
            "future_earlier_identities_identical": earlier_equal,
            "future_later_prediction_changed": later_prediction_changed,
            "future_reconciled_changed_before_perturbation": reconciled_changed,
            "future_decision_time_valuations_kept": decision_kept,
            "complete_metrics_reported": perf.sharpe is not None and perf.total_return is not None,
            "incomplete_metrics_withheld": missing.total_return is None
            and missing.sharpe is None
            and missing.cagr is None,
            "incomplete_predictions_identical": [x.prediction_id for x in main.predictions]
            == [x.prediction_id for x in incomplete.predictions],
        },
    }


def demonstrate(directory: Path) -> dict:
    fixture = Fixture(directory)
    out = checks(fixture)
    r = out["results"]
    required = (
        r["fills"] > 0,
        r["nonzero_funding_on_actual_positions"] > 0,
        r["intervention_changed_signals"] > 0,
        r["intervention_changed_fills"],
        r["feedback_model_outputs_identical"],
        r["feedback_target_weights_identical"],
        r["feedback_earlier_identities_identical"],
        r["feedback_later_sizing_changed"] > 0,
        r["future_earlier_identities_identical"],
        r["future_later_prediction_changed"],
        r["future_reconciled_changed_before_perturbation"],
        r["future_decision_time_valuations_kept"],
        r["complete_metrics_reported"],
        r["incomplete_metrics_withheld"],
        r["incomplete_predictions_identical"],
        Fraction(r["max_gross"]) > 0,
        all(r["signals"][s] > 0 for s in ("ENTER", "EXIT", "HOLD")),
    )
    main_report = out["main_report"]
    incomplete_report = report(out["incomplete"], out["incomplete_scenario"])
    logical = {
        "model_binding_id": fixture.binding.binding_id,
        "checkpoint_sha256": fixture.checkpoint_sha256,
        "intervention_checkpoint_sha256": fixture.intervention_sha256,
        "scaler_sha256": fixture.binding.scaler_sha256,
        "policy_id": POLICY.policy_id,
        "results": r,
        "main": main_report,
        "incomplete_performance": incomplete_report["account"]["performance"],
    }
    return {
        "artifact_class": SYNTHETIC_ENGINEERING_FIXTURE,
        "all_required_behaviour": all(required),
        "logical_digest": _digest(logical),
        "runtime": out["main"].runtime_receipt,
        **logical,
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="w9_6a_") as temp:
        result = demonstrate(Path(temp))
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    raise SystemExit(0 if result["all_required_behaviour"] else 1)


if __name__ == "__main__":
    main()
