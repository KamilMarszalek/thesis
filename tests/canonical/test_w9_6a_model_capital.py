import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from math import exp
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from crypto_quant.provenance.receipt_ledger import CaptureLedger
from research.models.lstm_config import LSTMArchConfig
from research.models.lstm_model import LSTMModel
from research.scripts import w9_6a_model_capital_demo as demo
from research.serving.export import ScalerBundle
from research.serving.inference import (
    LoadedLSTM,
    _forward_verified,
    checkpoint_sha256,
    load_bound_lstm,
    predict,
)
from research.serving.model_capital import Signal, decide
from research.serving.pit import prepare_verified_technical_lstm_input

H = 3600


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    return demo.Fixture(tmp_path_factory.mktemp("w9_6a_fixture"))


@pytest.fixture(scope="module")
def sealed(fixture):
    scenario = fixture.scenario("sealed.sqlite")
    return scenario, scenario.seal(demo.hours(72))


@pytest.fixture(scope="module")
def qualification(fixture):
    return demo.checks(fixture)


def _predict(model, scenario, checkpoint, symbol="AAA", origin=0, cutoff=None):
    origin_at = demo.at(demo.hours(origin))
    return predict(
        model,
        ledger=scenario.ledger,
        checkpoint=checkpoint,
        instrument_id=scenario.instruments[symbol].route.signal.instrument_id,
        origin=origin_at,
        cutoff=demo.POLICY.cutoff(origin_at) if cutoff is None else cutoff,
    )


def _verified(fixture, scenario, checkpoint, sequence_length=168):
    origin = demo.at(0)
    return prepare_verified_technical_lstm_input(
        ledger=scenario.ledger,
        checkpoint=checkpoint,
        source_id=demo.SPOT_SOURCE,
        instrument_id=scenario.instruments["AAA"].route.signal.instrument_id,
        history_start=origin - (sequence_length + 167) * pd.Timedelta(hours=1),
        origin=origin,
        cutoff=demo.POLICY.cutoff(origin),
        bundle=fixture.scaler,
        expected_scaler_sha256=fixture.binding.scaler_sha256,
        sequence_length=sequence_length,
    )


def _reload(fixture, binding=None, path=None, scaler=None):
    return load_bound_lstm(
        binding or fixture.binding,
        path or fixture.checkpoint_path,
        scaler or fixture.scaler,
        fixture.runtime,
    )


# ------------------------------------------------------------------ model and input binding
def test_wrong_checkpoint_identity_rejected(fixture):
    with pytest.raises(ValueError, match="Checkpoint identity differs"):
        _reload(fixture, path=fixture.intervention_path)
    with pytest.raises(ValueError, match="Checkpoint identity differs"):
        _reload(fixture, binding=fixture.intervention_binding)


def test_checkpoint_mutation_after_loading_rejected(fixture, sealed):
    scenario, checkpoint = sealed
    model = _reload(fixture)
    with torch.no_grad():
        model._model.fc.bias.add_(5.0)
    with pytest.raises(ValueError, match="Checkpoint identity differs"):
        _predict(model, scenario, checkpoint)


def test_loaded_model_does_not_expose_unchecked_forward_hooks(fixture):
    with pytest.raises(AttributeError):
        fixture.model.model.register_forward_hook(
            lambda _module, _inputs, output: torch.full_like(output, 12.0)
        )


def test_incompatible_architecture_or_width_rejected(fixture, tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        narrow = LSTMModel(20, 32, 2, 0.2, 1)
        wide = LSTMModel(21, 64, 2, 0.2, 1)
    narrow_path, wide_path = tmp_path / "narrow.pt", tmp_path / "wide.pt"
    arch32 = asdict(LSTMArchConfig(hidden_size=32))
    torch.save({"state_dict": narrow.state_dict(), "arch_config": arch32}, narrow_path)
    torch.save(
        {"state_dict": wide.state_dict(), "arch_config": asdict(LSTMArchConfig())}, wide_path
    )
    with pytest.raises(ValueError, match="architecture differs"):
        _reload(fixture, path=narrow_path)
    wide_digest = checkpoint_sha256(LSTMArchConfig(), 21, wide.state_dict())
    with pytest.raises(ValueError, match="input width differs"):
        _reload(
            fixture, binding=replace(fixture.binding, checkpoint_sha256=wide_digest), path=wide_path
        )
    with pytest.raises(ValueError, match="architecture"):
        demo.model_binding(fixture.checkpoint_sha256, fixture.scaler, num_layers=0)
    with pytest.raises(ValueError, match="canonical channels and window"):
        demo.model_binding(fixture.checkpoint_sha256, fixture.scaler, sequence_length=24)
    with pytest.raises(ValueError, match="exact canonical warm-up"):
        demo.model_binding(fixture.checkpoint_sha256, fixture.scaler, history_bars=400)


def test_feature_order_and_scaler_identity_rejected(fixture):
    columns = list(fixture.scaler.feature_cols)
    order = list(reversed(range(len(columns))))
    permuted = ScalerBundle(
        [columns[i] for i in order], fixture.scaler.mean[order], fixture.scaler.scale[order]
    )
    with pytest.raises(ValueError, match="Scaler differs"):
        _reload(fixture, scaler=permuted)
    with pytest.raises(ValueError, match="canonical channels"):
        demo.model_binding(
            fixture.checkpoint_sha256, fixture.scaler, feature_columns=tuple(permuted.feature_cols)
        )
    shifted = ScalerBundle(columns, fixture.scaler.mean + np.float32(1), fixture.scaler.scale)
    with pytest.raises(ValueError, match="Scaler differs"):
        _reload(fixture, scaler=shifted)
    with pytest.raises(ValueError, match="load_bound_lstm"):
        LoadedLSTM(fixture.binding, fixture.model._model, shifted, fixture.runtime)


def test_missing_late_or_corrupted_observations_rejected(fixture, sealed, tmp_path):
    scenario, checkpoint = sealed
    origin = demo.at(0)
    with pytest.raises(ValueError, match="NOT_YET_AVAILABLE"):
        _predict(fixture.model, scenario, checkpoint, cutoff=origin + pd.Timedelta(hours=1))
    gap = fixture.scenario("gap.sqlite", omit_bar=("AAA", -100))
    with pytest.raises(ValueError, match="MISSING"):
        _predict(fixture.model, gap, gap.seal(demo.hours(72)))
    copy = tmp_path / "tampered.sqlite"
    copyfile(scenario.ledger.path, copy)
    with closing(sqlite3.connect(copy)) as db, db:
        db.execute("UPDATE journal SET payload = X'00' WHERE position = 40")
    with pytest.raises(ValueError, match="corrupted ledger"):
        _predict(
            fixture.model,
            SimpleNamespace(
                ledger=CaptureLedger(copy, scenario.ledger.trust), instruments=scenario.instruments
            ),
            checkpoint,
        )


def test_activation_evidence_required(fixture, sealed):
    unactivated = fixture.scenario("unactivated.sqlite", activate=False)
    with pytest.raises(ValueError, match="activation evidence is unavailable"):
        _predict(fixture.model, unactivated, unactivated.seal(demo.hours(72)))
    scenario, checkpoint = sealed
    early = replace(fixture.binding, activation_at=demo.at(-2 * H))
    with pytest.raises(ValueError, match="activation evidence is unavailable"):
        _predict(_reload(fixture, binding=early), scenario, checkpoint)
    other = fixture.scenario("other-activation.sqlite", fixture.intervention_binding)
    with pytest.raises(ValueError, match="does not activate"):
        _predict(fixture.model, other, other.seal(demo.hours(72)))


def test_strict_route_rejects_raw_arrays_shape_and_nonfinite(fixture, sealed):
    scenario, checkpoint = sealed
    with pytest.raises(ValueError, match="raw-array route"):
        _forward_verified(fixture.model, np.zeros((1, 168, 20), np.float32))  # ty: ignore[invalid-argument-type]
    short = _verified(fixture, scenario, checkpoint, 24)
    with pytest.raises(ValueError, match="input contract"):
        _forward_verified(fixture.model, short)
    full = _verified(fixture, scenario, checkpoint)
    tampered = np.frombuffer(full._tensor_bytes, "<f4").copy()
    tampered[7] = np.nan
    object.__setattr__(full, "_tensor_bytes", tampered.tobytes())
    with pytest.raises(ValueError, match="input contract"):
        _forward_verified(fixture.model, full)


def test_prediction_binds_actual_input_and_output(fixture, sealed):
    scenario, checkpoint = sealed
    first = _predict(fixture.model, scenario, checkpoint, origin=0)
    second = _predict(fixture.model, scenario, checkpoint, origin=8)
    assert first.input_binding_id != second.input_binding_id
    assert first.prediction_id != second.prediction_id
    assert first.logit != second.logit
    assert first.probability == 1 / (1 + exp(-first.logit))
    assert first.information_at <= first.cutoff < first.available_at
    assert first.available_at - first.cutoff == pd.Timedelta(seconds=demo.INFERENCE_LATENCY_S)
    assert replace(first, logit=first.logit + 1e-3).prediction_id != first.prediction_id
    assert replace(first, input_binding_id="x").prediction_id != first.prediction_id
    assert first.source_bars == 336 and first.output_semantics == fixture.binding.output_semantics
    verified = _verified(fixture, scenario, checkpoint)
    assert (
        verified.tensor_sha256
        == first.tensor_sha256
        == sha256(verified.batch.tobytes()).hexdigest()
    )
    with torch.inference_mode():
        direct = fixture.model._model(torch.from_numpy(verified.batch.copy()))
    assert float(direct[0]) == first.logit
    # The intervention checkpoint is a different network on the same verified tensor, and this
    # ledger's activation receipt does not activate it.
    assert _forward_verified(fixture.intervention_model, verified) != first.logit
    with pytest.raises(ValueError, match="does not activate"):
        _predict(fixture.intervention_model, scenario, checkpoint, origin=0)


# ----------------------------------------------------------------------- policy and targets
def test_output_interpretation_and_target_dependence(fixture, sealed):
    scenario, checkpoint = sealed
    p = _predict(fixture.model, scenario, checkpoint, origin=24)
    policy, binding = demo.POLICY, scenario.instruments["AAA"]
    assert policy.signal(policy.p_hi) is Signal.ENTER and policy.signal(policy.p_lo) is Signal.EXIT
    assert policy.signal(0.5) is Signal.HOLD
    enter = decide(policy, "AAA", binding, replace(p, probability=0.6), None)
    hold = decide(
        policy,
        "AAA",
        binding,
        replace(p, probability=0.5, available_at=p.available_at + pd.Timedelta(hours=1)),
        enter,
    )
    exit_ = decide(
        policy,
        "AAA",
        binding,
        replace(p, probability=0.4, available_at=p.available_at + pd.Timedelta(hours=2)),
        hold,
    )
    assert (enter.weight, hold.weight, exit_.weight) == (Fraction(2, 5), Fraction(2, 5), 0)
    assert hold.previous_target_id == enter.target_id and hold.signal is Signal.HOLD
    flat_hold = decide(policy, "AAA", binding, replace(p, probability=0.5), None)
    assert flat_hold.weight == 0 and not flat_hold.long
    assert enter.target_id != flat_hold.target_id
    target = enter.capital_target
    assert target.source_target_id == enter.target_id
    assert target.finalized_at == target.decision_at == p.available_at
    with pytest.raises(ValueError, match="mapped signal instrument"):
        decide(policy, "BBB", scenario.instruments["BBB"], p, None)
    with pytest.raises(ValueError, match="previous decision"):
        decide(policy, "AAA", binding, p, hold)


# ------------------------------------------------------------------- integrated qualification
def test_actual_model_drives_capital_path(qualification):
    run = qualification["main"]
    results = qualification["results"]
    assert run.inference_count == len(demo.ORIGINS) * len(demo.SYMBOLS) == 18
    assert results["distinct_logits"] == 18
    assert all(results["signals"][s] > 0 for s in ("ENTER", "EXIT", "HOLD"))
    assert results["fills"] > 0 and results["partial_fills"] >= 1
    assert Fraction(results["max_gross"]) > 0
    by_id = {x.target_id: x for x in run.targets}
    for row in run.replay.sizing:
        target = by_id[row.target.source_target_id]
        assert row.target.weight == target.weight
        assert target.weight == (demo.POLICY.long_weight if target.long else 0)
        assert row.classification is not None
        assert row.classification.signal.record.identity.market_class.value == "SPOT"
        assert row.classification.execution.record.identity.market_class.value == "LINEAR_PERPETUAL"


def test_causal_clock_order_and_fill_eligibility(qualification):
    for row in qualification["main"].lineage():
        assert row["information_at"] <= row["cutoff"] < row["prediction_available_at"]
        assert row["prediction_available_at"] <= row["decision_at"]
        if row["order_attempt_at"] is not None:
            assert row["decision_at"] < row["order_attempt_at"]
        if row["fill_id"] is not None:
            assert row["fill_executed_at"] >= row["order_attempt_at"]


def test_inventory_changes_only_from_actual_fills(qualification):
    replay = qualification["main"].replay
    fills = {x.fill.fill_id: x.fill for x in replay.execution.orders if x.fill is not None}
    position = defaultdict(lambda: Fraction(0))
    for change in replay.execution.history.changes:
        fill = fills.pop(change.fill.fill_id)
        side = 1 if fill.admission.order.side.value == "BUY" else -1
        assert Fraction(change.signed_filled_quantity) == side * Fraction(fill.quantity)
        key = change.fill.execution_classification.execution.record.identity
        assert Fraction(change.pre_quantity) == position[key]
        position[key] += Fraction(change.signed_filled_quantity)
        assert Fraction(change.post_quantity) == position[key]
    assert not fills


def test_funding_ownership_and_no_double_counting(qualification):
    replay = qualification["main"].replay
    changes = replay.execution.history.changes
    events = [x.event.event_id for x in replay.reconciled_funding.cashflows]
    assert len(events) == len(set(events))
    total = Fraction(0)
    for flow in replay.reconciled_funding.cashflows:
        owned = sum(
            Fraction(c.signed_filled_quantity)
            for c in changes
            if c.fill.execution_classification.execution.record.identity.instrument_id
            == flow.event.instrument_id
            and c.fill.executed_at < flow.event.settlement_at
        )
        assert Fraction(flow.ownership.quantity) == owned
        rate = Fraction(repr(flow.event.rate))
        price = Fraction(repr(flow.event.settlement_price))
        assert flow.amount == -owned * price * rate
        total += flow.amount
    final = replay.reconciled[-1]
    fees = sum(Fraction(x.fill.fee) for x in replay.execution.orders if x.fill is not None)
    assert final.fees == fees == replay.performance.fees
    assert final.funding == total
    assert final.wallet == 10000 + final.realized_pnl - fees + total
    assert any(flow.amount != 0 for flow in replay.reconciled_funding.cashflows)


def test_model_intervention_propagates(qualification):
    r = qualification["results"]
    assert r["intervention_changed_predictions"] == 18
    assert r["intervention_changed_signals"] > 0 and r["intervention_changed_weights"] > 0
    assert r["intervention_changed_fills"]


def test_capital_state_feeds_later_sizing_only(qualification):
    r = qualification["results"]
    assert r["feedback_model_outputs_identical"] and r["feedback_target_weights_identical"]
    assert r["feedback_earlier_identities_identical"]
    assert r["feedback_later_sizing_changed"] > 0


def test_future_perturbation_preserves_earlier_pipeline(qualification):
    r = qualification["results"]
    assert r["future_earlier_identities_identical"]
    assert r["future_later_prediction_changed"]
    assert r["future_reconciled_changed_before_perturbation"]
    assert r["future_decision_time_valuations_kept"]


def test_incomplete_evidence_withholds_metrics(qualification):
    r = qualification["results"]
    assert r["complete_metrics_reported"] and r["incomplete_metrics_withheld"]
    assert r["incomplete_predictions_identical"]
    missing = qualification["incomplete"].replay
    assert missing.performance.complete_funding is None
    assert "UNKNOWN_EXPOSED_FUNDING" in missing.reconciled[-1].flags
    assert missing.reconciled[-1].equity is None


def test_shared_capital_and_margin_limits(fixture):
    scenario = fixture.scenario("tight.sqlite", scenario_options={"gross": "0.5", "net": "0.5"})
    run = demo.run(scenario, fixture.model)
    reasons = [row.reason for row in run.replay.sizing]
    assert any(
        reason.startswith(("risk_at_sizing", "insufficient_reservable_margin"))
        for reason in reasons
    )
    for state in run.replay.timeline:
        if state.equity is not None and state.gross is not None:
            assert state.gross <= Fraction(1, 2) * state.equity + 1
