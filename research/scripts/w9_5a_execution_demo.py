"""Offline W9.5A exercise. Every market, account and timestamp in this file is invented."""

import json
import tempfile
from decimal import Decimal
from pathlib import Path

import pandas as pd

from crypto_quant.execution.executable_market import QUOTE_SCHEMA, TERMS_SCHEMA, decimal_text
from crypto_quant.execution.fill_replay import (
    ExecutionPolicy,
    TargetPositionIntent,
    replay_actual_fills,
)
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
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    observation_payload,
)

D = Decimal
_BASE = pd.Timestamp("2031-01-01T00:00:00Z")
_SECOND = 1_000_000_000


def at(seconds):
    return _BASE + pd.Timedelta(seconds, unit="s")


def _body(schema, **fields):
    fields.update(price_unit="QUOTE_PER_BASE", quantity_unit="BASE_ASSET")
    return (schema, *sorted(f"{name}={value}" for name, value in fields.items()))


class Scenario:
    """Test fixture with local controlled receipt clocks and an explicit synthetic route."""

    def __init__(
        self, directory, *, filename="ledger.sqlite", ledger_id="synthetic-ledger", **policy_options
    ):
        self.ledger = CaptureLedger(
            directory / filename, CaptureTrust(ledger_id, "controlled-clock", b"x" * 32)
        )
        self.instrument = InstrumentIdentity(
            "invented", MarketClass.LINEAR_PERPETUAL, "AX", "first-listing"
        )
        self.route = InstrumentRoute(self.instrument, self.instrument)
        metadata = InstrumentMetadata(
            self.instrument,
            "native-ax-perp",
            "A",
            "X",
            "X",
            "X",
            1.0,
            QuantityUnit.BASE_ASSET,
            Payoff.LINEAR,
            at(-2),
            at(40),
            at(-2),
            at(40),
            "bbo",
            "funding",
            "a" * 64,
        )
        mapping = InstrumentMapping(
            metadata.scope_id,
            metadata.scope_id,
            metadata.record_id,
            metadata.record_id,
            at(-2),
            at(40),
            "b" * 64,
        )
        self.records = metadata, mapping
        self.metadata = metadata
        defaults = dict(
            specification_source_id="contract-rules",
            settlement_asset="X",
            latency_ns=2 * _SECOND,
            quote_wait_ns=2 * _SECOND,
            maximum_quote_age_ns=2 * _SECOND,
            adverse_slippage_bps=D(100),
            synthetic_fee_bps=D(10),
            fee_assumption_id="invented-fee",
        )
        self.policy = ExecutionPolicy(**(defaults | policy_options))
        for row in self.records:
            self.capture("catalog", row.scope_id, -2, -1, (row.record_id,))
        self.terms(-1)

    def capture(
        self,
        source,
        scope,
        event,
        available,
        body,
        *,
        seq=0,
        measurement=MeasurementKind.POINT,
        **timing,
    ):
        payload = observation_payload(
            ObservationKey(source, scope, at(event)),
            f"revision-{seq}",
            seq,
            body,
            measurement,
            **timing,
        )
        (version,) = self.ledger.capture([Delivery(payload, at(available), at(available))])
        return version

    def terms(self, available, *, seq=0, **overrides):
        fields = dict(
            metadata=self.metadata.record_id,
            tick="1",
            step="0.25",
            minimum_quantity="0.25",
            minimum_notional="25",
            maximum_quantity="9",
        )
        return self.capture(
            "contract-rules",
            self.instrument.instrument_id,
            -2,
            available,
            _body(TERMS_SCHEMA, **(fields | overrides)),
            seq=seq,
        )

    def quote(
        self, event, available, *, bid="99", ask="101", bid_size="9", ask_size="9", seq=0, raw=False
    ):
        if not raw:
            bid, ask, bid_size, ask_size = map(
                lambda value: decimal_text(D(value)), (bid, ask, bid_size, ask_size)
            )
        return self.capture(
            "bbo",
            self.instrument.instrument_id,
            event,
            available,
            _body(QUOTE_SCHEMA, bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size),
            seq=seq,
        )

    def mark(self, when):
        return self.capture("bbo", self.instrument.instrument_id, when, when, 100.0)

    def target(self, name, seconds, quantity, *, finalized=None, forced=False):
        return TargetPositionIntent(
            name,
            self.route,
            at(seconds if finalized is None else finalized),
            at(seconds),
            D(quantity),
            forced,
        )

    def seal(self, through):
        return self.ledger.seal(at(through))

    def run(self, targets, *, through=20, checkpoint=None):
        pin = self.seal(through) if checkpoint is None else checkpoint
        return replay_actual_fills(
            self.ledger,
            pin,
            catalog_source_id="catalog",
            catalog_records=self.records,
            targets=targets,
            policy=self.policy,
            book_scope_id="synthetic-actual-book",
            start_at=at(0),
            through=at(through),
        )


def _oracle():
    """Manual independent path and exact cash-cost arithmetic from the invented inputs."""
    # Requested amount, filled amount, signed inventory after, displayed touch, modeled price.
    rows = [
        ("2", "2", "2", "101", "103"),
        ("3", "1.25", "3.25", "101", "103"),
        ("1.75", "0", "3.25", None, None),
        ("4.25", "4.25", "-1", "99", "98"),
        ("1", "0", "-1", None, None),
    ]
    result = []
    for request, executed, position, touch, price in rows:
        quantity = D(executed)
        notional = D(0) if price is None else D(price) * quantity
        spread = D(0) if touch is None else abs(D(touch) - D(100)) * quantity
        extra = D(0) if price is None or touch is None else abs(D(price) - D(touch)) * quantity
        result.append(
            {
                "requested": D(request),
                "filled": quantity,
                "residual": D(request) - quantity,
                "position": D(position),
                "price": None if price is None else D(price),
                "notional": notional,
                "fee": notional * D("0.001"),
                "spread": spread,
                "slippage": extra,
                "shortfall": spread + extra,
            }
        )
    return result


def _row(order, position):
    fill = order.fill
    return {
        "requested": order.order.requested_quantity,
        "filled": D(0) if fill is None else fill.quantity,
        "residual": order.residual_quantity,
        "position": position,
        "price": None if fill is None else fill.price,
        "notional": D(0) if fill is None else fill.notional,
        "fee": D(0) if fill is None else fill.fee,
        "spread": D(0) if fill is None else fill.spread_cost,
        "slippage": D(0) if fill is None else fill.additional_slippage_cost,
        "shortfall": D(0) if fill is None else fill.execution_shortfall,
    }


def _observation(version):
    if version is None:
        return None
    return {
        "source": version.key.source_id,
        "event_at": version.key.event_at,
        "received_at": version.received_at,
        "ingested_at": version.ingested_at,
        "available_at": version.strictly_available_at,
        "binding_id": version.binding_id,
        "receipt_sha256": version.availability.evidence_sha256,
    }


def demonstrate(path: Path) -> dict:
    scenario = Scenario(path.parent, filename=path.name)
    scenario.quote(5, 6)
    scenario.quote(15, 16, ask_size="1.25")
    scenario.quote(25, 26, ask_size="0")
    scenario.quote(35, 36, bid_size="6")
    targets = (
        scenario.target("open", 3, "2"),
        scenario.target("increase", 13, "5"),
        scenario.target("zero-liquidity", 23, "5"),
        scenario.target("reverse", 33, "-1"),
        scenario.target("forced-exit", 39, "0", forced=True),
    )
    pin = scenario.seal(44)
    replay = scenario.run(targets, through=44, checkpoint=pin)
    reordered = scenario.run(reversed(targets), through=44, checkpoint=pin)
    if replay != reordered:
        raise AssertionError("Reordered target rows changed execution")
    expected = _oracle()
    expected_statuses = ["FILLED", "PARTIAL", "CANCELED", "FILLED", "UNAVAILABLE"]
    expected_funding = {
        7: D(0),
        8: D(2),
        17: D(2),
        18: D("3.25"),
        37: D("3.25"),
        38: D(-1),
        44: D(-1),
    }
    ownership = {
        t: replay.history.position_before(scenario.instrument, at(t)) for t in expected_funding
    }
    if {t: view.quantity for t, view in ownership.items()} != expected_funding:
        raise AssertionError("Position before off-grid funding does not match independent oracle")

    actual, trace = [], []
    position = D(0)
    for order in replay.orders:
        fill = order.fill
        if fill is not None:
            position = next(
                change.post_quantity
                for change in replay.history.changes
                if change.fill.fill_id == fill.fill_id
            )
        actual.append(_row(order, position))
        admission = order.admission
        trace.append(
            {
                "source_target": order.order.target.source_target_id,
                "target_id": order.order.target.target_id,
                "order_id": order.order.order_id,
                "result_id": order.result_id,
                "status": order.status,
                "reason": order.reason,
                "side": order.order.side,
                "finalized_at": order.order.target.finalized_at,
                "submitted_at": order.order.target.submitted_at,
                "eligible_at": order.order.earliest_execution_at,
                "attempt_at": order.order.attempt_at,
                "completed_at": order.completed_at,
                "admission_id": None if admission is None else admission.admission_id,
                "admitted_quantity": None if admission is None else admission.admitted_quantity,
                "rounded_quantity": None if admission is None else admission.rounded_quantity,
                "unfilled_admitted_quantity": order.unfilled_admitted_quantity,
                "execution_metadata": None
                if admission is None
                else admission.terms.instrument_metadata_id,
                "execution_constraints": None
                if admission is None
                else _observation(admission.terms.observation),
                "market_observation": _observation(order.market_observation),
                "fill_id": None if fill is None else fill.fill_id,
                "market": None
                if fill is None
                else {
                    "bid": fill.quote.bid,
                    "ask": fill.quote.ask,
                    "bid_size": fill.quote.bid_size,
                    "ask_size": fill.quote.ask_size,
                    "reference_midpoint": fill.reference_midpoint,
                    "executed_at": fill.executed_at,
                },
            }
        )
    if actual != expected or [row["status"] for row in trace] != expected_statuses:
        raise AssertionError(
            f"Fill economics or terminal states did not match independent oracle: {actual}"
        )
    return {
        "matched_independent_oracle": True,
        "same_result_from_reordered_targets": True,
        "book_id": replay.history.book_id,
        "instrument_id": scenario.instrument.instrument_id,
        "lifecycle": scenario.instrument.lifecycle_id,
        "policy_id": scenario.policy.policy_id,
        "ledger_checkpoint_sha256": pin.head_sha256,
        "orders": trace,
        "expected": expected,
        "actual": actual,
        "position_changes": [
            {
                "fill_id": change.fill.fill_id,
                "pre": change.pre_quantity,
                "delta": change.signed_filled_quantity,
                "post": change.post_quantity,
                "pre_position_id": change.pre_position_id,
                "post_position_id": change.post_position_id,
            }
            for change in replay.history.changes
        ],
        "expected_pre_settlement_quantity": expected_funding,
        "actual_pre_settlement_ownership": {
            t: {
                "timestamp": view.settlement_at,
                "quantity": view.quantity,
                "position_id": view.position_id,
            }
            for t, view in ownership.items()
        },
        "fee_total": sum((row["fee"] for row in actual), D(0)),
        "turnover_notional": sum((row["notional"] for row in actual), D(0)),
        "execution_shortfall_at_quote_midpoints": sum((row["shortfall"] for row in actual), D(0)),
    }


def main():
    with tempfile.TemporaryDirectory() as temp:
        result = demonstrate(Path(temp) / "ledger.sqlite")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
