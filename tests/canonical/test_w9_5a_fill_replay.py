import sqlite3
from contextlib import closing
from decimal import Decimal, localcontext
from typing import cast

import pytest

from crypto_quant.accounting.funding.verified_funding import canonical_verified_funding
from crypto_quant.execution.book_replay import VerifiedBookReplay
from crypto_quant.execution.executable_market import ExecutionTerms
from crypto_quant.execution.fill_replay import OrderStatus, Side, replay_actual_fills
from crypto_quant.execution.instruments import InstrumentCatalog
from crypto_quant.provenance.observations import MeasurementKind
from crypto_quant.provenance.receipt_ledger import CaptureLedger, LedgerIntegrityError
from research.scripts.w9_5a_execution_demo import D, Scenario, at, demonstrate


def test_offline_demo_matches_independent_oracle(tmp_path):
    report = demonstrate(tmp_path / "demo.sqlite")
    assert report["matched_independent_oracle"]
    assert report["same_result_from_reordered_targets"]


def test_latency_freshness_and_availability(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(4, 4)  # Before two-second latency from submission at t=3.
    scenario.quote(6, 8)  # Newer, but only received after the attempt at t=7.
    order = scenario.target("buy", 3, "2")
    result = scenario.run([order], through=9)
    assert result.orders[0].status is OrderStatus.UNAVAILABLE
    assert result.fills == ()


def test_exact_eligibility_and_exact_attempt_cutoff(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 7)
    result = scenario.run([scenario.target("buy", 3, "2")], through=7)
    (fill,) = result.fills
    assert fill.quote.observation.key.event_at == at(5)
    assert fill.quote.observation.strictly_available_at == fill.executed_at == at(7)
    assert fill.admission.order.side is Side.BUY
    assert (fill.quantity, fill.price, fill.fee) == (D("2"), D("103"), D("0.206"))


def test_future_revision_cannot_change_sealed_execution(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 6)
    buy = scenario.target("buy", 3, "2")
    first_pin = scenario.seal(7)
    first = scenario.run([buy], through=7, checkpoint=first_pin)
    scenario.quote(5, 8, ask="104", seq=1)
    scenario.quote(9, 9, ask="110")
    second = scenario.run([buy], through=9)
    assert second.orders == first.orders
    assert second.history.changes == first.history.changes
    assert second.history.position_before(scenario.instrument, at(7)).quantity == D(0)
    assert second.history.position_before(scenario.instrument, at(8)).quantity == D(2)


@pytest.mark.parametrize(
    "bid,ask,reason",
    [
        ("102", "101", "invalid_quote"),
        ("0", "101", "invalid_quote"),
        ("NaN", "101", "invalid_quote"),
        ("99", "101.5", "off_tick_quote"),
    ],
)
def test_invalid_latest_observation_cannot_fall_back(tmp_path, bid, ask, reason):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    scenario.quote(6, 6, bid=bid, ask=ask, raw=True)
    result = scenario.run([scenario.target("buy", 3, "2")], through=7)
    assert result.orders[0].status is OrderStatus.UNAVAILABLE
    assert result.orders[0].reason == reason
    assert result.fills == ()


def test_mark_price_only_and_zero_liquidity(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.mark(5)
    scenario.quote(15, 15, ask_size="0")
    result = scenario.run([scenario.target("mark", 3, "2"), scenario.target("zero", 13, "2")])
    assert [r.status for r in result.orders] == [OrderStatus.UNAVAILABLE, OrderStatus.CANCELED]
    assert [r.reason for r in result.orders] == ["invalid_quote", "no_executable_quantity"]
    assert result.fills == ()
    assert result.history.changes == ()


def test_rounding_and_minimum_notional(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5, ask_size="1.39")
    scenario.quote(15, 15)
    result = scenario.run(
        [scenario.target("rounded", 3, "9.99"), scenario.target("small", 13, "1.35")]
    )
    first, second = result.orders
    assert first.admission.admitted_quantity == D("9")
    assert first.fill.quantity == D("1.25")
    assert first.residual_quantity == D("8.74")
    assert second.status is OrderStatus.REJECTED
    assert result.history.position_before(scenario.instrument, at(19)).quantity == D("1.25")


def test_pending_order_is_superseded_and_consumed_quote_cannot_be_reused(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(7, 7, ask_size="1")
    scenario.quote(7, 10, ask_size="90", seq=1)
    result = scenario.run(
        [
            scenario.target("superseded", 3, "9"),
            scenario.target("partial", 5, "4"),
            scenario.target("too-late", 10, "4"),
        ]
    )
    assert [r.status for r in result.orders] == [
        OrderStatus.CANCELED,
        OrderStatus.PARTIAL,
        OrderStatus.UNAVAILABLE,
    ]
    assert result.orders[0].reason == "superseded"
    assert result.fills[0].quantity == D(1)
    assert len(result.fills) == 1


def test_submitted_target_requires_finalization_and_no_ambiguous_targets(tmp_path):
    scenario = Scenario(tmp_path)
    with pytest.raises(ValueError, match="finalization"):
        scenario.target("early", 3, "2", finalized=4)
    with pytest.raises(ValueError, match="conflicting"):
        scenario.run([scenario.target("one", 3, "2"), scenario.target("two", 3, "3")])


def test_strict_boundary_requires_authenticated_capture_ledger(tmp_path):
    scenario = Scenario(tmp_path)
    pin = scenario.seal(20)
    with pytest.raises(ValueError, match="CaptureLedger"):
        replay_actual_fills(
            cast(CaptureLedger, scenario.ledger.open_snapshot(pin)),
            pin,
            catalog_source_id="catalog",
            catalog_records=scenario.records,
            targets=(),
            policy=scenario.policy,
            book_scope_id="book",
            start_at=at(0),
            through=at(20),
        )


def test_rounded_values_are_context_independent(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5, ask_size="1.39")
    order = scenario.target("rounded", 3, "3.97")
    pin = scenario.seal(20)
    normal = scenario.run([order], checkpoint=pin)
    with localcontext(prec=3):
        assert scenario.run([order], checkpoint=pin) == normal
    assert normal.fills[0].notional == Decimal("128.75")


def test_stale_quote_within_eligibility_is_unavailable(tmp_path):
    scenario = Scenario(tmp_path, maximum_quote_age_ns=1_000_000_000)
    scenario.quote(5, 5)
    result = scenario.run([scenario.target("stale", 3, "2")], through=7)
    assert result.orders[0].reason == "no_fresh_executable_quote"


def test_receipt_tamper_aborts_replay_before_filling(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    pin = scenario.seal(7)
    with closing(sqlite3.connect(scenario.ledger.path)) as db, db:
        db.execute(
            "UPDATE journal SET tag=zeroblob(length(tag)) WHERE position = ?",
            (pin.position - 1,),
        )
    with pytest.raises(LedgerIntegrityError, match="corrupted"):
        scenario.run([scenario.target("tampered", 3, "2")], through=7, checkpoint=pin)


def test_term_revision_at_processing_cannot_override_order_constraints(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    scenario.terms(7, seq=1, tick="0.5")
    result = scenario.run([scenario.target("changed-rules", 3, "2")], through=7)
    (order,) = result.orders
    assert order.status is OrderStatus.UNAVAILABLE
    assert order.reason == "instrument_or_constraints_unavailable"
    assert order.admission.terms.tick_size == D(1)
    assert result.history.changes == ()


def test_authenticated_completed_bar_cannot_enter_quote_route(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.capture(
        "bbo",
        scenario.instrument.instrument_id,
        5,
        7,
        ("BAR_CLOSE",),
        measurement=MeasurementKind.COMPLETED_PERIOD,
        period_start=at(4),
        period_end=at(6),
        numeric_fields={"high": 105.0, "low": 95.0, "volume": 1000.0},
    )
    result = scenario.run([scenario.target("bar", 3, "2")], through=7)
    assert result.orders[0].reason == "invalid_quote"
    assert result.fills == ()


def test_reduction_close_and_single_fee_debit_reconciliation(tmp_path):
    scenario = Scenario(tmp_path)
    for clock in (5, 15, 25):
        scenario.quote(clock, clock)
    result = scenario.run(
        [
            scenario.target("open", 3, "3"),
            scenario.target("reduce", 13, "1"),
            scenario.target("close", 23, "0"),
        ],
        through=28,
    )
    assert [
        (c.pre_quantity, c.signed_filled_quantity, c.post_quantity) for c in result.history.changes
    ] == [
        (D(0), D(3), D(3)),
        (D(3), D(-2), D(1)),
        (D(1), D(-1), D(0)),
    ]
    assert [f.price for f in result.fills] == [D(103), D(98), D(98)]
    assert [f.fee for f in result.fills] == [D(".309"), D(".196"), D(".098")]
    actual_price_pnl = D(3) * (D(98) - D(103))
    fees = sum(f.fee for f in result.fills)
    diagnostic_shortfall = sum(f.execution_shortfall for f in result.fills)
    assert diagnostic_shortfall == D(15)
    assert actual_price_pnl - fees == D("-15.603")
    assert result.history.position_before(scenario.instrument, at(27)).quantity == D(1)
    assert result.history.position_before(scenario.instrument, at(28)).quantity == D(0)


def test_sell_price_rounded_to_zero_is_rejected(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5, bid="1", ask="2", bid_size="50")
    scenario.terms(5, seq=1, maximum_quantity="100", minimum_notional="1")
    # Use only the effective revision known at submission of a new order.
    scenario.quote(15, 15, bid="1", ask="2", bid_size="50")
    result = scenario.run([scenario.target("tiny-price", 13, "-50")])
    assert result.orders[0].reason == "invalid_modeled_price"
    assert result.fills == ()


def test_unexecutable_partial_below_minimum_is_canceled(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5, bid="5", ask="6", ask_size="1")
    result = scenario.run([scenario.target("partial", 3, "8")], through=7)
    (order,) = result.orders
    assert order.status is OrderStatus.CANCELED
    assert order.reason == "partial_below_minimum_notional"
    assert order.unfilled_admitted_quantity == order.residual_quantity == D(8)
    assert result.fills == ()


def test_full_order_below_minimum_at_modeled_sell_price_is_rejected(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.terms(0, seq=1, minimum_notional="98.5")
    scenario.quote(5, 5)
    result = scenario.run([scenario.target("full-but-below-minimum", 3, "-1")], through=7)
    (order,) = result.orders
    assert order.status is OrderStatus.REJECTED
    assert order.reason == "below_minimum_at_modeled_price"
    assert result.fills == ()


def test_rounding_residual_distinct_from_unfilled_admitted_quantity(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    result = scenario.run([scenario.target("max", 3, "10.12")], through=7)
    (order,) = result.orders
    assert order.reason == "admitted_quantity_executed_target_residual"
    assert order.residual_quantity == D("1.12")
    assert order.unfilled_admitted_quantity == D(0)
    assert order.fill.quantity == D(9)


def test_book_cannot_enter_legacy_funding_boundary(tmp_path):
    scenario = Scenario(tmp_path)
    pin = scenario.seal(20)
    actual = scenario.run([scenario.target("unfilled", 3, "2")], checkpoint=pin)
    catalog = InstrumentCatalog(scenario.ledger.open_snapshot(pin), "catalog", scenario.records)
    assert not isinstance(actual, VerifiedBookReplay)
    with pytest.raises(ValueError, match="verified C13"):
        canonical_verified_funding(
            cast(VerifiedBookReplay, actual),
            catalog=catalog,
            retrieval_scope="invented",
            cutoff=at(20),
            expected_book_sha256="a" * 64,
        )


def test_constraint_decoder_handles_largest_supported_step_quotient(tmp_path):
    scenario = Scenario(tmp_path)
    limit = "999999999999999999.999999999999"
    version = scenario.terms(0, seq=1, step="0.000000000001", maximum_quantity=limit)
    snapshot = scenario.ledger.open_snapshot(scenario.seal(0))
    with localcontext(prec=3):
        terms = ExecutionTerms.from_receipt(snapshot, version, scenario.metadata)
    assert terms.maximum_quantity == D(limit)


def test_flat_position_identity_is_namespaced_to_logical_capture_ledger(tmp_path):
    first = Scenario(tmp_path, filename="first.sqlite", ledger_id="first")
    second = Scenario(tmp_path, filename="second.sqlite", ledger_id="second")
    a = first.run([first.target("unfilled", 3, "1")])
    b = second.run([second.target("unfilled", 3, "1")])
    one = a.history.position_before(first.instrument, at(8))
    two = b.history.position_before(second.instrument, at(8))
    assert one.quantity == two.quantity == D(0)
    assert a.history.book_id != b.history.book_id
    assert one.position_id != two.position_id
