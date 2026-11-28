"""Synthetic W9.5B coordinated sizing, execution, funding and account-accounting tests."""

from decimal import Decimal as D
from fractions import Fraction as F
from typing import cast

import pytest

from crypto_quant.accounting.capital_account import (
    AccountInstrument,
    Lot,
    MarkEvidence,
    RiskPolicy,
    limit_breaches,
)
from crypto_quant.accounting.funding.actual_funding import FundingView
from crypto_quant.accounting.funding.verified_funding import CoverageState, FundingScope
from crypto_quant.execution.book_replay import desired_stream_sha256
from crypto_quant.execution.capital_replay import (
    CapitalTarget,
    _Capital,
    targets_from_c12,
)
from crypto_quant.execution.fill_replay import OrderStatus
from crypto_quant.execution.instruments import InstrumentRoute
from research.scripts.w9_5b_capital_demo import CapitalScenario, at, c12_rows, demonstrate


def make(tmp_path, name="account", *, ledger_id=None, **options):
    defaults = dict(slippage_bps="0", fee_bps="0", mark_age=1000)
    return CapitalScenario(
        tmp_path, filename=f"{name}.sqlite", ledger_id=ledger_id or name, **(defaults | options)
    )


def target(symbol, clock, weight, *, label=None, forced=False):
    return CapitalTarget(
        label or f"{symbol}-{clock}", symbol, at(clock - 1), at(clock), F(weight), forced
    )


def absence(scenario, *edges, symbols=("AAA", "BBB")):
    left = 0
    for edge in edges:
        for symbol in symbols:
            scenario.witness(symbol, left, edge)
        left = edge


def sized(replay, symbol, clock):
    return next(
        x for x in replay.sizing if x.target.symbol == symbol and x.target.decision_at == at(clock)
    )


def order(replay, decision):
    return next(
        (
            x
            for x in replay.execution.orders
            if x.order.target.source_target_id == decision.sizing_id
        ),
        None,
    )


def state_at(replay, clock):
    return [x for x in replay.timeline if x.cutoff <= at(clock)][-1]


def reconciled(replay, clock):
    return next(x for x in replay.reconciled if x.timestamp == at(clock))


# ------------------------------------------------------------------------------ lot basis
def test_exact_weighted_average_reduction_and_reversal():
    lot, realized = Lot.flat().trade(F(2), F(100))
    assert lot == Lot(F(2), F(100))
    assert realized == 0
    lot, realized = lot.trade(F(1), F(110))
    assert lot == Lot(F(3), F(310, 3))
    assert realized == 0
    lot, realized = lot.trade(F(-1), F(120))
    assert lot == Lot(F(2), F(310, 3))
    assert realized == F(50, 3)
    lot, realized = lot.trade(F(-3), F(90))
    assert lot == Lot(F(-1), F(90))
    assert realized == F(-80, 3)
    lot, realized = lot.trade(F(1), F(80))
    assert lot == Lot.flat()
    assert realized == 10


@pytest.mark.parametrize(
    "opening,closing,price,expected",
    [
        (F(2), F(-2), F(110), F(20)),
        (F(2), F(-2), F(90), F(-20)),
        (F(-2), F(2), F(90), F(20)),
        (F(-2), F(2), F(110), F(-20)),
    ],
)
def test_long_and_short_realized_pnl_signs(opening, closing, price, expected):
    lot, _ = Lot.flat().trade(opening, F(100))
    assert lot.unrealized(price) == expected
    flat, realized = lot.trade(closing, price)
    assert (flat, realized) == (Lot.flat(), expected)


# ------------------------------------------------------------------- cash and fee conservation
def test_open_debits_fee_once_not_notional_and_shortfall_only_through_price(tmp_path):
    s = make(tmp_path, slippage_bps="50", fee_bps="10")
    s.mark("AAA", 0, 100)
    s.quote("AAA", 12, bid="99", ask="100")
    absence(s, 100)
    replay = s.run([target("AAA", 10, "0.3")], (0, 50, 100), (100,))

    fill = replay.execution.fills[0]
    assert (fill.quantity, fill.price, fill.fee) == (D("30.000"), D("100.50"), D("3.015000"))
    assert (fill.spread_cost, fill.additional_slippage_cost, fill.execution_shortfall) == (
        D("15.0000"),
        D("15.0000"),
        D("30.0000"),
    )
    after = state_at(replay, 50)
    # Collateral pays only the fee: the 3015 notional is exposure, not cash spent.
    assert after.wallet == 10000 - F("3.015")
    # The adverse price already sits in the entry basis; shortfall is never debited again.
    assert after.equity == 10000 - F("3.015") + 30 * (100 - F("100.5"))
    assert after.gross == 3000 and after.used_margin == 3000 * F("0.4")
    assert replay.performance.fees == F("3.015")
    assert reconciled(replay, 100).equity == after.equity


def test_replay_realizes_long_gain_reverses_to_short_at_execution_price_and_closes(tmp_path):
    s = make(tmp_path)
    for clock, price in ((0, 100), (20, 110), (40, 90)):
        s.mark("AAA", clock, price)
    s.quote("AAA", 12, bid="99.9", ask="100")
    s.quote("AAA", 32, bid="110", ask="110.1")
    s.quote("AAA", 52, bid="90", ask="90.1")
    absence(s, 100)
    replay = s.run(
        [target("AAA", 10, "0.5"), target("AAA", 30, "-0.25"), target("AAA", 50, "0")],
        (0, 20, 40, 60, 100),
        (100,),
    )

    assert [x.quantity for x in replay.execution.fills] == [D("50.000"), D("73.863"), D("23.863")]
    assert sized(replay, "AAA", 30).account.equity == 10500
    short = reconciled(replay, 40)
    assert short.realized_pnl == 500
    assert short.open_quantities == ((s.identity["AAA"].instrument_id, F("-23.863")),)
    # The new short starts at its own 110 execution price, not the old long basis.
    assert short.unrealized_pnl == F("-23.863") * (90 - 110)
    final = reconciled(replay, 100)
    assert final.realized_pnl == 500 + F("23.863") * (110 - F("90.1"))
    assert final.wallet == 10000 + final.realized_pnl and final.open_quantities == ()


def test_unfilled_orders_leave_inventory_cash_and_margin_unchanged(tmp_path):
    s = make(tmp_path, fee_bps="10")
    s.mark("AAA", 0, 100)
    s.quote("AAA", 12, bid="99.9", ask="100")
    s.quote("AAA", 22, bid="99.9", ask="100", ask_size="0")
    absence(s, 100)
    replay = s.run(
        [target("AAA", 10, "0.2"), target("AAA", 20, "0.5"), target("AAA", 30, "0", forced=True)],
        (0, 50, 100),
        (100,),
    )

    zero_size, forced = (
        order(replay, sized(replay, "AAA", 20)),
        order(replay, sized(replay, "AAA", 30)),
    )
    assert (zero_size.status, zero_size.reason) == (OrderStatus.CANCELED, "no_executable_quantity")
    assert (forced.status, forced.reason) == (OrderStatus.UNAVAILABLE, "no_fresh_executable_quote")
    before, after = state_at(replay, 19), state_at(replay, 50)
    assert len(replay.execution.fills) == 1
    assert (after.wallet, after.fees, after.used_margin) == (
        before.wallet,
        before.fees,
        before.used_margin,
    )
    # The close never executed, so no collateral is released and the residual stays open.
    assert after.used_margin == 20 * 100 * F("0.4") and after.holdings[0].lot.quantity == 20
    assert after.available_margin == after.equity - after.used_margin


def test_duplicate_fill_and_funding_events_are_rejected(tmp_path):
    s = make(tmp_path)
    s.mark("AAA", 0, 100)
    s.quote("AAA", 12, bid="99.9", ask="100")
    event = s.funding("AAA", 20, 100, D("0.001"), received=21)
    s.witness("AAA", 0, 100, event)
    s.witness("BBB", 0, 100)
    replay = s.run([target("AAA", 10, "0.5")], (0, 50, 100), (100,))

    change = replay.execution.history.changes[0]
    account = _Capital(
        "dup",
        s.risk_policy,
        s.execution_policy,
        cast(MarkEvidence, None),  # duplicate checks never value a holding
        tuple(s.instruments[k] for k in sorted(s.instruments)),
    )
    account.apply(change)
    with pytest.raises(ValueError, match="Duplicate actual fill"):
        account.apply(change)
    cash = replay.reconciled_funding.cashflows
    assert [x.amount for x in cash] == [-F(50 * 100, 1000)]
    with pytest.raises(ValueError, match="Duplicate or disappearing"):
        account.recognize(FundingView(cash * 2, ()), at(30))
    account.recognize(FundingView(cash, ()), at(30))
    with pytest.raises(ValueError, match="Duplicate or disappearing"):
        account.recognize(FundingView((), ()), at(40))


def test_wrong_settlement_currency_lifecycle_and_mark_sources_fail_closed(tmp_path):
    s = make(tmp_path)
    with pytest.raises(ValueError, match="funding scope must bind"):
        AccountInstrument(s.instruments["AAA"].route, "reference-mark", s.scope["BBB"])
    s.add_instrument(
        "EUR",
        settlement="EURQ",
        tick="0.01",
        step="0.001",
        minimum_quantity="0.001",
        minimum_notional="5",
        maximum_quantity="1000",
    )
    s.instruments["EXE"] = AccountInstrument(
        InstrumentRoute(s.identity["BBB"], s.identity["BBB"]),
        "executable-bbo",
        FundingScope(s.identity["BBB"].instrument_id, "funding-feed", "other-query"),
    )
    del s.instruments["BBB"]
    for symbol in ("AAA", "EUR"):
        s.mark(symbol, 0, 100)
    s.quote("BBB", 0, bid="99", ask="100")
    s.quote("EUR", 12, bid="99", ask="100")
    absence(s, 100, symbols=("AAA", "EUR"))
    replay = s.run([target("EUR", 10, "0.1"), target("EXE", 10, "0.1")], (0, 100), (100,))

    # A foreign-currency lifecycle has no admissible mark or terms for this account.
    assert sized(replay, "EUR", 10).reason == "sizing_mark_unavailable"
    # Executable quotes never double as reference valuation marks.
    assert sized(replay, "EXE", 10).reason == "sizing_mark_unavailable"
    assert replay.execution.orders == ()


# ------------------------------------------------------------------------------ valuation
def test_flat_account_needs_no_marks_but_exposure_without_a_fresh_mark_is_unresolved(tmp_path):
    flat = make(tmp_path, name="flat")
    absence(flat, 100)
    idle = flat.run([], (0, 50, 100), (100,))
    assert all(x.equity == 10000 and not x.flags for x in idle.valuations)
    assert idle.performance.total_return == 0

    s = make(tmp_path, name="stale", mark_age=30)
    s.mark("AAA", 0, 100)
    s.mark("AAA", 60, 120, received=70)  # usable only from its receipt clock
    s.mark("AAA", 99, 130, received=99)
    s.quote("AAA", 12, bid="99.9", ask="100")
    absence(s, 100)
    replay = s.run([target("AAA", 10, "0.5")], (0, 25, 50, 65, 75, 100), (100,))
    assert reconciled(replay, 25).equity == 10000
    for clock in (50, 65):
        sample = reconciled(replay, clock)
        assert sample.equity is None and sample.unrealized_pnl is None
        assert "MISSING_MARK" in sample.flags and sample.wallet == 10000
        assert state_at(replay, clock).observed_equity is None
    assert reconciled(replay, 75).equity == 10000 + 50 * 20
    assert replay.performance.total_return is None
    assert replay.performance.terminal_cash == 10000


# -------------------------------------------------------------------------------- funding
def test_funding_uses_pre_settlement_actual_quantity_for_same_clock_and_off_grid_events(tmp_path):
    s = make(tmp_path)
    s.mark("AAA", 0, 100)
    s.quote("AAA", 12, bid="99.9", ask="100")
    s.quote("AAA", 42, bid="100", ask="100.1")
    events = [
        s.funding("AAA", clock, 100, D("0.001"), received=clock + 1) for clock in (12, 30, 42, 60)
    ]
    s.witness("AAA", 0, 100, *events)
    s.witness("BBB", 0, 100)
    replay = s.run([target("AAA", 10, "0.5"), target("AAA", 40, "0.25")], (0, 100), (100,))

    owned = [
        (x.event.settlement_at, x.ownership.quantity, x.amount)
        for x in replay.reconciled_funding.cashflows
    ]
    # The 40 s target sizes from 9995 equity after the recognized 30 s debit: 24.987.
    assert owned == [
        (at(12), 0, 0),
        (at(30), 50, F(-5)),
        (at(42), 50, F(-5)),
        (at(60), F("24.987"), F("-2.4987")),
    ]
    assert replay.reconciled[-1].funding == F("-12.4987")
    assert [x.recognized_at for x in replay.funding_recognition] == [at(13), at(31), at(43), at(61)]


def test_unknown_exposed_funding_differs_from_verified_absence_and_flat_unknown(tmp_path):
    def run(name, prove_first):
        s = make(tmp_path, name=name)
        s.mark("AAA", 0, 100)
        s.quote("AAA", 12, bid="99.9", ask="100")
        s.quote("AAA", 112, bid="100", ask="100.1")
        if prove_first:
            s.witness("AAA", 0, 100)
        s.witness("AAA", 100, 200)  # exposed until 112 and proven empty
        return s.run(
            [target("AAA", 10, "0.5"), target("AAA", 110, "0")], (0, 100, 200, 300), (100, 200, 300)
        )

    unknown, proven = run("unknown", False), run("proven", True)
    aaa = unknown.sizing[0].account.holdings[0].instrument.instrument_id
    assert [
        (x.end_inclusive, x.coverage, x.exposed)
        for x in unknown.reconciled_funding.coverage
        if x.scope.instrument_id == aaa
    ] == [
        (at(100), CoverageState.UNKNOWN, True),
        (at(200), CoverageState.VERIFIED_ABSENCE, True),
        (at(300), CoverageState.UNKNOWN, False),
    ]
    assert [x.equity for x in unknown.reconciled][1:] == [None, None, None]
    assert unknown.performance.complete_funding is None
    assert unknown.performance.observed_funding == 0
    assert [x.equity for x in proven.reconciled] == [10000] * 4
    assert proven.performance.complete_funding == 0


def test_late_funding_correction_never_changes_an_earlier_sizing_decision(tmp_path):
    def run(name, correction):
        s = make(tmp_path, name=name, ledger_id="same-logical-ledger")
        s.mark("AAA", 0, 100)
        for clock in (12, 32, 62):
            s.quote("AAA", clock, bid="100", ask="100")
        event = s.funding("AAA", 20, 100, D("0.001"), received=21)
        if correction:
            s.funding("AAA", 20, 100, D("0.003"), received=50, revision=1)
        s.witness("AAA", 0, 100, event)
        s.witness("BBB", 0, 100)
        return s.run(
            [target("AAA", 10, "0.5"), target("AAA", 30, "0.4"), target("AAA", 60, "0.6")],
            (0, 100),
            (100,),
        )

    base, late = run("base", False), run("late", True)
    assert sized(base, "AAA", 30).sizing_id == sized(late, "AAA", 30).sizing_id
    assert sized(late, "AAA", 30).account.equity == 10000 - 5
    assert sized(late, "AAA", 60).account.equity == 10000 - 15
    assert sized(base, "AAA", 60).sizing_id != sized(late, "AAA", 60).sizing_id
    delta = [x for x in late.funding_recognition if x.previous_amount is not None]
    assert [(x.recognized_at, x.previous_amount, x.cash_delta) for x in delta] == [
        (at(50), F(-5), F(-10))
    ]


def test_future_receipts_cannot_change_earlier_decisions_fills_or_states(tmp_path):
    def run(name, future):
        s = make(tmp_path, name=name, ledger_id="same-logical-ledger")
        s.mark("AAA", 0, 100)
        s.mark("BBB", 0, 50)
        s.quote("AAA", 12, bid="100", ask="100")
        s.quote("BBB", 32, bid="50", ask="50")
        if future:
            s.mark("AAA", 36, 1, received=36)
            s.mark("BBB", 40, 999, received=40)
            s.quote("AAA", 36, bid="1", ask="2")
            s.funding("AAA", 38, 100, D("0.5"), received=39)
        absence(s, 100, symbols=("BBB",))
        if not future:
            s.witness("AAA", 0, 100)
        return s.run([target("AAA", 10, "0.5"), target("BBB", 30, "0.5")], (0, 35, 100), (100,))

    base, perturbed = run("base", False), run("future", True)
    assert [x.sizing_id for x in base.sizing] == [x.sizing_id for x in perturbed.sizing]
    assert [x.fill_id for x in base.execution.fills] == [
        x.fill_id for x in perturbed.execution.fills
    ]
    early = [x.state_id for x in base.timeline if x.cutoff <= at(35)]
    assert early == [x.state_id for x in perturbed.timeline if x.cutoff <= at(35)]
    assert base.valuations[-1].state_id != perturbed.valuations[-1].state_id


# --------------------------------------------------------------------------- margin and risk
def _small(tmp_path, name, **options):
    s = make(tmp_path, name=name, initial="100", initial_margin="0.5", **options)
    for symbol in ("AAA", "BBB"):
        s.mark(symbol, 0, 100)
    absence(s, 100)
    return s


def test_competing_orders_cannot_reserve_the_same_margin_twice(tmp_path):
    both = _small(tmp_path, "both")
    alone = _small(tmp_path, "alone")
    for s in (both, alone):
        for symbol in ("AAA", "BBB"):
            s.quote(symbol, 12, bid="99.9", ask="100")
    shared = both.run([target("AAA", 10, "1.2"), target("BBB", 10, "1.2")], (0, 100), (100,))
    single = alone.run([target("BBB", 10, "1.2")], (0, 100), (100,))

    assert sized(shared, "AAA", 10).reason == "submitted"
    assert sized(shared, "BBB", 10).reason == "risk_at_sizing:NET+MARGIN"
    assert sized(single, "BBB", 10).reason == "submitted"
    reserve = sized(shared, "BBB", 10).account.reservations
    assert [(x.signed_notional, x.margin) for x in reserve] == [(F(120), F(60))]


def test_adverse_fill_price_is_rechecked_before_liquidity_or_inventory_changes(tmp_path):
    s = _small(tmp_path, "adverse")
    s.quote("AAA", 12, bid="99", ask="160")
    replay = s.run([target("AAA", 10, "1.2")], (0, 100), (100,))

    result = order(replay, sized(replay, "AAA", 10))
    assert sized(replay, "AAA", 10).reason == "submitted"
    assert result.status is OrderStatus.REJECTED
    assert result.reason == "risk_at_execution:GROSS+LEVERAGE+NET+MARGIN"
    assert replay.execution.fills == () and replay.valuations[-1].wallet == 100


def test_funding_induced_margin_breach_blocks_risk_but_admits_reduction(tmp_path):
    s = make(tmp_path, initial="1000", net="3")
    for symbol in ("AAA", "BBB"):
        s.mark(symbol, 0, 100)
    s.quote("AAA", 12, bid="100", ask="100")
    s.quote("AAA", 32, bid="100", ask="100")
    s.quote("BBB", 32, bid="100", ask="100")
    event = s.funding("AAA", 20, 100, D("0.05"), received=21)
    s.witness("AAA", 0, 100, event)
    s.witness("BBB", 0, 100)
    replay = s.run(
        [target("AAA", 10, "2.4"), target("AAA", 30, "1"), target("BBB", 30, "0.1")],
        (0, 25, 100),
        (100,),
    )

    breached = state_at(replay, 25)
    assert breached.equity == 880 and "MARGIN_BREACH" in breached.flags
    assert limit_breaches(breached.equity, breached.gross, breached.net, s.risk_policy) == (
        "LEVERAGE",
        "MARGIN",
    )
    assert sized(replay, "BBB", 30).reason == "risk_at_sizing:MARGIN_BREACH"
    assert sized(replay, "AAA", 30).reason == "submitted"
    assert sized(replay, "AAA", 30).admitted_target_quantity == D("8.800")
    assert "MARGIN_BREACH" not in replay.valuations[-1].flags


def test_reversal_opening_leg_is_checked_while_reducing_reversal_is_admitted(tmp_path):
    s = make(tmp_path, initial="1000", net="3")
    s.mark("AAA", 0, 100)
    for clock in (12, 32, 52):
        s.quote("AAA", clock, bid="100", ask="100")
    absence(s, 100)
    replay = s.run(
        [target("AAA", 10, "2.4"), target("AAA", 30, "-3"), target("AAA", 50, "-1")],
        (0, 100),
        (100,),
    )

    # -30 at 100 on 1000 equity sits exactly at the 3x gross and net limits.
    assert sized(replay, "AAA", 30).reason == "risk_at_sizing:LEVERAGE+MARGIN"
    reducing = sized(replay, "AAA", 50)
    assert reducing.reason == "submitted" and reducing.admitted_target_quantity == D("-10.000")
    assert [x.quantity for x in replay.execution.fills] == [D("24.000"), D("34.000")]
    assert replay.valuations[-1].gross == 1000


def test_insolvency_is_reported_without_a_fabricated_liquidation(tmp_path):
    s = make(tmp_path, initial="1000", net="3")
    s.mark("AAA", 0, 100)
    s.mark("AAA", 20, 50)
    s.mark("BBB", 0, 10)
    s.quote("AAA", 12, bid="100", ask="100")
    s.quote("BBB", 32, bid="10", ask="10")
    absence(s, 100)
    replay = s.run(
        [target("AAA", 10, "2.4"), target("AAA", 30, "0", forced=True), target("BBB", 30, "0.1")],
        (0, 25, 100),
        (100,),
    )

    terminal = replay.valuations[-1]
    assert terminal.equity == 1000 - 24 * 50 and "INSOLVENT" in terminal.flags
    assert order(replay, sized(replay, "AAA", 30)).status is OrderStatus.UNAVAILABLE
    assert sized(replay, "BBB", 30).reason == "nonpositive_equity"
    assert len(replay.execution.fills) == 1 and terminal.holdings[0].lot.quantity == 24
    assert "INSOLVENT" in replay.reconciled[-1].flags
    perf = replay.performance
    assert perf.total_return is perf.cagr is perf.sharpe is perf.max_drawdown is None
    assert perf.final_equity == -200 and perf.terminal_cash == 1000


# -------------------------------------------------------------------- sizing and C12 boundary
def test_c12_boundary_binds_row_digests_and_use_clock():
    rows = c12_rows({(5, "AAA"): "0.25", (5, "BBB"): "-0.5"})
    with pytest.raises(ValueError, match="digest"):
        targets_from_c12(rows, expected_desired_sha256="0" * 64)
    targets = targets_from_c12(rows, expected_desired_sha256=desired_stream_sha256(rows))
    assert [(x.symbol, x.weight, x.decision_at) for x in targets] == [
        ("AAA", F(1, 4), at(5 * 3600)),
        ("BBB", F(-1, 2), at(5 * 3600)),
    ]
    assert [x.source_target_id for x in targets] == [desired_stream_sha256((r,)) for r in rows]


def test_realized_gain_fee_and_funding_change_later_target_quantity(tmp_path):
    def run(name, exit_bid, fee_bps="0", rate="0"):
        s = make(tmp_path, name=name, fee_bps=fee_bps)
        s.mark("AAA", 0, 100)
        s.mark("AAA", 20, 110)
        s.quote("AAA", 12, bid="100", ask="100")
        s.quote("AAA", 32, bid=exit_bid, ask="120")
        s.quote("AAA", 52, bid="110", ask="110")
        event = s.funding("AAA", 25, 100, D(rate), received=26)
        s.witness("AAA", 0, 100, event)
        s.witness("BBB", 0, 100)
        return s.run(
            [target("AAA", 10, "0.5"), target("AAA", 30, "0"), target("AAA", 50, "0.5")],
            (0, 100),
            (100,),
        )

    later = {
        name: sized(run(name, *args), "AAA", 50)
        for name, args in {
            "base": ("110",),
            "gain": ("120",),
            "fee": ("110", "10"),
            "funding": ("110", "0", "0.01"),
        }.items()
    }
    assert later["base"].account.equity == 10500
    assert later["base"].admitted_target_quantity == D("47.727")
    assert later["gain"].account.equity == 11000
    assert later["gain"].admitted_target_quantity == D("50.000")
    assert later["fee"].account.equity == 10500 - 5 - F("5.5")
    assert later["funding"].account.equity == 10500 - 50
    quantities = {x.admitted_target_quantity for x in later.values()}
    assert len(quantities) == 4


def test_risk_policy_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        RiskPolicy(D(0), D("0.4"), D(3), D(2), D("2.5"), 10)
    with pytest.raises(ValueError):
        RiskPolicy(D(100), D("1.5"), D(3), D(2), D("2.5"), 10)


# ---------------------------------------------------------------- integrated demonstration
def test_end_to_end_demonstration_matches_independent_oracle(tmp_path):
    result = demonstrate(tmp_path)
    assert result["matched_independent_oracle"] and result["repeated_execution_identical"]
    reasons = [row["reason"] for row in result["main"]["sizing"]]
    assert reasons == [
        "submitted",
        "submitted",
        "risk_at_sizing:LEVERAGE+NET+MARGIN",
        "submitted",
        "submitted",
        "unresolved_equity",
        "submitted_reduction_only",
        "submitted",
        "submitted",
        "unresolved_equity",
        "submitted",
    ]
    statuses = [row["order"] and row["order"]["status"] for row in result["main"]["sizing"]]
    assert statuses == [
        "FILLED",
        "PARTIAL",
        None,
        "FILLED",
        "FILLED",
        None,
        "FILLED",
        "FILLED",
        "FILLED",
        None,
        "UNAVAILABLE",
    ]
    assert result["main"]["performance"]["total_return"] is not None
    assert result["incomplete_variant"]["performance"]["total_return"] is None
    feedback = result["capital_feedback_variant"]
    assert feedback["aaa_41h_target_main"] != feedback["aaa_41h_target_variant"]
