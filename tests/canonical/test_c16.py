"""C16 economics and receipt tests on synthetic producer outputs."""

from dataclasses import replace
from math import sqrt

import pandas as pd
import pytest
from test_c14 import book_for, settle
from test_c15 import START, binding, spot, three_days
from test_c16_portfolio import (
    CAP,
    EXIT_LONG,
    FEE,
    PRICE_PNL,
    funding_for_causal_book,
)
from test_c16_portfolio import (
    causal_book as causal_book,
)
from test_c16_portfolio import (
    causal_funding as causal_funding,
)
from test_c16_portfolio import (
    causal_reset_book as causal_reset_book,
)
from test_c16_portfolio import (
    causal_reset_funding as causal_reset_funding,
)

from crypto_quant.accounting.funding.funding_events import FundingCoverage
from crypto_quant.evaluation import xsec_metrics as c15
from crypto_quant.verification.contracts import FoldScope, VerificationBinding, VerificationScope
from crypto_quant.verification.independent_economics import (
    CAUSAL_ID,
    CAUSAL_SHA,
    ECONOMIC_SOURCES,
    EconomicEvidence,
    SuperiorityClaim,
    economic_input_sha256,
    verify_economics,
)


def fixture_sources():
    return tuple(
        (name, CAUSAL_SHA if name == "c12_policy" else format(i + 1, "064x"))
        for i, name in enumerate(sorted(ECONOMIC_SOURCES))
    )


def sealed_economics(book, funding, trend=None):
    spec = c15.MetricSpec((binding(book, funding),), trend.expected_sha256 if trend else None)
    ledger = c15.LedgerFrame((c15.FuturesInputs(book, funding),), trend)
    result = c15.evaluate(ledger, spec)
    sources = fixture_sources()
    return VerificationBinding(
        VerificationScope(
            "SP550_B1_ARITHMETIC_METRICS_V1",
            "TCN_L24_REPAIRED",
            "B1_XSEC_B3",
            CAUSAL_ID,
            (
                FoldScope(
                    book.schedule.fold, book.schedule.start.value, book.schedule.end_exclusive.value
                ),
            ),
            "SYNTHETIC_VERIFIED",
        ),
        sources,
        sources,
        economic_input_sha256(ledger, spec),
        EconomicEvidence(ledger, spec, result),
    )


@pytest.fixture(scope="module")
def partial():
    book, funding = three_days()
    return sealed_economics(book, funding, spot([-0.2, 0.1, -0.1]))


def result_with(binding, registry):
    return verify_economics(replace(binding, evidence=replace(binding.evidence, registry=registry)))


def test_partial_report_reconciles_but_cannot_pass(partial):
    report = verify_economics(partial)
    assert report.disposition == "INCOMPLETE"
    assert report.funding == "OBSERVED_FUNDING_PARTIAL"
    assert dict(report.counts) == {
        "hourly_rows": 72,
        "instrument_hours": 144,
        "daily_rows": 3,
        "metric_scopes": 8,
        "events": 7,
        "unknown_intervals": 2,
        "unknown_exposed_intervals": 1,
    }
    assert not [c for c in report.checks if c.status == "FAIL"]
    assert report.manifest_bytes() == verify_economics(partial).manifest_bytes()


def test_complete_report_and_permutation(partial):
    evidence = partial.evidence
    b = evidence.ledger.futures[0].book

    complete = sealed_economics(b, settle(b), evidence.ledger.trend)
    report = verify_economics(complete)
    assert report.disposition == "PASS"
    assert report.funding == "COMPLETE_FUNDING"
    reverse = replace(complete, actual_sources=complete.actual_sources[::-1])
    assert report.manifest_bytes() == verify_economics(reverse).manifest_bytes()


def test_missing_evidence_and_source_drift(partial):
    assert (
        verify_economics(replace(partial, expected_payload_sha256=None)).disposition == "INCOMPLETE"
    )
    assert (
        verify_economics(replace(partial, expected_payload_sha256="0" * 64)).disposition == "FAIL"
    )
    assert (
        verify_economics(replace(partial, actual_sources=partial.actual_sources[:-1])).disposition
        == "INCOMPLETE"
    )
    changed = (partial.actual_sources[0][0], "f" * 64), *partial.actual_sources[1:]
    assert verify_economics(replace(partial, actual_sources=changed)).disposition == "FAIL"
    assert verify_economics(replace(partial, evidence=None)).disposition == "INCOMPLETE"
    unknown = replace(partial.scope, source_availability="UNKNOWN")
    assert verify_economics(replace(partial, scope=unknown)).disposition == "INCOMPLETE"


@pytest.mark.parametrize(
    "field,value",
    [
        ("annualized_arithmetic_return", -1.2),
        ("periods_per_year", 8760),
        ("annualized_volatility", sqrt(365 * 7 / 450)),
        ("sortino", (-0.2 / 3) * sqrt(365) / sqrt(0.05 / 3)),
        ("max_drawdown_additive", -0.1),
        ("max_drawdown_compounded", -0.2),
        ("compounded_wealth", 1.0),
        ("sharpe", None),
    ],
)
def test_metric_corruption(partial, field, value):
    result = partial.evidence.registry
    rows = list(result.summaries)
    i = next(i for i, row in enumerate(rows) if row.key.portfolio_layer == "TREND")
    rows[i] = replace(rows[i], performance=replace(rows[i].performance, **{field: value}))
    report = result_with(partial, replace(result, summaries=tuple(rows)))
    assert report.disposition == "FAIL"
    assert any(field in c.name for c in report.checks if c.status == "FAIL")


@pytest.mark.parametrize(
    "fault",
    [
        "percent",
        "funding_complete",
        "wrong_layer",
        "wrong_fold",
        "renormalize",
        "spot_fee",
        "double_fee",
        "double_funding",
        "midnight",
        "drop_hour",
        "duplicate_hour",
        "reverse_hours",
        "drop_symbol",
        "duplicate_symbol",
        "terminal_fee",
        "wrong_target_policy",
        "wrong_model",
        "wrong_spec_pin",
        "tiny_disappears",
        "undefined",
    ],
)
def test_other_corruptions(partial, fault):
    result = partial.evidence.registry
    if fault in {"percent", "funding_complete", "wrong_layer", "wrong_fold", "wrong_model"}:
        field, val = {
            "percent": ("unit", "PERCENT"),
            "funding_complete": ("funding", "COMPLETE_FUNDING"),
            "wrong_layer": ("portfolio_layer", "XSEC"),
            "wrong_fold": ("fold", 99),
            "wrong_model": ("model", "OTHER_MODEL"),
        }[fault]
        first = replace(result.summaries[0], key=replace(result.summaries[0].key, **{field: val}))
        changed = replace(result, summaries=(first, *result.summaries[1:]))
    elif fault in {"renormalize", "spot_fee", "midnight"}:
        first = result.daily[0]
        if fault == "midnight":
            first = replace(first, day=result.daily[1].day)
        elif fault == "spot_fee":
            first = replace(first, trend_net=first.trend_net - 0.0015)
        else:
            first = replace(first, observed_result=first.observed_result / 0.669608)
        changed = replace(result, daily=(first, *result.daily[1:]))
    elif fault == "drop_hour":
        changed = replace(result, hourly=result.hourly[1:])
    elif fault == "duplicate_hour":
        changed = replace(result, hourly=(result.hourly[0], *result.hourly))
    elif fault == "reverse_hours":
        changed = replace(result, hourly=result.hourly[::-1])
    elif fault in {"drop_symbol", "duplicate_symbol"}:
        first = result.hourly[0]
        items = (
            first.instruments[1:]
            if fault == "drop_symbol"
            else (*first.instruments, first.instruments[0])
        )
        changed = replace(result, hourly=(replace(first, instruments=items), *result.hourly[1:]))
    elif fault in {"double_fee", "double_funding", "terminal_fee", "tiny_disappears"}:
        i = {"double_fee": 22, "double_funding": 23, "terminal_fee": 71, "tiny_disappears": 0}[
            fault
        ]
        hour = result.hourly[i]
        delta = {
            "double_fee": hour.book.cost,
            "double_funding": hour.funding.totals.observed_cashflow,
            "terminal_fee": -0.0015,
            "tiny_disappears": -1e-20,
        }[fault]
        changed = replace(
            result,
            hourly=(
                *result.hourly[:i],
                replace(hour, observed_result=hour.observed_result + delta),
                *result.hourly[i + 1 :],
            ),
        )
    elif fault == "wrong_target_policy":
        changed = replace(result, policy_id="RETROSPECTIVE")
    elif fault == "wrong_spec_pin":
        changed = replace(result, bindings=(replace(result.bindings[0], desired_sha256="0" * 64),))
    else:
        first = result.summaries[0]
        changed = replace(
            result,
            summaries=(
                replace(first, performance=replace(first.performance, sortino=float("inf"))),
                *result.summaries[1:],
            ),
        )
    assert result_with(partial, changed).disposition == "FAIL"


def test_crossing_or_touching_zero_precludes_superiority(partial):
    for low, high in ((-1.0, 2.0), (0.0, 2.0), (-2.0, 0.0)):
        claim = SuperiorityClaim(low, high, True)
        bound = replace(partial, evidence=replace(partial.evidence, superiority=claim))
        assert verify_economics(bound).disposition == "FAIL"


def test_calendar_identity_failure(partial):
    scope = partial.scope
    wrong = replace(scope.folds[0], start_ns=START.value + 3_600_000_000_000)
    assert (
        verify_economics(replace(partial, scope=replace(scope, folds=(wrong,)))).disposition
        == "FAIL"
    )


@pytest.mark.parametrize("coverage", ["complete", "partial"])
def test_causal_scores_to_c16_two_folds(request, coverage):
    first_book = request.getfixturevalue("causal_book")
    second_book = request.getfixturevalue("causal_reset_book")
    reset_funding = request.getfixturevalue("causal_reset_funding")
    # C10/C11 receive their own sealed test-only fixture. This independent
    # fixture starts at the C12 score/anchor interface and traverses C12–C16.
    funding = (
        request.getfixturevalue("causal_funding")
        if coverage == "partial"
        else funding_for_causal_book(first_book)
    )
    entries = ((first_book, funding), (second_book, reset_funding))
    series = spot([-0.01, 0.005, -0.008, 0.01, -0.004], start=first_book.schedule.start)
    ledger = c15.LedgerFrame(tuple(c15.FuturesInputs(b, f) for b, f in entries), series)
    spec = c15.MetricSpec(tuple(binding(b, f) for b, f in entries), series.expected_sha256)
    scope = VerificationScope(
        "SP550_B1_ARITHMETIC_METRICS_V1",
        "TCN_L24_REPAIRED",
        "B1_XSEC_B3",
        CAUSAL_ID,
        tuple(
            FoldScope(b.schedule.fold, b.schedule.start.value, b.schedule.end_exclusive.value)
            for b, _ in entries
        ),
        "SYNTHETIC_VERIFIED",
    )
    registry = c15.evaluate(ledger, spec)
    evidence = EconomicEvidence(ledger, spec, registry)
    pins = fixture_sources()
    bound = VerificationBinding(scope, pins, pins, economic_input_sha256(ledger, spec), evidence)
    report = verify_economics(bound)
    assert report.disposition == ("INCOMPLETE" if coverage == "partial" else "PASS"), [
        c for c in report.checks if c.status != "PASS"
    ]
    assert dict(report.counts) == {
        "hourly_rows": 120,
        "daily_rows": 5,
        "metric_scopes": 12,
        "events": 6,
        "instrument_hours": 2400,
        "unknown_intervals": 2 if coverage == "partial" else 0,
        "unknown_exposed_intervals": int(coverage == "partial"),
    }
    day = registry.daily[3]
    fee = -FEE * (23 * CAP + EXIT_LONG)
    observed_funding = 7 * CAP / 512 - EXIT_LONG / 8
    future = float(PRICE_PNL + fee + observed_funding)
    assert day.futures.price_movement == pytest.approx(float(PRICE_PNL), abs=1e-12)
    assert day.futures.fee_cost == pytest.approx(float(fee), abs=1e-12)
    assert day.futures.observed_funding == pytest.approx(float(observed_funding), abs=1e-12)
    assert day.observed_result == pytest.approx(future, abs=1e-12)
    assert day.product_observed == pytest.approx(0.669608 * future + 0.330392 * 0.01, abs=1e-12)
    assert registry.hourly[96].book.positions[0].pre_quantity == 0
    reordered = replace(
        evidence,
        ledger=replace(ledger, futures=ledger.futures[::-1]),
        spec=replace(spec, folds=spec.folds[::-1]),
    )
    assert (
        verify_economics(replace(bound, evidence=reordered)).manifest_bytes()
        == report.manifest_bytes()
    )
    # A fold-bridged opening lot and altered C15 ledger fail once the primaries
    # are repinned as a deliberately corrupted synthetic input population.
    second = ledger.futures[1]
    first_step = second.book.steps[0]
    changed_position = replace(first_step.positions[0], pre_quantity=0.0001)
    changed_step = replace(first_step, positions=(changed_position, *first_step.positions[1:]))
    changed_book = replace(second.book, steps=(changed_step, *second.book.steps[1:]))
    changed_ledger = replace(
        ledger, futures=(ledger.futures[0], replace(second, book=changed_book))
    )
    changed_hour = replace(registry.hourly[96], book=changed_step)
    changed_registry = replace(
        registry,
        hourly=(
            *registry.hourly[:96],
            changed_hour,
            *registry.hourly[97:],
        ),
    )
    bad = verify_economics(
        replace(
            bound,
            expected_payload_sha256=economic_input_sha256(changed_ledger, spec),
            evidence=EconomicEvidence(changed_ledger, spec, changed_registry),
        )
    )
    assert bad.disposition == "FAIL"
    assert "positions.pre_quantity" in {c.name for c in bad.checks if c.status == "FAIL"}


@pytest.mark.parametrize(
    ("fault", "expected_check"),
    [
        ("duplicate", "economics.structure"),
        ("post_trade", "funding.event_amount"),
        ("hour_amount_inside_summary_tolerance", "funding.hour.observed_cashflow"),
        ("unknown_as_complete", "economics.structure"),
    ],
)
def test_corrupted_primary_funding_cannot_be_attested(partial, fault, expected_check):
    evidence = partial.evidence
    part = evidence.ledger.futures[0]
    i, j = (24, 1) if fault == "unknown_as_complete" else (23, 0)
    step = part.funding.steps[i]
    cell = step.positions[j]
    totals = step.totals
    if fault == "duplicate":
        entry = cell.settlements[0]
        cell = replace(
            cell,
            settlements=(entry, *cell.settlements),
            interval=replace(cell.interval, events=(entry.event, *cell.interval.events)),
        )
    elif fault == "post_trade":
        first = cell.settlements[0]
        post_trade = part.book.steps[i].positions[j].post_notional
        cell = replace(
            cell,
            settlements=(
                replace(first, cashflow=-post_trade * first.event.rate),
                *cell.settlements[1:],
            ),
        )
    elif fault == "unknown_as_complete":
        cell = replace(cell, interval=replace(cell.interval, coverage=FundingCoverage.COMPLETE))
    else:
        totals = replace(totals, observed_cashflow=totals.observed_cashflow + 5e-11)
    changed = replace(
        step, positions=(*step.positions[:j], cell, *step.positions[j + 1 :]), totals=totals
    )
    steps = part.funding.steps
    funding = replace(part.funding, steps=(*steps[:i], changed, *steps[i + 1 :]))
    ledger = replace(evidence.ledger, futures=(replace(part, funding=funding),))
    registry = evidence.registry
    hours = registry.hourly
    updated = replace(hours[i], funding=changed)
    registry = replace(registry, hourly=(*hours[:i], updated, *hours[i + 1 :]))
    mutated = replace(evidence, registry=registry, ledger=ledger)
    bound = replace(
        partial,
        evidence=mutated,
        expected_payload_sha256=economic_input_sha256(ledger, evidence.spec),
    )
    report = verify_economics(bound)
    assert report.disposition == "FAIL"
    assert expected_check in {c.name for c in report.checks if c.status == "FAIL"}


def test_tiny_signed_hour_can_neither_disappear_nor_flip():
    b = book_for([(1 / 1024,), (1 / 1024,)], [(8,), (8,)], start=START)
    f = settle(b, {(b.schedule.grid[1], "A"): [(b.schedule.grid[1], 2**-55)]})
    bound = sealed_economics(b, f)
    report = verify_economics(bound)
    assert report.disposition == "PASS"
    r = bound.evidence.registry
    assert r.hourly[1].observed_result == -(2**-65)
    for altered in (0.0, 2**-65):
        hours = (r.hourly[0], replace(r.hourly[1], observed_result=altered))
        failure = result_with(bound, replace(r, hourly=hours))
        assert failure.disposition == "FAIL"
        assert "hour.observed_result" in {c.name for c in failure.checks if c.status == "FAIL"}


def test_cagr_substitution_at_unchanged_sharpe_cannot_pass(partial):
    registry = partial.evidence.registry
    report = next(r for r in registry.summaries if r.key.portfolio_layer == "TREND")
    p = report.performance
    fake_cagr = p.compounded_wealth ** (365 / p.observations) - 1
    wrong = replace(report, performance=replace(p, annualized_arithmetic_return=fake_cagr))
    mutated = replace(
        registry, summaries=tuple(wrong if row is report else row for row in registry.summaries)
    )
    result = result_with(partial, mutated)
    assert result.disposition == "FAIL"
    assert {c.name for c in result.checks if c.status == "FAIL"} == {
        "metrics.annualized_arithmetic_return",
    }


@pytest.mark.parametrize("cancelled", [True, False])
def test_daily_signed_cancellation_follows_ordered_binary64(cancelled):
    a = 1 / 1024
    start = START - pd.Timedelta(hours=1)
    values = [1.0, 2**-54, -1.0] if cancelled else [1.0, 2**-54, -1.0, -(2**-54)]
    book = book_for([(a,)] * (len(values) + 1), [(8,)] * (len(values) + 1), start=start)
    events = {
        (stamp, "A"): [(stamp, -expected / a)]
        for stamp, expected in zip(book.schedule.grid[1:], values, strict=True)
    }
    bound = sealed_economics(book, settle(book, events))
    registry = bound.evidence.registry
    expected = 0.0 if cancelled else -(2**-54)
    assert registry.daily[1].observed_result == expected
    report = verify_economics(bound)
    assert report.disposition == "PASS", [c for c in report.checks if c.status != "PASS"]
    changed = replace(registry.daily[1], observed_result=-(2**-54) if cancelled else 0.0)
    bad = result_with(bound, replace(registry, daily=(registry.daily[0], changed)))
    assert bad.disposition == "FAIL"
    assert "daily.observed_result_sign" in {c.name for c in bad.checks if c.status == "FAIL"}
