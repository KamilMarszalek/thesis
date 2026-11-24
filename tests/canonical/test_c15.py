from dataclasses import replace
from math import sqrt

import pandas as pd
import pytest
from test_c14 import book_for, c13_inputs, funding_tape, inputs, run_c13, settle

from crypto_quant.accounting.funding import funding_events as c14
from crypto_quant.evaluation import xsec_metrics as c15
from crypto_quant.portfolio.sleeves.persistence import HOUR

START = pd.Timestamp("2035-01-01T00:00:00Z")
A = 1 / 1024
FEE = 0.0015
MS = pd.Timedelta(milliseconds=1)


def binding(book, funding):
    return c15.FoldBinding(
        book.schedule, book.desired_sha256, book.tape_sha256, funding.funding_tape_sha256
    )


def evaluate(book, funding, trend=None):
    return c15.evaluate(
        c15.LedgerFrame((c15.FuturesInputs(book, funding),), trend),
        c15.MetricSpec((binding(book, funding),), trend.expected_sha256 if trend else None),
    )


def spot(values, *, start=START):
    rows = tuple(c15.TrendDay(start + i * pd.Timedelta(days=1), v) for i, v in enumerate(values))
    source = "synthetic-trend-net"
    return c15.TrendDailySeries(source, rows, c15.trend_daily_sha256(source, rows))


def summary(report, layer, *, frequency="DAILY", fold=None):
    return next(
        s
        for s in report.summaries
        if (s.key.portfolio_layer, s.key.frequency, s.key.fold) == (layer, frequency, fold)
    )


def three_days():
    weights = [(0.0, 0.0)] * 72
    prices = [(8, 16)] * 23 + [(16, 8)] + [(None, 8)] * 48
    weights[22:25] = [(A, -A / 2), (2 * A, -A / 4), (2 * A, -A / 4)]
    weights[-1] = (0, -A / 2)
    book = book_for(weights, prices, start=START)
    grid = book.schedule.grid
    events = {
        (grid[23], "A"): [(grid[23], 0.125), (grid[24] - MS, -0.0625)],
        (grid[23], "B"): [(grid[23] + 2 * MS, 0.25)],
        (grid[24], "A"): [(grid[25] - MS, 0.125)],
        (grid[25], "A"): [(grid[25], 0.125)],
        (grid[26], "B"): [(grid[26], 0.125)],
        (grid[50], "B"): [(grid[50], 0.0)],
    }
    statuses = {
        (grid[24], "B"): c14.FundingCoverage.UNKNOWN,
        (grid[49], "A"): c14.FundingCoverage.UNKNOWN,
    }
    return book, settle(book, events, statuses)


def test_three_day_hand_reconciliation():
    book, funding = three_days()
    snapshot = repr((book, funding))
    report = evaluate(book, funding, spot([-0.2, 0.1, -0.1]))
    assert repr((book, funding)) == snapshot
    assert report.hourly[22].observed_result == pytest.approx(-1.5 * A * FEE)
    assert report.hourly[23].book.price_pnl == 1.25 * A
    assert report.hourly[23].funding.totals.observed_cashflow == A / 16
    assert report.hourly[23].observed_result == 1.3125 * A
    first, second = report.hourly[23].instruments
    assert (first.position.symbol, first.price_movement, first.funding.observed_cashflow) == (
        "A",
        A,
        -A / 16,
    )
    assert (second.position.symbol, second.price_movement, second.funding.observed_cashflow) == (
        "B",
        A / 4,
        A / 8,
    )
    forced = report.hourly[24]
    assert forced.book.forced_turnover == 2 * A
    assert forced.funding.totals.observed_cashflow == -A / 4
    assert forced.observed_result == pytest.approx(-A / 4 - 2 * A * FEE)
    assert forced.complete_result is None
    assert report.hourly[25].funding.totals.observed_cashflow == 0
    assert report.hourly[26].funding.totals.observed_cashflow == 0
    assert report.hourly[49].complete_result == 0
    assert report.hourly[50].funding.totals.event_count == 1
    assert report.hourly[51].funding.totals.event_count == 0
    assert book.terminal.positions[1].post_quantity == -A / 16
    expected = (
        A * (1.3125 - 1.5 * FEE),
        -A * (0.25 + 2.25 * FEE),
        -A * 0.5 * FEE,
    )
    assert tuple(d.observed_result for d in report.daily) == pytest.approx(expected)
    assert report.daily[0].complete_result == report.daily[0].observed_result
    assert report.daily[1].complete_result is None
    assert report.daily[2].complete_result == report.daily[2].observed_result
    assert tuple(d.day for d in report.daily) == tuple(START + 24 * HOUR * i for i in range(3))
    assert report.daily[1].futures.unknown_gross_notional == A / 4
    ordinary = summary(report, "XSEC+B3")
    assert ordinary.key.funding == "OBSERVED_FUNDING_PARTIAL"
    assert ordinary.key.unit == "FRACTION"
    assert ordinary.performance.annualized_arithmetic_return == pytest.approx(
        sum(expected) * 365 / 3
    )
    assert ordinary.performance.additive_cumulative_pnl == pytest.approx(sum(expected))
    assert ordinary.contributions.fee_cost == pytest.approx(-4.25 * A * FEE)
    assert ordinary.contributions.price_movement == 1.25 * A
    assert ordinary.contributions.observed_funding == -3 * A / 16
    assert ordinary.contributions.forced_turnover == 2 * A
    assert ordinary.contributions.discretionary_turnover == 2.25 * A
    assert ordinary.contributions.event_count == 7
    assert ordinary.contributions.covered_intervals == 142
    assert ordinary.contributions.unknown_intervals == 2
    assert ordinary.contributions.unknown_exposed_intervals == 1
    hourly = summary(report, "XSEC+B3", frequency="HOURLY")
    assert hourly.performance.annualized_arithmetic_return == pytest.approx(
        sum(expected) * 8760 / 72
    )
    product_expected = tuple(
        0.669608 * future + 0.330392 * net
        for future, net in zip(expected, [-0.2, 0.1, -0.1], strict=True)
    )
    assert tuple(d.product_observed for d in report.daily) == pytest.approx(product_expected)
    assert report.daily[1].product_complete is None
    product = summary(report, "XSEC+B3+TREND PRODUCT")
    assert product.key.funding == "OBSERVED_FUNDING_PARTIAL"
    assert product.performance.additive_cumulative_pnl == pytest.approx(sum(product_expected))
    assert summary(report, "TREND").key.funding == "NOT_APPLICABLE"


def test_spot_risk_uses_conditional_sample_std_and_initial_peaks():
    book, funding = three_days()
    r = summary(evaluate(book, funding, spot([-0.2, 0.1, -0.1])), "TREND").performance
    mean = -0.2 / 3
    assert r.annualized_arithmetic_return == pytest.approx(365 * mean)
    assert r.annualized_volatility == pytest.approx(sqrt(365 * 7 / 300))
    assert r.sharpe == pytest.approx(mean * sqrt(365) / sqrt(7 / 300))
    assert r.sortino == pytest.approx(mean * sqrt(365) / sqrt(0.005))
    assert r.additive_cumulative_pnl == pytest.approx(-0.2)
    assert r.max_drawdown_additive == pytest.approx(-0.2)
    assert r.compounded_wealth == pytest.approx(0.792)
    assert r.max_drawdown_compounded == pytest.approx(-0.208)


@pytest.mark.parametrize(
    ("values", "vol_known", "wealth_known"),
    [
        ([0.1, 0.1, 0.1], True, True),
        ([0.1], False, True),
        ([-0.2, 0.0, 0.2], True, True),
        ([-1.0, 0.0, 0.1], True, False),
        ([-1.1, 0.0, 0.1], True, False),
    ],
)
def test_undefined_metrics(values, vol_known, wealth_known):
    hours = 24 * len(values)
    b = book_for([(0,)] * hours, [(8,)] * hours, start=START)
    r = summary(evaluate(b, settle(b), spot(values)), "TREND").performance
    assert (r.annualized_volatility is not None) is vol_known
    assert (r.compounded_wealth is not None) is wealth_known
    assert (r.max_drawdown_compounded is not None) is wealth_known
    assert r.sortino is None
    if len(set(values)) == 1:
        assert r.sharpe is None
        assert r.annualized_volatility == (0 if vol_known else None)


@pytest.mark.parametrize("rate", [-0.125, 0.125, 0.0])
def test_funding_once_on_carried_quantity_before_trade(rate):
    b = book_for([(A,), (0,), (A,)], [(8,), (8,), (8,)], start=START)
    u = START + HOUR
    f = settle(b, {(u, "A"): [(u, rate), (u + HOUR - MS, rate)]})
    r = evaluate(b, f)
    assert r.hourly[1].observed_result == -2 * A * rate - A * FEE
    assert r.hourly[2].observed_result == -A * FEE
    assert r.daily[0].complete_result == pytest.approx(-2 * A * rate - 3 * A * FEE)
    assert r.daily[0].futures.event_count == 2


def test_midnight_uses_candle_open_and_no_observations_added():
    b = book_for([(A,), (2 * A,)], [(8,), (16,)], start=START + 23 * HOUR)
    r = evaluate(b, settle(b))
    assert len(r.daily) == 2
    assert r.hourly[0].book.use_at == START + 24 * HOUR
    assert r.daily[0].day == START
    assert r.daily[0].observed_result == -A * FEE
    assert r.daily[1].observed_result == A
    with pytest.raises(ValueError, match="whole UTC days"):
        evaluate(b, settle(b), spot([0.0, 0.0]))


def test_fold_reset_and_input_permutations():
    b = book_for([(A,), (A,)], [(8,), (8,)], start=START, fold=4)
    schedule, desired, market, sources = c13_inputs(
        [(0,), (0,)], [(32,), (35,)], START + 24 * HOUR, 12
    )
    b2 = run_c13(schedule, desired, market, sources)
    b2_shuffle = run_c13(schedule, desired[::-1], market[::-1], sources)
    f = settle(b)
    instruments, rows = inputs(b2)
    f2 = c14.canonical_funding(b2, funding_tape(b2, (instruments, rows)))
    f2_shuffle = c14.canonical_funding(
        b2_shuffle, funding_tape(b2_shuffle, (instruments, rows[::-1]))
    )
    spec = c15.MetricSpec((binding(b2, f2), binding(b, f)))
    r = c15.evaluate(c15.LedgerFrame((c15.FuturesInputs(b, f), c15.FuturesInputs(b2, f2))), spec)
    reverse = c15.evaluate(
        c15.LedgerFrame((c15.FuturesInputs(b2_shuffle, f2_shuffle), c15.FuturesInputs(b, f))),
        replace(spec, folds=spec.folds[::-1]),
    )
    assert r == reverse
    assert b.terminal.positions[0].post_quantity == A / 8
    assert r.hourly[2].book.positions[0].pre_quantity == 0
    assert summary(r, "XSEC+B3").performance.additive_cumulative_pnl == -A * FEE
    assert summary(r, "XSEC+B3", fold=12).performance.additive_cumulative_pnl == 0


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "pin",
        "scope",
        "owner",
        "source",
        "amount",
        "totals",
        "clock",
        "event",
    ],
)
def test_exact_join_rejects_inconsistent_inputs(fault):
    b, f = three_days()
    spec = c15.MetricSpec((binding(b, f),))
    step = f.steps[23]
    p = step.positions[0]
    if fault == "missing":
        f = replace(f, steps=f.steps[:-1])
    elif fault == "duplicate":
        f = replace(f, steps=(f.steps[1], *f.steps[1:]))
    elif fault == "pin":
        f = replace(f, market_tape_sha256="a" * 64)
    elif fault == "scope":
        f = replace(f, schedule=replace(f.schedule, fold=3))
    elif fault == "owner":
        step = replace(step, positions=(replace(p, carried_notional=2 * A), *step.positions[1:]))
    elif fault == "source":
        step = replace(
            step,
            positions=(
                replace(p, interval=replace(p.interval, source_id="other")),
                *step.positions[1:],
            ),
        )
    elif fault == "amount":
        step = replace(step, positions=(replace(p, observed_cashflow=2 * A), *step.positions[1:]))
    elif fault == "totals":
        step = replace(step, totals=replace(step.totals, event_count=90))
    elif fault == "clock":
        step = replace(step, settlement_end=step.settlement_end + MS)
    elif fault == "event":
        step = replace(
            step, positions=(replace(p, settlements=p.settlements * 2), *step.positions[1:])
        )
    if step != f.steps[23]:
        f = replace(f, steps=(*f.steps[:23], step, *f.steps[24:]))
    with pytest.raises(ValueError):
        c15.evaluate(c15.LedgerFrame((c15.FuturesInputs(b, f),)), spec)


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "wrong-day", "pin", "unit", "convention"]
)
def test_trend_binding_fails_closed(fault):
    b, f = three_days()
    trend = spot([0.01, -0.02, 0.03])
    spec = c15.MetricSpec((binding(b, f),), trend.expected_sha256)
    if fault == "missing":
        trend = spot([0.01, -0.02])
        spec = replace(spec, expected_trend_sha256=trend.expected_sha256)
    elif fault == "wrong-day":
        trend = spot([0.01, -0.02, 0.03], start=START + 24 * HOUR)
        spec = replace(spec, expected_trend_sha256=trend.expected_sha256)
    elif fault == "pin":
        spec = replace(spec, expected_trend_sha256="b" * 64)
    with pytest.raises(ValueError):
        if fault == "duplicate":
            trend = replace(trend, rows=(trend.rows[0], *trend.rows))
        if fault == "unit":
            spec = replace(spec, unit="PERCENT")
        if fault == "convention":
            spec = replace(spec, return_convention="GEOMETRIC_CAGR")
        c15.evaluate(c15.LedgerFrame((c15.FuturesInputs(b, f),), trend), spec)


def test_scaled_fraction_returns_change_annual_net_even_when_sharpe_matches():
    b, f = three_days()
    resulting = [
        summary(
            evaluate(b, f, spot([scale * 0.01, scale * 0.02, scale * -0.01])), "TREND"
        ).performance
        for scale in (1, 5)
    ]
    light, heavy = resulting
    assert light.sharpe == pytest.approx(heavy.sharpe)
    assert heavy.annualized_arithmetic_return == pytest.approx(
        5 * light.annualized_arithmetic_return
    )
    assert light.annualized_arithmetic_return == pytest.approx(365 * 0.02 / 3)


@pytest.mark.parametrize(
    "fault", ["missing-fold", "duplicate-fold", "overlap-day", "duplicate-pin"]
)
def test_futures_calendar_scope(fault):
    b = book_for([(0,)], [(8,)], start=START, fold=4)
    b2 = book_for([(0,)], [(8,)], start=START + HOUR, fold=6)
    f, f2 = settle(b), settle(b2)
    parts = (c15.FuturesInputs(b, f), c15.FuturesInputs(b2, f2))
    pins = (binding(b, f), binding(b2, f2))
    if fault == "missing-fold":
        parts = parts[:1]
        b2 = book_for([(0,)], [(8,)], start=START + 24 * HOUR, fold=6)
        pins = (pins[0], binding(b2, settle(b2)))
        error = "declared calendar"
    elif fault == "duplicate-fold":
        parts = (parts[0], parts[0])
        b2 = book_for([(0,)], [(8,)], start=START + 24 * HOUR, fold=6)
        pins = (pins[0], binding(b2, settle(b2)))
        error = "Duplicate C15 futures fold"
    elif fault == "duplicate-pin":
        pins = (pins[0], pins[0])
        error = "Duplicate C15 fold binding"
    else:
        error = "overlap in UTC daily keys"
    with pytest.raises(ValueError, match=error):
        c15.evaluate(c15.LedgerFrame(parts), c15.MetricSpec(pins))


def test_trend_pins_bind_values_and_source_but_allow_permutations():
    b, f = three_days()
    trend = spot([0.01, -0.02, 0.03])
    report = evaluate(b, f, trend)
    assert report == evaluate(b, f, replace(trend, rows=trend.rows[::-1]))
    with pytest.raises(ValueError, match="logical digest"):
        replace(trend, source_id="alternate-trend")
    with pytest.raises(ValueError, match="logical digest"):
        replace(trend, rows=(replace(trend.rows[0], net_return=0.04), *trend.rows[1:]))
    with pytest.raises(ValueError, match="daily keys"):
        evaluate(b, f, spot([0.01, -0.02, 0.03, 0.04]))
    assert (
        summary(report, "TREND").performance.max_drawdown_compounded
        != summary(report, "XSEC+B3+TREND PRODUCT").performance.max_drawdown_compounded
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True])
def test_trend_rejects_non_binary64_input(value):
    with pytest.raises(ValueError, match="finite binary64"):
        spot([value])


@pytest.mark.parametrize("fault", ["clock", "missing", "duplicate-symbol", "quantity"])
def test_reject_malformed_c13_side_of_the_join(fault):
    b, f = three_days()
    pin = binding(b, f)
    s = b.steps[23]
    if fault == "missing":
        b = replace(b, steps=b.steps[:-1])
    else:
        if fault == "clock":
            s = replace(s, use_at=s.use_at - MS)
        if fault == "duplicate-symbol":
            s = replace(s, positions=(s.positions[0], s.positions[0]))
        if fault == "quantity":
            s = replace(s, positions=(replace(s.positions[0], pre_quantity=0.0), s.positions[1]))
        b = replace(b, steps=(*b.steps[:23], s, *b.steps[24:]))
    with pytest.raises(ValueError):
        c15.evaluate(c15.LedgerFrame((c15.FuturesInputs(b, f),)), c15.MetricSpec((pin,)))


def test_flat_unknown_stays_unknown_without_removing_complete_product():
    b = book_for([(0,)] * 24, [(8,)] * 24, start=START)
    f = settle(b, statuses={(START, "A"): c14.FundingCoverage.UNKNOWN})
    r = evaluate(b, f, spot([0.01]))
    day = r.daily[0]
    assert day.futures.unknown_intervals == 1
    assert day.futures.unknown_exposed_intervals == 0
    assert day.complete_result == 0
    assert day.product_complete == pytest.approx(0.330392 * 0.01)
    assert summary(r, "XSEC+B3+TREND PRODUCT").key.funding == "COMPLETE_FUNDING"
