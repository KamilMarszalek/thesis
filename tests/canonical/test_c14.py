from dataclasses import replace
from decimal import Decimal, localcontext

import pandas as pd
import pytest

from crypto_quant.accounting.funding import funding_events as c14
from crypto_quant.execution.book_replay import (
    DesiredRow,
    MarketRow,
    SourceAvailability,
    desired_stream_sha256,
    market_tape_sha256,
    replay,
)
from crypto_quant.portfolio.sleeves.persistence import HOUR, FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256

START = pd.Timestamp("2032-02-03T00:00:00Z")
MS = pd.Timedelta(milliseconds=1)
NS = pd.Timedelta(nanoseconds=1)
A = 1 / 1024
PROVENANCE = "a" * 64


def c13_inputs(weights, prices, start=START, fold=7):
    schedule = FoldSchedule(fold, start, start + len(prices) * HOUR)
    sources = {symbol: f"synthetic.perpetual:{symbol}" for symbol in ("A", "B")[: len(prices[0])]}
    desired, market = [], []
    for u, targets, closes in zip(schedule.grid, weights, prices, strict=True):
        for (symbol, source), weight, close in zip(sources.items(), targets, closes, strict=True):
            desired.append(
                DesiredRow(
                    fold,
                    u,
                    symbol,
                    source,
                    CAUSAL_TIE_POLICY_ID,
                    CAUSAL_TIE_POLICY_SHA256,
                    u,
                    u + HOUR,
                    weight,
                    "XSEC+B3",
                )
            )
            market.append(
                MarketRow(
                    fold,
                    u,
                    symbol,
                    source,
                    close,
                    close is not None,
                    u + HOUR,
                    SourceAvailability.VERIFIED,
                )
            )
    return schedule, desired, market, sources


def run_c13(schedule, desired, market, sources):
    return replay(
        schedule,
        desired,
        market,
        sources=sources,
        expected_tape_sha256=market_tape_sha256(market),
        expected_desired_sha256=desired_stream_sha256(desired),
    )


def book_for(weights, prices, start=START, fold=7):
    return run_c13(*c13_inputs(weights, prices, start, fold))


def inputs(book, events=None, statuses=None):
    events = events or {}
    statuses = statuses or {}
    instruments = tuple(
        c14.FundingInstrument(
            p.symbol,
            p.source_id,
            f"funding:{p.symbol}",
            f"epoch:{p.symbol}",
            book.schedule.start - HOUR,
            book.schedule.end_exclusive,
        )
        for p in book.steps[0].positions
    )
    rows = []
    for step in book.steps:
        for p in step.positions:
            source, epoch = f"funding:{p.symbol}", f"epoch:{p.symbol}"
            right = step.timestamp + HOUR - MS
            status = statuses.get((step.timestamp, p.symbol), c14.FundingCoverage.COMPLETE)
            receipt = (
                None
                if status is c14.FundingCoverage.UNKNOWN
                else c14.FundingReceipt(PROVENANCE, right + HOUR)
            )
            settlements = tuple(
                c14.FundingEvent(
                    book.schedule.fold,
                    p.symbol,
                    source,
                    epoch,
                    instant,
                    rate,
                    c14.FundingReceipt(PROVENANCE, instant + HOUR),
                )
                for instant, rate in events.get((step.timestamp, p.symbol), ())
            )
            rows.append(
                c14.FundingInterval(
                    book.schedule.fold,
                    step.timestamp,
                    p.symbol,
                    source,
                    epoch,
                    status,
                    receipt,
                    settlements,
                )
            )
    return instruments, tuple(rows)


def funding_tape(book, data, *, expected=None):
    instruments, rows = data
    if expected is None:
        expected = c14.funding_tape_sha256(book.schedule, book.tape_sha256, instruments, rows)
    return c14.FundingEvents(book.schedule, book.tape_sha256, instruments, rows, expected)


def settle(book, events=None, statuses=None):
    return c14.canonical_funding(book, funding_tape(book, inputs(book, events, statuses)))


@pytest.mark.parametrize(
    ("position", "rate", "cash"),
    [
        (A, 0.125, -1 / 8192),
        (-A, 0.125, 1 / 8192),
        (A, -0.125, 1 / 8192),
        (-A, -0.125, -1 / 8192),
        (A, 0.0, 0.0),
    ],
)
def test_signed_settlement_uses_carried_notional(position, rate, cash):
    book = book_for([(position,), (2 * position,)], [(8,), (16,)])
    u = START + HOUR
    event_time = u + 22 * NS
    result = settle(book, {(u, "A"): [(event_time, rate)]})
    (cell,) = result.steps[1].positions
    (event,) = cell.settlements
    assert event.event.timestamp == event_time
    assert event.event.rate == rate
    assert cell.carried_notional == position
    assert event.cashflow == cell.observed_cashflow == cash
    assert result.totals.event_count == 1
    assert result.totals.observed_cashflow == result.totals.complete_cashflow == cash


def test_hand_derived_shared_book_and_decimal_oracle():
    book = book_for(
        [(A, -A / 2), (A, -A / 4), (0, 0), (0, A / 2), (0, A)],
        [(8, 16), (16, 8), (None, 16), (None, 32), (None, 64)],
    )
    u0, u1, u2, u3, u4 = book.schedule.grid
    event_spec = {
        (u0, "A"): [(u1 - MS, 0.02)],
        (u1, "A"): [(u1 - MS + NS, 0.01), (u2 - MS, 0.02)],
        (u1, "B"): [(u1 + 19 * MS, -0.02)],
        (u2, "A"): [(u3 - MS, 0.04)],
        (u3, "B"): [(u3 + 4 * MS, 0.05)],
        (u4, "B"): [(u4 + HOUR - MS, -0.06)],
    }
    snapshot = tuple((s.positions, s.fee, s.cost, s.turnover, s.price_pnl) for s in book.steps)
    observed = settle(
        book,
        event_spec,
        {
            (u2, "B"): c14.FundingCoverage.INTERNAL_GAP,
            (u3, "A"): c14.FundingCoverage.UNKNOWN,
        },
    )
    assert len(observed.steps) == 5
    assert book.steps[2].forced_exits == 1
    assert book.steps[2].positions[0].post_quantity == 0
    assert book.steps[2].positions[1].post_quantity == 0
    assert book.terminal.positions[1].post_quantity == A / 64
    assert observed.steps[1].settlement_end == u2 - MS
    assert observed.steps[1].settlement_end != book.steps[1].use_at

    with localcontext() as ctx:
        ctx.prec = 50
        # Independent quantities and prior marks implied by hand-derived trades.
        unit = Decimal(1) / 1024
        owners = ((0, 0), (unit, -unit / 2), (unit, -unit / 4), (0, 0), (0, unit / 2))
        event_ledger = {
            (i, symbol): [-Decimal(owners[i][j]) * Decimal(str(rate)) for _, rate in events]
            for i, u in enumerate((u0, u1, u2, u3, u4))
            for j, symbol in enumerate(("A", "B"))
            if (events := event_spec.get((u, symbol)))
        }
        hourly = [
            float(sum(sum(event_ledger.get((i, symbol), [])) for symbol in ("A", "B")))
            for i in range(5)
        ]
    assert [row.totals.observed_cashflow for row in observed.steps] == pytest.approx(
        hourly, abs=1e-19
    )
    for i, row in enumerate(observed.steps):
        for position in row.positions:
            expected = event_ledger.get((i, position.interval.symbol), [])
            assert [e.cashflow for e in position.settlements] == pytest.approx(
                [float(x) for x in expected], abs=1e-19
            )
        assert row.interval_method_cashflow == pytest.approx(hourly[i], abs=1e-19)

    assert observed.totals.observed_cashflow == pytest.approx(-0.05 * A, abs=1e-19)
    assert observed.totals.complete_cashflow is None
    assert observed.totals.event_count == 7
    assert observed.totals.covered_intervals == 8
    assert observed.totals.unknown_intervals == 2
    assert observed.totals.unknown_exposed_intervals == 1
    assert observed.totals.unknown_gross_notional == A / 4
    assert observed.steps[2].totals.funding_fully_known is False
    assert observed.steps[3].totals.funding_fully_known is True
    assert observed.steps[3].totals.unknown_intervals == 1
    assert observed.steps[0].positions[1].settlements == ()
    assert observed.steps[0].positions[1].observed_cashflow == 0
    assert snapshot == tuple(
        (s.positions, s.fee, s.cost, s.turnover, s.price_pnl) for s in book.steps
    )


@pytest.mark.parametrize(
    "coverage",
    [
        "UNKNOWN",
        "UNKNOWN_START",
        "INTERNAL_GAP",
        "UNKNOWN_END",
        "NO_ARCHIVE",
    ],
)
@pytest.mark.parametrize("weight", [0.0, A])
def test_no_events_requires_explicit_completeness(coverage, weight):
    book = book_for([(weight,), (weight,)], [(8,), (8,)])
    u = START + HOUR
    status = c14.FundingCoverage[coverage]
    statuses = {(u, "A"): status}
    if status in (c14.FundingCoverage.UNKNOWN_START, c14.FundingCoverage.NO_ARCHIVE):
        statuses[START, "A"] = status
    result = settle(book, statuses=statuses)
    row = result.steps[1]
    assert row.positions[0].interval.coverage.value == coverage
    assert row.positions[0].complete_cashflow is None
    assert row.totals.observed_cashflow == 0
    assert row.totals.event_count == 0
    assert row.totals.covered_intervals == 0
    assert row.totals.unknown_intervals == 1
    assert row.totals.funding_fully_known == (weight == 0)
    assert row.totals.complete_cashflow == (0.0 if weight == 0 else None)
    assert row.totals.unknown_gross_notional == weight


def test_exact_open_left_closed_right_and_no_double_count():
    book = book_for([(A,), (0,), (0,)], [(8,), (8,), (8,)])
    u0, u1, u2 = book.schedule.grid
    right = u2 - MS
    tape = funding_tape(
        book,
        inputs(
            book,
            {
                (u0, "A"): [(u1 - MS, 0.1)],
                (u1, "A"): [(u1 - MS + NS, 0.1), (right, 0.2)],
                (u2, "A"): [(right + NS, 0.3), (u2, 0.4)],
            },
        ),
    )
    assert [e.timestamp for e in tape.events_between("A", u1 - MS, right)] == [u1 - MS + NS, right]
    assert [e.timestamp for e in tape.events_between("A", right, right + HOUR)] == [right + NS, u2]
    result = c14.canonical_funding(book, tape)
    assert [s.totals.event_count for s in result.steps] == [1, 2, 2]
    assert [s.totals.observed_cashflow for s in result.steps] == pytest.approx([0, -0.3 * A, 0])
    assert book.steps[1].positions[0].post_quantity == 0


def test_next_fold_starts_flat_and_terminal_edge_is_last():
    first = book_for([(A,)], [(8,)])
    second = book_for([(A,)], [(8,)], start=START + HOUR, fold=8)
    right = first.terminal.use_at - MS
    following = right + NS
    result = settle(second, {(second.schedule.start, "A"): [(following, 0.1)]})
    assert first.terminal.positions[0].post_quantity != 0
    assert result.steps[0].positions[0].carried_notional == 0
    assert result.totals.observed_cashflow == 0
    assert len(result.steps) == 1
    with pytest.raises(ValueError, match="interval"):
        settle(second, {(second.schedule.start, "A"): [(right, 0.1)]})
    with pytest.raises(ValueError, match="interval"):
        settle(first, {(first.schedule.start, "A"): [(following, 0.1)]})


def test_keyed_outer_rows_and_roster_can_be_permuted():
    book = book_for([(A, -A), (A, -A)], [(8, 8), (16, 8)])
    data = inputs(book, {(START + HOUR, "B"): [(START + HOUR + NS, 0.125)]})
    initial = funding_tape(book, data)
    permuted = funding_tape(book, (data[0][::-1], data[1][::-1]), expected=initial.expected_sha256)
    assert c14.canonical_funding(book, initial) == c14.canonical_funding(book, permuted)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"fold": 8}, "fold"),
        ({"symbol": "OTHER"}, "symbol"),
        ({"source_id": "funding:other"}, "source"),
        ({"epoch_id": "other-epoch"}, "epoch"),
        ({"timestamp": START.tz_localize(None)}, "UTC"),
        ({"timestamp": START + NS}, "hour"),
        ({"coverage": "COMPLETE"}, "coverage"),
        ({"receipt": None}, "receipt"),
    ],
)
def test_rejects_invalid_interval(edit, message):
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book)
    with pytest.raises(ValueError, match=message):
        funding_tape(book, (instruments, (replace(rows[0], **edit),)))


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"fold": 8}, "fold"),
        ({"symbol": "OTHER"}, "symbol"),
        ({"source_id": "funding:other"}, "source"),
        ({"epoch_id": "other-epoch"}, "epoch"),
        ({"timestamp": pd.NaT}, "UTC"),
        ({"timestamp": START.tz_convert("Europe/Warsaw")}, "UTC"),
        ({"timestamp": START - MS}, "interval"),
        ({"timestamp": START + HOUR - MS + NS}, "interval"),
        ({"rate": float("nan")}, "finite"),
        ({"rate": float("inf")}, "finite"),
        ({"rate": True}, "finite"),
        ({"receipt": None}, "receipt"),
    ],
)
def test_rejects_invalid_event(edit, message):
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book, {(START, "A"): [(START + NS, 0.1)]})
    (event,) = rows[0].events
    with pytest.raises(ValueError, match=message):
        funding_tape(book, (instruments, (replace(rows[0], events=(replace(event, **edit),)),)))


def test_rejects_duplicate_conflicting_and_out_of_order_event_sequences():
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book, {(START, "A"): [(START + NS, 0.1), (START + 2 * NS, 0.2)]})
    a, b = rows[0].events
    for events in ((a, a), (a, replace(a, rate=0.2)), (b, a)):
        with pytest.raises(ValueError, match="duplicate|order"):
            funding_tape(book, (instruments, (replace(rows[0], events=events),)))


def test_rejects_missing_and_duplicate_intervals():
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book)
    with pytest.raises(ValueError, match="missing"):
        funding_tape(book, (instruments, ()))
    with pytest.raises(ValueError, match="duplicate"):
        funding_tape(book, (instruments, rows + rows))


@pytest.mark.parametrize(
    ("first", "second"),
    [("NO_ARCHIVE", "COMPLETE"), ("COMPLETE", "UNKNOWN_START"), ("UNKNOWN_END", "INTERNAL_GAP")],
)
def test_rejects_inconsistent_archive_coverage_sequence(first, second):
    book = book_for([(A,), (A,)], [(8,), (8,)])
    statuses = {
        (START, "A"): c14.FundingCoverage[first],
        (START + HOUR, "A"): c14.FundingCoverage[second],
    }
    with pytest.raises(ValueError, match="coverage"):
        settle(book, statuses=statuses)


def test_rejects_bad_epoch_bound_or_unsupported_market_mapping():
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book)
    (binding,) = instruments
    for edit in ({"epoch_start": START}, {"epoch_end_exclusive": START + HOUR - MS}):
        with pytest.raises(ValueError, match="epoch"):
            funding_tape(book, ((replace(binding, **edit),), rows))
    tape = funding_tape(book, ((replace(binding, market_source_id="synthetic.spot:A"),), rows))
    with pytest.raises(ValueError, match="market"):
        c14.canonical_funding(book, tape)


def test_rejects_complete_without_evidence_and_inconsistent_receipts():
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book, {(START, "A"): [(START + NS, 0.1)]})
    (row,) = rows
    (event,) = row.events
    for changed in (
        replace(row, receipt=c14.FundingReceipt(PROVENANCE, START)),
        replace(row, receipt=c14.FundingReceipt("unverified", row.receipt.received_at)),
        replace(row, coverage=c14.FundingCoverage.NO_ARCHIVE),
        replace(row, events=(replace(event, receipt=c14.FundingReceipt(PROVENANCE, START)),)),
        replace(
            row,
            events=(
                replace(
                    event, receipt=c14.FundingReceipt(PROVENANCE, row.receipt.received_at + NS)
                ),
            ),
        ),
    ):
        with pytest.raises(ValueError, match="receipt|coverage"):
            funding_tape(book, (instruments, (changed,)))


def test_rejects_relabeling_against_trusted_tape_pin():
    book = book_for([(A,)], [(8,)])
    instruments, rows = inputs(book, {(START, "A"): [(START + NS, 0.1)]})
    tape = funding_tape(book, (instruments, rows))
    (row,) = rows
    (event,) = row.events
    with pytest.raises(ValueError, match="digest"):
        funding_tape(
            book,
            (instruments, (replace(row, events=(replace(event, rate=0.2),)),)),
            expected=tape.expected_sha256,
        )
    changed_book = book_for([(A,)], [(9,)])
    with pytest.raises(ValueError, match="market tape"):
        c14.canonical_funding(changed_book, tape)


def test_rejects_unknown_market_availability_at_c13_boundary():
    schedule, desired, market, sources = c13_inputs([(A,)], [(8,)])
    market[0] = replace(market[0], availability=SourceAvailability.UNKNOWN)
    with pytest.raises(ValueError, match="availability"):
        run_c13(schedule, desired, market, sources)


def test_rejects_incompatible_clock_or_broken_inventory_continuity():
    book = book_for([(A,), (A,)], [(8,), (16,)])
    tape = funding_tape(book, inputs(book))
    a, b = book.steps
    with pytest.raises(ValueError, match="clock"):
        c14.canonical_funding(replace(book, steps=(a, replace(b, use_at=b.use_at - MS))), tape)
    (position,) = b.positions
    wrong = replace(b, positions=(replace(position, previous_mark=16),))
    with pytest.raises(ValueError, match="carry"):
        c14.canonical_funding(replace(book, steps=(a, wrong)), tape)


def test_overflow_does_not_publish_a_funding_total():
    book = book_for([(A,), (A,), (A,)], [(1,), (1024,), (1024,)])
    u = START + 2 * HOUR
    with pytest.raises(ValueError, match="finite"):
        settle(book, {(u, "A"): [(u + NS, 1e308), (u + 2 * NS, 1e308)]})


def test_material_event_interval_discrepancy_is_rejected():
    book = book_for([(A,), (A,)], [(8,), (8,)])
    u = START + HOUR
    # The event walk loses the middle term while independently summing rates retains it.
    events = {(u, "A"): [(u + NS, 1e20), (u + 2 * NS, 1.0), (u + 3 * NS, -1e20)]}
    with pytest.raises(ValueError, match="methods disagree"):
        settle(book, events)
