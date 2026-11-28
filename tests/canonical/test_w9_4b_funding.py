"""Synthetic qualification of authenticated C13/C14 funding and C15 summaries."""

import sqlite3
from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest

from crypto_quant.accounting.funding.funding_events import canonical_funding
from crypto_quant.accounting.funding.verified_funding import (
    CoverageState,
    CoverageWitness,
    FundingObservation,
    FundingScope,
    canonical_verified_funding,
)
from crypto_quant.evaluation.xsec_metrics import summarize_verified_futures
from crypto_quant.execution.book_replay import (
    DesiredRow,
    MarketRow,
    SourceAvailability,
    VerifiedBookAdmission,
    desired_stream_sha256,
    market_tape_sha256,
    replay,
    replay_verified,
)
from crypto_quant.execution.instruments import (
    InstrumentCatalog,
    InstrumentIdentity,
    InstrumentMapping,
    InstrumentMetadata,
    InstrumentRoute,
    MarketClass,
    Payoff,
    QuantityUnit,
)
from crypto_quant.portfolio.sleeves.persistence import HOUR, FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    LedgerIntegrityError,
    observation_payload,
)

START = pd.Timestamp("2041-01-02T00:00:00Z")
TICK = pd.Timedelta(1, unit="ns")
BEFORE = START - 2 * HOUR
EVIDENCE = sha256(b"synthetic query proof and terms").hexdigest()
RETRIEVAL = "synthetic/full-lifecycle-query"
CATALOG = "synthetic/catalog"


def capture(ledger, payload, at):
    return ledger.capture((Delivery(payload, at, at),))[0]


def catalog_delivery(row, revision=0):
    return observation_payload(
        ObservationKey(CATALOG, row.scope_id, BEFORE),
        f"revision-{revision}",
        revision,
        (row.record_id,),
        MeasurementKind.POINT,
    )


def book_fixture(tmp_path, weights=(0.001, -0.001, 0.0, 0.0), *, prices=None):
    ledger = CaptureLedger(
        tmp_path / "receipts.sqlite", CaptureTrust("funding", "clock", b"f" * 32)
    )
    identity = InstrumentIdentity("TEST-X", MarketClass.LINEAR_PERPETUAL, "AXDUSD", "epoch-1")
    terms = InstrumentMetadata(
        identity,
        "test-native-id",
        "AXD",
        "USD",
        "USD",
        "USD",
        1.0,
        QuantityUnit.BASE_ASSET,
        Payoff.LINEAR,
        START - HOUR,
        START + 10 * HOUR,
        START - HOUR,
        START + 10 * HOUR,
        "market/AXD",
        "funding/AXD",
        EVIDENCE,
    )
    route = InstrumentMapping(
        identity.instrument_id,
        identity.instrument_id,
        terms.record_id,
        terms.record_id,
        terms.valid_from,
        terms.valid_to,
        EVIDENCE,
    )
    for row in (terms, route):
        capture(ledger, catalog_delivery(row), BEFORE)
    schedule = FoldSchedule(3, START, START + len(weights) * HOUR)
    sources = {identity.symbol: terms.market_source_id}
    desired = []
    tape = []
    if prices is None:
        prices = (100.0,) * len(weights)
    for hour, weight, price in zip(schedule.grid, weights, prices, strict=True):
        use = hour + HOUR
        desired.append(
            DesiredRow(
                schedule.fold,
                hour,
                identity.symbol,
                terms.market_source_id,
                CAUSAL_TIE_POLICY_ID,
                CAUSAL_TIE_POLICY_SHA256,
                hour,
                use,
                weight,
                "XSEC+B3",
            )
        )
        tape.append(
            MarketRow(
                schedule.fold,
                hour,
                identity.symbol,
                terms.market_source_id,
                price,
                price is not None,
                use,
                SourceAvailability.VERIFIED,
            )
        )
        capture(
            ledger,
            observation_payload(
                ObservationKey(
                    terms.market_source_id, identity.instrument_id, use - pd.Timedelta(1, unit="ms")
                ),
                "close",
                0,
                ("ABSENT",) if price is None else price,
                MeasurementKind.POINT,
            ),
            use,
        )
    old = ledger.seal(schedule.end_exclusive)
    catalog = InstrumentCatalog(ledger.open_snapshot(old), CATALOG, (terms, route))
    kwargs = dict(
        sources=sources,
        expected_tape_sha256=market_tape_sha256(tape),
        expected_desired_sha256=desired_stream_sha256(desired),
    )
    legacy = replay(schedule, desired, tape, **kwargs)
    book = replay_verified(
        schedule,
        desired,
        tape,
        **kwargs,
        admission=VerifiedBookAdmission(
            catalog, {identity.symbol: InstrumentRoute(identity)}, "USD"
        ),
    )
    scope = FundingScope(identity.instrument_id, terms.funding_source_id, RETRIEVAL)
    return ledger, terms, route, book, legacy, old, scope


@pytest.fixture
def fixture(tmp_path):
    return book_fixture(tmp_path)


def event(terms, at, rate=0.01, price=125.0, provider="event-1"):
    identity = terms.identity
    return FundingObservation(
        identity.instrument_id,
        identity.venue,
        identity.lifecycle_id,
        at,
        provider,
        rate,
        terms.settlement_asset,
        terms.record_id,
        at,
        price,
    )


def witness(scope, start, *events):
    return CoverageWitness(
        scope.scope_id,
        start,
        start + HOUR,
        tuple(sorted(e.event_id for e in events)),
        EVIDENCE,
        "complete only for this synthetic lifecycle query",
    )


def funding(fixture, cutoff, *, book=None, pin=None, records=None, checkpoint=None):
    ledger, terms, route, accepted, _, _, _ = fixture
    chosen = accepted if book is None else book
    snapshot = ledger.open_snapshot(checkpoint or ledger.seal(cutoff))
    catalog = InstrumentCatalog(snapshot, CATALOG, (terms, route) if records is None else records)
    return canonical_verified_funding(
        chosen,
        catalog=catalog,
        retrieval_scope=RETRIEVAL,
        cutoff=cutoff,
        expected_book_sha256=accepted.instrument_sha256 if pin is None else pin,
    )


def summarize(result):
    return summarize_verified_futures(result, expected_settlement_sha256=result.settlement_sha256)


def test_boundary_signs_off_grid_reversal_and_flat(fixture):
    ledger, terms, _, book, legacy, _, scope = fixture
    later = START + 5 * HOUR
    events = (
        event(terms, START + HOUR, 0.04, 120.0, "opening-flat"),
        event(terms, START + HOUR + TICK, 0.01, 125.0, "long-positive"),
        event(terms, START + HOUR + pd.Timedelta(minutes=19), -0.02, 125.0, "long-negative"),
        event(terms, START + 2 * HOUR, 0.01, 100.0, "reversal-still-long"),
        event(terms, START + 2 * HOUR + TICK, 0.02, 150.0, "short-positive"),
        event(terms, START + 3 * HOUR, -0.01, 110.0, "close-still-short"),
        event(terms, START + 3 * HOUR + TICK, 0.0, 111.0, "zero-on-flat"),
    )
    for row in events:
        capture(ledger, row.payload(scope, "revision-0", 0), later)
    for hour, selected in zip(
        book.schedule.grid, (events[:1], events[1:4], events[4:6], events[6:]), strict=True
    ):
        capture(ledger, witness(scope, hour, *selected).payload(scope, "revision-0", 0), later)
    result = funding(fixture, later)
    assert legacy.steps == book.steps
    cells = tuple(step.positions[0] for step in result.steps)
    assert [c.coverage for c in cells] == [CoverageState.COMPLETE] * 4
    entries = [s for cell in cells for s in cell.settlements]
    assert [s.quantity for s in entries] == pytest.approx(
        [0, 0.00001, 0.00001, 0.00001, -0.00001, -0.00001, 0]
    )
    assert [s.cashflow for s in entries] == pytest.approx(
        [0, -0.0000125, 0.000025, -0.00001, 0.00003, -0.000011, 0],
        abs=1e-15,
    )
    assert [s.event.provider_event_id for s in entries] == [row.provider_event_id for row in events]
    assert result.totals.observed_cashflow == pytest.approx(0.0000215)
    assert result.totals.complete_cashflow == result.totals.observed_cashflow
    account = summarize(result)
    # Three trades of 0.001, 0.002 and 0.001 at the frozen 0.15% turnover fee.
    assert account.complete_net == pytest.approx(0.0000155)
    assert account.partial_observed_net == account.complete_net


def test_absence_partial_and_flat_unknown_are_distinct(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    zero = event(terms, START + 2 * HOUR, 0.0)
    known = event(terms, START + 3 * HOUR, 0.01, provider="known-short")
    capture(ledger, zero.payload(scope, "original", 0), cutoff)
    capture(ledger, known.payload(scope, "original", 0), cutoff)
    capture(ledger, witness(scope, START).payload(scope, "original", 0), cutoff)
    capture(ledger, witness(scope, START + HOUR, zero).payload(scope, "original", 0), cutoff)
    result = funding(fixture, cutoff)
    cells = tuple(step.positions[0] for step in result.steps)
    assert [c.coverage for c in cells] == [
        CoverageState.VERIFIED_ABSENCE,
        CoverageState.COMPLETE,
        CoverageState.UNKNOWN,
        CoverageState.UNKNOWN,
    ]
    assert cells[0].settlements == ()
    assert cells[1].settlements[0].cashflow == 0
    assert cells[2].settlements[0].cashflow == pytest.approx(0.0000125)
    assert cells[2].quantity != 0 and cells[3].quantity == 0
    assert result.totals.unknown_intervals == 2
    assert result.totals.unknown_exposed_intervals == 1
    assert result.totals.unknown_gross_notional == pytest.approx(0.001)
    assert result.totals.complete_cashflow is None
    assert result.totals.observed_cashflow == pytest.approx(0.0000125)
    assert summarize(result).complete_net is None
    assert summarize(result).partial_observed_net == pytest.approx(0.0000065)


def test_flat_book_financially_complete_without_provider_coverage(tmp_path):
    case = book_fixture(tmp_path, (0.0,))
    result = funding(case, START + HOUR, checkpoint=case[-2])
    assert result.totals.unknown_intervals == 1
    assert result.totals.unknown_exposed_intervals == 0
    assert result.totals.complete_cashflow == 0
    assert summarize(result).complete_net == 0


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"venue": "FAKE"}, "instrument"),
        ({"lifecycle_id": "relisted"}, "instrument"),
        ({"instrument_id": "other"}, "instrument"),
        ({"settlement_asset": "EUR"}, "settlement currency"),
        ({"specification_id": "bad-spec"}, "specification"),
        ({"settlement_price": 0.0}, "valuation"),
        ({"settlement_price": float("nan")}, "finite"),
        ({"rate": float("inf")}, "finite"),
        ({"valuation_at": START + 3 * HOUR}, "valuation"),
    ],
)
def test_bad_event_is_rejected(fixture, update, error):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    with pytest.raises(ValueError, match=error):
        row = replace(event(terms, START + 2 * HOUR), **update)
        capture(ledger, row.payload(scope, "original", 0), cutoff)
        funding(fixture, cutoff)


def test_missing_corrupted_or_mismatched_receipt(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    row = event(terms, START + 2 * HOUR)
    capture(ledger, witness(scope, START + HOUR, row).payload(scope, "original", 0), cutoff)
    with pytest.raises(ValueError, match="coverage witness"):
        funding(fixture, cutoff)
    sealed = ledger.seal(cutoff)
    with sqlite3.connect(ledger.path) as db:
        db.execute("UPDATE journal SET tag = ? WHERE position = ?", (b"bad", sealed.position - 1))
    with pytest.raises(LedgerIntegrityError):
        funding(fixture, cutoff, checkpoint=sealed)


def test_duplicates_and_conflicting_witness(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    time = START + 2 * HOUR
    cutoff = START + 5 * HOUR
    row = event(terms, time)
    original = row.payload(scope, "original", 0)
    seen = capture(ledger, original, cutoff)
    assert capture(ledger, original, cutoff) == seen
    with pytest.raises(ValueError, match="Conflicting"):
        capture(ledger, replace(row, rate=0.3).payload(scope, "original", 0), cutoff)
    capture(
        ledger,
        replace(row, settlement_at=time - TICK, valuation_at=time - TICK).payload(
            scope, "original", 0
        ),
        cutoff,
    )
    with pytest.raises(ValueError, match="Duplicate provider"):
        funding(fixture, cutoff)


def test_coverage_must_match_exact_cell_and_event_roster(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    row = event(terms, START + HOUR + TICK)
    capture(ledger, row.payload(scope, "original", 0), cutoff)
    claim = replace(witness(scope, START + HOUR), start_exclusive=START + TICK)
    capture(ledger, claim.payload(scope, "original", 0), cutoff)
    with pytest.raises(ValueError, match="exact C13 interval"):
        funding(fixture, cutoff)


def test_late_corrections_do_not_rewrite_earlier_book_or_accounting(fixture):
    ledger, terms, _, book, _, old_checkpoint, scope = fixture
    cutoff = START + 5 * HOUR
    before = funding(fixture, book.schedule.end_exclusive, checkpoint=old_checkpoint)
    row = event(terms, START + 2 * HOUR, 0.01)
    capture(ledger, row.payload(scope, "original", 0), cutoff)
    capture(ledger, witness(scope, START + HOUR, row).payload(scope, "original", 0), cutoff)
    first = funding(fixture, cutoff)
    correction = replace(row, rate=-0.03)
    capture(ledger, correction.payload(scope, "corrected", 1), cutoff + TICK)
    newest = ledger.seal(cutoff + TICK)
    after = funding(fixture, cutoff + TICK, checkpoint=newest)
    assert after.book == first.book == before.book == book
    assert funding(fixture, cutoff, checkpoint=newest).settlement_sha256 == first.settlement_sha256
    assert (
        funding(fixture, book.schedule.end_exclusive, checkpoint=newest).settlement_sha256
        == before.settlement_sha256
    )
    assert before.totals.observed_cashflow == 0
    assert first.totals.observed_cashflow == pytest.approx(-0.0000125)
    assert after.totals.observed_cashflow == pytest.approx(0.0000375)


def test_no_fallback_or_mutated_book(fixture):
    _, _, _, book, legacy, old, _ = fixture
    cutoff = book.schedule.end_exclusive
    with pytest.raises(ValueError, match="verified C13"):
        funding(fixture, cutoff, book=legacy, checkpoint=old)
    with pytest.raises(ValueError, match="digest"):
        funding(fixture, cutoff, pin="0" * 64, checkpoint=old)
    altered = replace(book.steps[0].positions[0], post_quantity=1.0)
    damaged = replace(book, steps=(replace(book.steps[0], positions=(altered,)), *book.steps[1:]))
    with pytest.raises(ValueError, match="reconcile"):
        funding(fixture, cutoff, book=damaged, checkpoint=old)
    with pytest.raises(ValueError, match="W9.4B"):
        canonical_funding(book, None)


def test_initial_boundary_and_delisting_after_execution_capture(fixture):
    ledger, terms, route, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    outer = event(terms, START, provider="opening-before-fold")
    capture(ledger, outer.payload(scope, "original", 0), cutoff)
    assert funding(fixture, cutoff).totals.event_count == 0
    cut = START + 2 * HOUR
    correction = replace(terms, terminated_at=cut, valid_to=cut)
    relisted = replace(
        terms,
        identity=replace(terms.identity, lifecycle_id="epoch-2"),
        valid_from=cut,
        listed_at=cut,
    )
    capture(ledger, catalog_delivery(correction, 1), cutoff + TICK)
    capture(ledger, catalog_delivery(relisted), cutoff + TICK)
    with pytest.raises(ValueError, match="temporal coverage"):
        funding(fixture, cutoff + TICK, records=(terms, route, correction, relisted))


def test_future_uncertain_receipts_cannot_rewrite_fixed_cutoff(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    row = event(terms, START + 2 * HOUR)
    capture(ledger, row.payload(scope, "original", 0), cutoff)
    old = funding(fixture, cutoff)
    for key in (
        scope.event_key(row.settlement_at),
        scope.event_key(row.settlement_at + TICK),
        ObservationKey(CATALOG, "future-invalid-catalog-entry", START),
    ):
        capture(
            ledger,
            observation_payload(key, "uncertain", 1, None, MeasurementKind.UNKNOWN),
            cutoff + TICK,
        )
    newest = ledger.seal(cutoff + TICK)
    assert funding(fixture, cutoff, checkpoint=newest).settlement_sha256 == old.settlement_sha256
    with pytest.raises(ValueError, match="Unusable authenticated"):
        funding(fixture, cutoff + TICK, checkpoint=newest)


def test_reporting_pin_binds_coverage_and_price_cost_facts(fixture):
    _, _, _, book, _, old, _ = fixture
    result = funding(fixture, book.schedule.end_exclusive, checkpoint=old)
    second = result.steps[1]
    cell = second.positions[0]
    assert result.totals.unknown_exposed_intervals == 2
    assert summarize(result).complete_net is None
    changed = replace(second, positions=(replace(cell, coverage=CoverageState.COMPLETE),))
    altered_funding = replace(result, steps=(result.steps[0], changed, *result.steps[2:]))
    trade = replace(book.steps[0], price_pnl=100.0)
    altered_book = replace(result, book=replace(book, steps=(trade, *book.steps[1:])))
    third = result.steps[2]
    repartitioned = replace(
        result,
        steps=(
            result.steps[0],
            replace(second, positions=second.positions + third.positions),
            replace(third, positions=()),
            result.steps[-1],
        ),
    )
    for altered in (altered_funding, altered_book, repartitioned):
        with pytest.raises(ValueError, match="digest"):
            summarize_verified_futures(altered, expected_settlement_sha256=result.settlement_sha256)


def test_market_absence_forces_exit_only_after_same_time_funding(tmp_path):
    case = book_fixture(tmp_path, (0.001, 0.0, 0.0), prices=(100.0, None, 100.0))
    ledger, terms, _, book, _, _, scope = case
    cutoff = START + 4 * HOUR
    boundary = START + 2 * HOUR
    before = event(terms, boundary, provider="at-forced-exit")
    after = event(terms, boundary + TICK, provider="after-forced-exit")
    for row in (before, after):
        capture(ledger, row.payload(scope, "original", 0), cutoff)
    result = funding(case, cutoff)
    assert not book.steps[1].positions[0].price_valid
    assert book.steps[1].positions[0].post_quantity == 0
    assert result.steps[1].positions[0].settlements[0].cashflow == pytest.approx(-0.0000125)
    assert result.steps[2].positions[0].settlements[0].cashflow == 0


def test_late_event_conflicts_with_absence_until_witness_is_corrected(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    capture(ledger, witness(scope, START + HOUR).payload(scope, "original", 0), cutoff)
    first = funding(fixture, cutoff)
    row = event(terms, START + 2 * HOUR)
    capture(ledger, row.payload(scope, "original", 0), cutoff + TICK)
    with pytest.raises(ValueError, match="witness conflicts"):
        funding(fixture, cutoff + TICK)
    capture(
        ledger, witness(scope, START + HOUR, row).payload(scope, "corrected", 1), cutoff + 2 * TICK
    )
    newest = ledger.seal(cutoff + 2 * TICK)
    repaired = funding(fixture, cutoff + 2 * TICK, checkpoint=newest)
    assert repaired.steps[1].positions[0].coverage is CoverageState.COMPLETE
    assert funding(fixture, cutoff, checkpoint=newest).settlement_sha256 == first.settlement_sha256


def test_valuation_must_be_in_the_authentic_payload(fixture):
    ledger, terms, _, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    row = event(terms, START + 2 * HOUR)
    body = row._metadata()
    del body["price_hex"]
    from crypto_quant.provenance.contracts import canonical_metadata_bytes

    capture(
        ledger,
        observation_payload(
            scope.event_key(row.settlement_at),
            "original",
            0,
            (canonical_metadata_bytes(body).decode(),),
            MeasurementKind.POINT,
        ),
        cutoff,
    )
    with pytest.raises(ValueError, match="invalid authenticated event or valuation"):
        funding(fixture, cutoff)


@pytest.mark.parametrize("gap", [False, True])
def test_funding_requires_continuous_terms_and_selects_event_time_revision(fixture, gap):
    ledger, terms, route, _, _, _, scope = fixture
    cutoff = START + 5 * HOUR
    split = START + 2 * HOUR - TICK
    left = replace(terms, valid_to=split)
    right = replace(terms, valid_from=split + TICK if gap else split, evidence_sha256="1" * 64)
    capture(ledger, catalog_delivery(left, 1), cutoff)
    other_declaration = BEFORE + TICK
    capture(
        ledger,
        observation_payload(
            ObservationKey(CATALOG, terms.scope_id, other_declaration),
            "separate-effective-slice",
            0,
            (right.record_id,),
            MeasurementKind.POINT,
        ),
        cutoff,
    )
    events = (
        event(left, split - TICK, rate=0.02, provider="left-terms"),
        event(right, split, rate=0.03, provider="right-terms"),
    )
    for row in events:
        capture(ledger, row.payload(scope, "original", 0), cutoff)
    records = (terms, route, left, right)
    if gap:
        with pytest.raises(ValueError, match="temporal coverage"):
            funding(fixture, cutoff, records=records)
    else:
        result = funding(fixture, cutoff, records=records)
        entries = result.steps[1].positions[0].settlements
        assert [s.event.specification_id for s in entries] == [left.record_id, right.record_id]
        assert [s.quantity for s in entries] == pytest.approx([0.00001, 0.00001])
