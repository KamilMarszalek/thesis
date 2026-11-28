"""Synthetic W9.4A identities, capture clocks, mapping and canonical book admission."""

from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest

from crypto_quant.accounting.funding.funding_events import (
    FundingEvent,
    FundingReceipt,
    InstrumentFundingEvent,
    canonical_funding,
    require_funding_event_instrument,
)
from crypto_quant.execution.book_replay import (
    MarketRow,
    SourceAvailability,
    VerifiedBookAdmission,
    desired_from_c12,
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
from crypto_quant.portfolio.sleeves.xsec_weights import TargetWeights
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    observation_payload,
)

START = pd.Timestamp("2040-01-02T00:00:00Z")
CATALOG = "synthetic/catalog"
EVIDENCE = sha256(b"invented evidence").hexdigest()
BEFORE = START - 2 * HOUR


def metadata(market_class, *, venue="DEMO-X", symbol="QXZUSD", lifecycle="one", **overrides):
    spot = market_class is MarketClass.SPOT
    fields = {
        "identity": InstrumentIdentity(venue, market_class, symbol, lifecycle),
        "native_instrument_id": symbol,
        "base_asset": "QXZ",
        "quote_asset": "USD",
        "settlement_asset": None if spot else "USD",
        "margin_asset": None if spot else "USD",
        "multiplier": None if spot else 1.0,
        "quantity_unit": QuantityUnit.BASE_ASSET,
        "payoff": Payoff.NONE if spot else Payoff.LINEAR,
        "listed_at": START - HOUR,
        "terminated_at": START + 8 * HOUR,
        "valid_from": START - HOUR,
        "valid_to": START + 8 * HOUR,
        "market_source_id": f"{venue}/{market_class}/{symbol}/{lifecycle}",
        "funding_source_id": None if spot else f"{venue}/funding/{symbol}/{lifecycle}",
        "evidence_sha256": EVIDENCE,
    }
    return InstrumentMetadata(**(fields | overrides))


@pytest.fixture
def terms():
    spot = metadata(MarketClass.SPOT)
    perp = metadata(MarketClass.LINEAR_PERPETUAL)
    return spot, perp, mapping(spot, perp)


def mapping(spot, perp, **overrides):
    fields = {
        "signal_id": spot.identity.instrument_id,
        "execution_id": perp.identity.instrument_id,
        "signal_metadata_id": spot.record_id,
        "execution_metadata_id": perp.record_id,
        "valid_from": max(spot.valid_from, perp.valid_from),
        "valid_to": min(spot.valid_to, perp.valid_to),
        "evidence_sha256": EVIDENCE,
    }
    return InstrumentMapping(**(fields | overrides))


@pytest.fixture
def ledger(tmp_path):
    return CaptureLedger(
        tmp_path / "receipts.sqlite", CaptureTrust("demo", "demo-clock", b"w" * 32)
    )


def capture(ledger, *records, declared=BEFORE, arrival=BEFORE, revision=0):
    ledger.capture(
        Delivery(
            observation_payload(
                ObservationKey(CATALOG, record.scope_id, declared),
                f"r{revision}",
                revision,
                (record.record_id,),
                MeasurementKind.POINT,
            ),
            arrival,
            arrival,
        )
        for record in records
    )


def catalog(ledger, *records, through=START + 8 * HOUR):
    return InstrumentCatalog(ledger.open_snapshot(ledger.seal(through)), CATALOG, records)


def test_venue_class_and_lifecycle_identity(ledger, terms):
    spot, perp, route = terms
    other = metadata(MarketClass.LINEAR_PERPETUAL, venue="DEMO-Y")
    newer = metadata(
        MarketClass.LINEAR_PERPETUAL,
        lifecycle="two",
        listed_at=perp.valid_to,
        valid_from=perp.valid_to,
        terminated_at=START + 12 * HOUR,
        valid_to=START + 12 * HOUR,
    )
    records = spot, perp, route, other, newer
    capture(ledger, *records)
    index = catalog(ledger, *records)
    assert len({item.identity.instrument_id for item in (spot, perp, other, newer)}) == 4
    assert index.classify(spot.identity, spot.listed_at, BEFORE).record == spot
    assert index.classify(perp.identity, perp.valid_to - pd.Timedelta(1, unit="ns"), BEFORE)
    assert index.classify(newer.identity, perp.valid_to, BEFORE).record == newer
    with pytest.raises(ValueError, match="temporal coverage"):
        index.classify(perp.identity, perp.valid_to, BEFORE)
    with pytest.raises(ValueError, match="temporal coverage"):
        index.classify(perp.identity, perp.listed_at - pd.Timedelta(1, unit="ns"), BEFORE)


def test_unknown_and_bounded_termination(ledger, terms):
    spot, perp, _ = terms
    active = replace(perp, terminated_at=None, valid_to=START + HOUR)
    capture(ledger, active)
    index = catalog(ledger, active)
    assert index.classify(active.identity, START, BEFORE).record.terminated_at is None
    with pytest.raises(ValueError, match="temporal coverage"):
        index.classify(active.identity, START + HOUR, BEFORE)
    with pytest.raises(ValueError, match="Unknown|authenticated"):
        index.classify(spot.identity, START, BEFORE)
    for invalid in ({"listed_at": None}, {"valid_to": None}):
        with pytest.raises(ValueError):
            replace(active, **invalid)


def test_conflicting_lifecycles_and_metadata_intervals(ledger, terms):
    _, perp, _ = terms
    relisted = metadata(MarketClass.LINEAR_PERPETUAL, lifecycle="two")
    competing = replace(perp, evidence_sha256="1" * 64)
    capture(ledger, perp, relisted)
    capture(ledger, competing, declared=BEFORE + pd.Timedelta(1, unit="ns"), arrival=START)
    index = catalog(ledger, perp, relisted, competing)
    with pytest.raises(ValueError, match="Overlapping lifecycles"):
        index.classify(perp.identity, START, BEFORE)
    with pytest.raises(ValueError, match="Conflicting metadata"):
        index.classify(perp.identity, START, START)


def test_revision_cutoff_and_future_append_preserve_prior_identity(ledger, terms):
    spot, perp, route = terms
    capture(ledger, spot, perp, route)
    old = catalog(ledger, spot, perp, route, through=START)
    selected = old.resolve(InstrumentRoute(spot.identity), START, START)
    correction = replace(perp, evidence_sha256="1" * 64)
    revised_route = mapping(spot, correction)
    arrival = START + HOUR
    capture(ledger, correction, revised_route, arrival=arrival, revision=1)
    new = catalog(ledger, revised_route, route, correction, perp, spot)
    earlier = new.resolve(InstrumentRoute(spot.identity), START, START)
    assert earlier == selected
    assert earlier.serialize() == selected.serialize()
    assert earlier.decision_id == selected.decision_id
    assert correction.identity == perp.identity and correction.record_id != perp.record_id
    assert new.classify(perp.identity, START, arrival - pd.Timedelta(1, unit="ns")).record == perp
    assert new.classify(perp.identity, START, arrival).record == correction
    assert (
        new.resolve(InstrumentRoute(spot.identity), START, arrival).decision_id
        != selected.decision_id
    )
    with pytest.raises(ValueError, match="coverage"):
        old.classify(perp.identity, START, arrival)


def test_unverified_late_and_missing_authenticated_body(ledger, terms):
    spot, perp, route = terms
    capture(ledger, spot)
    capture(ledger, perp, arrival=START)
    index = catalog(ledger, spot, perp, route)
    with pytest.raises(ValueError, match="authenticated.*cutoff"):
        index.classify(perp.identity, START, BEFORE)
    assert index.classify(perp.identity, START, START).record == perp
    with pytest.raises(ValueError, match="mapping"):
        index.resolve(InstrumentRoute(spot.identity), START, START)
    omitted = InstrumentCatalog(index.snapshot, CATALOG, (spot, route))
    with pytest.raises(ValueError, match="body"):
        omitted.classify(perp.identity, START, START)


def test_multiple_routes_require_explicit_choice(ledger, terms):
    spot, perp, route = terms
    second = metadata(MarketClass.LINEAR_PERPETUAL, symbol="QXZ-USD-PERP")
    alternate = mapping(spot, second)
    capture(ledger, spot, perp, second, route, alternate)
    index = catalog(ledger, spot, perp, second, route, alternate)
    with pytest.raises(ValueError, match="Ambiguous"):
        index.resolve(InstrumentRoute(spot.identity), START, BEFORE)
    selected = index.resolve(InstrumentRoute(spot.identity, second.identity), START, BEFORE)
    assert selected.execution.record == second


@pytest.mark.parametrize(
    ("market_class", "overrides", "error"),
    [
        (MarketClass.SPOT, {}, "linear perpetual"),
        (MarketClass.INVERSE_PERPETUAL, {"payoff": Payoff.INVERSE}, "linear perpetual"),
        (MarketClass.DATED_FUTURE, {}, "linear perpetual"),
        (MarketClass.LINEAR_PERPETUAL, {"quote_asset": "OTHER"}, "settlement"),
        (MarketClass.LINEAR_PERPETUAL, {"margin_asset": "OTHER"}, "settlement"),
        (MarketClass.LINEAR_PERPETUAL, {"quantity_unit": QuantityUnit.CONTRACT}, "quantity"),
        (MarketClass.LINEAR_PERPETUAL, {"multiplier": 2.0}, "quantity"),
        (MarketClass.LINEAR_PERPETUAL, {"payoff": Payoff.INVERSE}, "payoff"),
        (MarketClass.LINEAR_PERPETUAL, {"venue": "DEMO-Y"}, "Incompatible"),
        (MarketClass.LINEAR_PERPETUAL, {"base_asset": "OTHER"}, "Incompatible"),
    ],
)
def test_incompatible_routing(ledger, terms, market_class, overrides, error):
    spot, _, _ = terms
    target = metadata(market_class, symbol="QXZ-TARGET", **overrides)
    route = mapping(spot, target)
    capture(ledger, spot, target, route)
    index = catalog(ledger, spot, target, route)
    with pytest.raises(ValueError, match=error):
        index.resolve(InstrumentRoute(spot.identity), START, BEFORE)


def test_declared_spot_cannot_classify_with_derivative_terms(ledger, terms):
    spot, _, _ = terms
    false_spot = replace(
        spot, payoff=Payoff.INVERSE, quantity_unit=QuantityUnit.CONTRACT, settlement_asset="QXZ"
    )
    capture(ledger, false_spot)
    index = catalog(ledger, false_spot)
    with pytest.raises(ValueError, match="Spot signal has incompatible"):
        index.classify(spot.identity, START, BEFORE)


def book_inputs(perp):
    schedule = FoldSchedule(0, START, START + 4 * HOUR)
    symbol = perp.identity.symbol
    series = pd.Series(
        [0.04],
        index=pd.MultiIndex.from_tuples([(START, symbol)], names=["timestamp", "symbol"]),
    )
    sources = {symbol: perp.market_source_id}
    desired = desired_from_c12(TargetWeights(schedule, "XSEC+B3", series), sources)
    tape = tuple(
        MarketRow(
            0,
            ts,
            symbol,
            perp.market_source_id,
            80.0 + i,
            True,
            ts + HOUR,
            SourceAvailability.VERIFIED,
        )
        for i, ts in enumerate(schedule.grid)
    )
    return schedule, desired, tape, sources


def capture_prices(ledger, identity, tape):
    ledger.capture(
        Delivery(
            observation_payload(
                ObservationKey(
                    row.source_id,
                    identity.instrument_id,
                    row.timestamp + HOUR - pd.Timedelta(1, unit="ms"),
                ),
                "close",
                0,
                row.price if row.price is not None else ("ABSENT",),
                MeasurementKind.POINT,
            ),
            row.available_at,
            row.available_at,
        )
        for row in tape
    )


def kwargs(desired, tape, sources):
    return {
        "sources": sources,
        "expected_tape_sha256": market_tape_sha256(tape),
        "expected_desired_sha256": desired_stream_sha256(desired),
    }


def test_real_book_admission_and_funding_identity(ledger, terms):
    spot, perp, route = terms
    capture(ledger, spot, perp, route)
    schedule, desired, tape, sources = book_inputs(perp)
    capture_prices(ledger, perp.identity, tape)
    index = catalog(ledger, spot, perp, route)
    policy = VerifiedBookAdmission(
        index, {perp.identity.symbol: InstrumentRoute(spot.identity)}, "USD"
    )
    pins = kwargs(desired, tape, sources)
    verified = replay_verified(schedule, desired, tape, admission=policy, **pins)
    legacy = replay(schedule, desired, tape, **pins)
    assert verified.steps == legacy.steps
    assert verified.tape_sha256 == legacy.tape_sha256
    assert verified.desired_sha256 == legacy.desired_sha256
    assert not hasattr(legacy, "instrument_admissions")
    assert len(verified.instrument_admissions) == len(schedule.grid)
    assert verified.instrument_sha256
    first = verified.instrument_admissions[0]
    assert first.decision.execution.record == perp
    assert first.decision.signal.record == spot
    assert first.market_binding_id.startswith("sha256:")
    instant = START + pd.Timedelta(minutes=30)
    event = FundingEvent(
        0,
        perp.identity.symbol,
        perp.funding_source_id,
        perp.identity.lifecycle_id,
        instant,
        0.01,
        FundingReceipt(EVIDENCE, instant),
    )
    funding = InstrumentFundingEvent(event, perp.identity.instrument_id)
    require_funding_event_instrument(funding, first)
    for changed in (
        replace(event, epoch_id="two"),
        replace(event, source_id=spot.market_source_id),
        replace(event, symbol="UNKNOWN"),
        replace(event, timestamp=perp.valid_to),
        replace(event, fold=1),
    ):
        with pytest.raises(ValueError):
            require_funding_event_instrument(replace(funding, event=changed), first)
    with pytest.raises(ValueError, match="does not match"):
        require_funding_event_instrument(
            replace(funding, instrument_id=spot.identity.instrument_id), first
        )
    with pytest.raises(ValueError, match="W9.4B"):
        canonical_funding(verified, None)


def test_verified_route_has_no_fallback_or_relabelled_prices(ledger, terms):
    spot, perp, route = terms
    capture(ledger, spot, perp, route)
    schedule, desired, tape, sources = book_inputs(perp)
    capture_prices(ledger, spot.identity, tape)
    index = catalog(ledger, spot, perp, route)
    pins = kwargs(desired, tape, sources)
    assert replay(schedule, desired, tape, **pins).steps
    policy = VerifiedBookAdmission(
        index, {perp.identity.symbol: InstrumentRoute(spot.identity)}, "USD"
    )
    with pytest.raises(ValueError, match="MISSING"):
        replay_verified(schedule, desired, tape, admission=policy, **pins)
    with pytest.raises(ValueError, match="explicit"):
        replay_verified(schedule, desired, tape, admission=None, **pins)
    with pytest.raises(ValueError, match="roster"):
        replay_verified(schedule, desired, tape, admission=replace(policy, routes={}), **pins)
    with pytest.raises(ValueError, match="settlement"):
        replay_verified(
            schedule, desired, tape, admission=replace(policy, settlement_asset="ALT"), **pins
        )


def test_disjoint_claims_cannot_relist_the_same_lifecycle(ledger, terms):
    _, perp, _ = terms
    split = START + HOUR
    left = replace(perp, valid_to=split, terminated_at=split)
    right = replace(perp, valid_from=split, listed_at=split)
    capture(ledger, left)
    capture(ledger, right, declared=BEFORE + pd.Timedelta(1, unit="ns"), arrival=START)
    index = catalog(ledger, left, right)
    assert index.classify(perp.identity, START, BEFORE).record == left
    with pytest.raises(ValueError, match="Conflicting lifecycle terms"):
        index.classify(perp.identity, split, START)


def test_adjacent_metadata_slices_in_same_verified_book(ledger, terms):
    spot, perp, _ = terms
    edge = START + 2 * HOUR
    old = replace(perp, valid_to=edge, terminated_at=None)
    updated = replace(perp, valid_from=edge, evidence_sha256="3" * 64)
    first, second = mapping(spot, old), mapping(spot, updated)
    capture(ledger, spot, old, first)
    declared = BEFORE + pd.Timedelta(1, unit="ns")
    capture(ledger, updated, second, declared=declared, arrival=declared)
    schedule, desired, tape, sources = book_inputs(perp)
    capture_prices(ledger, perp.identity, tape)
    index = catalog(ledger, spot, updated, old, second, first)
    policy = VerifiedBookAdmission(
        index, {perp.identity.symbol: InstrumentRoute(spot.identity)}, "USD"
    )
    book = replay_verified(
        schedule, desired, tape, admission=policy, **kwargs(desired, tape, sources)
    )
    assert [row.decision.execution.record for row in book.instrument_admissions] == [
        old,
        updated,
        updated,
        updated,
    ]


def test_stale_mapping_and_mutated_price_fail_even_with_new_tape_pin(ledger, terms):
    spot, perp, route = terms
    capture(ledger, spot, perp, route)
    schedule, desired, tape, sources = book_inputs(perp)
    capture_prices(ledger, perp.identity, tape)
    index = catalog(ledger, spot, perp, route, through=schedule.end_exclusive)
    policy = VerifiedBookAdmission(
        index, {perp.identity.symbol: InstrumentRoute(spot.identity)}, "USD"
    )
    updated_tape = (replace(tape[0], price=90.0), *tape[1:])
    with pytest.raises(ValueError, match="authenticated price"):
        replay_verified(
            schedule,
            desired,
            updated_tape,
            admission=policy,
            **kwargs(desired, updated_tape, sources),
        )
    revised = replace(perp, evidence_sha256="4" * 64)
    arrival = schedule.end_exclusive + pd.Timedelta(1, unit="ns")
    capture(ledger, revised, revision=1, arrival=arrival)
    updated_index = catalog(ledger, revised, route, perp, spot)
    pins = kwargs(desired, tape, sources)
    old_book = replay_verified(schedule, desired, tape, admission=policy, **pins)
    new_book = replay_verified(
        schedule, desired, tape, admission=replace(policy, catalog=updated_index), **pins
    )
    assert new_book.instrument_sha256 == old_book.instrument_sha256
    with pytest.raises(ValueError, match="selected metadata revisions"):
        updated_index.resolve(InstrumentRoute(spot.identity), START + HOUR, arrival)
