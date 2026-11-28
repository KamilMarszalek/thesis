"""Synthetic settlement and evidence tests for the actual-fill funding route."""

from dataclasses import replace
from fractions import Fraction

import pytest

from crypto_quant.accounting.funding.verified_funding import (
    CoverageState,
    CoverageWitness,
    FundingObservation,
    FundingScope,
)
from crypto_quant.execution.instruments import InstrumentCatalog
from crypto_quant.provenance.observations import MeasurementKind
from crypto_quant.provenance.receipt_ledger import Delivery
from research.scripts.w9_5a_execution_demo import Scenario, at


class FundingScenario(Scenario):
    def __init__(self, directory):
        super().__init__(directory)
        self.scope = FundingScope(self.instrument.instrument_id, "funding", "synthetic-retrieval")

    def event(self, clock, observed, *, provider=None, rate=0.01, price=123.45, seq=0, **fields):
        identity = self.instrument
        base = FundingObservation(
            identity.instrument_id,
            identity.venue,
            identity.lifecycle_id,
            at(clock),
            provider,
            rate,
            self.policy.settlement_asset,
            self.metadata.record_id,
            at(clock),
            price,
        )
        row = replace(base, **fields)
        self.funding_capture(row.payload(self.scope, f"revision-{seq}", seq), observed)
        return row

    def funding_capture(self, payload, observed):
        return self.ledger.capture((Delivery(payload, at(observed), at(observed)),))[0]

    def proof(self, left, right, observed, *events, seq=0):
        row = CoverageWitness(
            self.scope.scope_id,
            at(left),
            at(right),
            tuple(sorted(event.event_id for event in events)),
            "1" * 64,
            "Synthetic exact retrieval",
        )
        return self.funding_capture(row.payload(self.scope, f"proof-{seq}", seq), observed)

    def replay(self, targets, *, edges=(10, 20)):
        from crypto_quant.accounting.funding.actual_funding import ActualFunding

        pin = self.seal(edges[-1])
        catalog = InstrumentCatalog(self.ledger.open_snapshot(pin), "catalog", self.records)
        book = self.run(targets, through=edges[-1], checkpoint=pin)
        scopes = {self.instrument: self.scope} if book.history.instruments else {}
        funding = ActualFunding(catalog, scopes, at(0), tuple(map(at, edges)), at(edges[-1]))
        return funding, book.history


def test_open_window_cash_uses_actual_strict_pre_settlement_quantity(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5, ask_size="2")
    scenario.event(7, 7, provider="same-time")
    event = scenario.event(8, 9, provider="off-grid")
    funding, history = scenario.replay([scenario.target("buy", 3, "4")])

    assert funding.recognition_clocks == (at(7), at(9))
    unsettled = funding.at(history, at(8))
    assert [(s.event.provider_event_id, s.amount) for s in unsettled.cashflows] == [
        ("same-time", Fraction(0))
    ]
    view = funding.at(history, at(9))
    same_time, off_grid = view.cashflows
    assert same_time.ownership.quantity == 0
    assert off_grid.event == event
    assert off_grid.ownership.quantity == 2
    assert off_grid.receipt.strictly_available_at == at(9)
    assert off_grid.amount == view.observed_cash == Fraction("-2.469")
    assert view.coverage == ()
    assert view.unresolved is False


def test_late_revision_and_proof_promote_without_rewriting_prefix(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    original = scenario.event(8, 9, provider="stable")
    corrected = scenario.event(8, 12, provider="stable", rate=-0.02, seq=1)
    proof_receipt = scenario.proof(0, 10, 14, original)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    assert funding.recognition_clocks == (at(9), at(12), at(14))
    at_close = funding.at(history, at(10))
    assert at_close.cashflows[0].event == original
    assert at_close.observed_cash == Fraction("-2.469")
    assert at_close.coverage[0].coverage is CoverageState.UNKNOWN
    assert at_close.unresolved is True
    after_revision = funding.at(history, at(12))
    assert after_revision.cashflows[0].event == corrected
    assert after_revision.cashflows[0].receipt.strictly_available_at == at(12)
    assert after_revision.observed_cash == Fraction("4.938")
    after_proof = funding.at(history, at(14))
    assert after_proof.coverage[0].coverage is CoverageState.COMPLETE
    assert after_proof.coverage[0].witness_receipt == proof_receipt
    assert after_proof.unresolved is False
    assert funding.at(history, at(10)) == at_close


@pytest.mark.parametrize(
    "edges, expected_exposure",
    [((7, 17, 20), (False, True, False)), ((6, 19, 20), (False, True, False))],
)
def test_unknown_coverage_uses_actual_inventory_throughout_window(
    tmp_path, edges, expected_exposure
):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.quote(15, 15)
    targets = [scenario.target("open", 3, "2"), scenario.target("close", 13, "0")]
    funding, history = scenario.replay(targets, edges=edges)

    view = funding.at(history, at(20))
    assert tuple(row.exposed for row in view.coverage) == expected_exposure
    assert all(row.coverage is CoverageState.UNKNOWN for row in view.coverage)
    assert view.unresolved is True


def test_absence_requires_no_visible_settlement_and_matches_exact_window(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.proof(0, 10, 10)
    scenario.proof(10, 20, 20)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    view = funding.at(history, at(20))
    assert view.unresolved is False
    assert view.observed_cash == Fraction(0)
    assert [row.coverage for row in view.coverage] == [CoverageState.VERIFIED_ABSENCE] * 2


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"settlement_asset": "unrelated"}, "currency"),
        ({"specification_id": "other-spec"}, "specification"),
        ({"lifecycle_id": "relisted"}, "lifecycle"),
    ],
)
def test_bad_settlement_only_rejected_after_ingestion(tmp_path, fields, message):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.event(8, 16, **fields)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    assert funding.at(history, at(15)).cashflows == ()
    with pytest.raises(ValueError, match=message):
        funding.at(history, at(16))


def test_proof_cannot_claim_event_before_first_authenticated_availability(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    event = FundingObservation(
        scenario.instrument.instrument_id,
        scenario.instrument.venue,
        scenario.instrument.lifecycle_id,
        at(8),
        "late",
        0.01,
        scenario.policy.settlement_asset,
        scenario.metadata.record_id,
        at(8),
        123.45,
    )
    scenario.proof(0, 10, 10, event)
    scenario.funding_capture(event.payload(scenario.scope, "late", 0), 12)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    with pytest.raises(ValueError, match="coverage witness"):
        funding.at(history, at(12))


def test_duplicate_proof_is_rejected_when_second_receipt_becomes_visible(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.proof(0, 10, 10)
    scenario.proof(0, 10, 16, seq=1)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    assert funding.at(history, at(15)).unresolved is False
    with pytest.raises(ValueError, match="Duplicate"):
        funding.at(history, at(16))


def test_invalid_visible_superseded_receipt_is_rejected(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.capture(
        scenario.scope.funding_source_id,
        scenario.scope.event_key(at(8)).instrument_id,
        8,
        9,
        None,
        measurement=MeasurementKind.UNKNOWN,
    )
    scenario.event(8, 12, provider="later-valid", seq=1)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    with pytest.raises(ValueError, match="Unusable"):
        funding.at(history, at(12))


def test_catalog_revision_cut_qualifies_effective_settlement_terms_as_of_cutoff(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.event(8, 9)
    revised = replace(scenario.metadata, evidence_sha256="2" * 64)
    scenario.capture("catalog", revised.scope_id, -2, 14, (revised.record_id,), seq=1)
    scenario.records += (revised,)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    assert funding.recognition_clocks == (at(9), at(14))
    assert funding.at(history, at(13)).cashflows[0].metadata.record == scenario.metadata
    with pytest.raises(ValueError, match="specification"):
        funding.at(history, at(14))


def test_duplicate_provider_id_from_distinct_settlements_fails_at_receipt(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.event(8, 9, provider="duplicate")
    scenario.event(10, 11, provider="duplicate")
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    assert len(funding.at(history, at(10)).cashflows) == 1
    with pytest.raises(ValueError, match="Duplicate provider"):
        funding.at(history, at(11))


def test_wrong_window_and_out_of_range_receipts_are_distinct(tmp_path):
    scenario = FundingScenario(tmp_path)
    scenario.quote(5, 5)
    scenario.event(0, 8, settlement_asset="unrelated")
    scenario.proof(1, 10, 10)
    funding, history = scenario.replay([scenario.target("buy", 3, "2")])

    assert funding.recognition_clocks == (at(10),)
    assert funding.at(history, at(9)).cashflows == ()
    with pytest.raises(ValueError, match="exact right-closed"):
        funding.at(history, at(10))
