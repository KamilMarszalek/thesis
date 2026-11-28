"""Offline C13 to C14 to C15 funding example with an independent decimal oracle."""

from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crypto_quant.accounting.funding.verified_funding import (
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
from crypto_quant.provenance.contracts import canonical_metadata_bytes
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    observation_payload,
)


def main() -> None:
    start = pd.Timestamp("2041-02-01T00:00:00Z")
    known, end = start - HOUR, start + 4 * HOUR
    instrument = InstrumentIdentity("SYNTHETIC", MarketClass.LINEAR_PERPETUAL, "TSTUSD", "one")
    evidence = sha256(b"invented lifecycle and exhaustive query data").hexdigest()
    terms = InstrumentMetadata(
        instrument,
        "demo-native",
        "TST",
        "USD",
        "USD",
        "USD",
        1.0,
        QuantityUnit.BASE_ASSET,
        Payoff.LINEAR,
        known,
        end + HOUR,
        known,
        end + HOUR,
        "demo/market",
        "demo/funding",
        evidence,
    )
    route = InstrumentMapping(
        instrument.instrument_id,
        instrument.instrument_id,
        terms.record_id,
        terms.record_id,
        known,
        end + HOUR,
        evidence,
    )
    scope = FundingScope(instrument.instrument_id, "demo/funding", "demo/full-exact-lifecycle")
    schedule = FoldSchedule(0, start, end)
    weights = (0.001, -0.001, 0.0, 0.0)
    desired = [
        DesiredRow(
            0,
            hour,
            instrument.symbol,
            terms.market_source_id,
            CAUSAL_TIE_POLICY_ID,
            CAUSAL_TIE_POLICY_SHA256,
            hour,
            hour + HOUR,
            weight,
            "XSEC+B3",
        )
        for hour, weight in zip(schedule.grid, weights, strict=True)
    ]
    tape = [
        MarketRow(
            0,
            hour,
            instrument.symbol,
            terms.market_source_id,
            100.0,
            True,
            hour + HOUR,
            SourceAvailability.VERIFIED,
        )
        for hour in schedule.grid
    ]
    long_at = start + 2 * HOUR
    short_at = long_at + pd.Timedelta(minutes=17)
    events = (
        FundingObservation(
            instrument.instrument_id,
            instrument.venue,
            instrument.lifecycle_id,
            long_at,
            "demo-long",
            0.02,
            "USD",
            terms.record_id,
            long_at,
            125.0,
        ),
        FundingObservation(
            instrument.instrument_id,
            instrument.venue,
            instrument.lifecycle_id,
            short_at,
            "demo-short",
            0.01,
            "USD",
            terms.record_id,
            short_at,
            110.0,
        ),
    )
    with TemporaryDirectory() as folder:
        ledger = CaptureLedger(
            Path(folder) / "receipts.sqlite", CaptureTrust("demo", "clock", b"d" * 32)
        )

        def capture(payload: bytes, ready: pd.Timestamp) -> None:
            ledger.capture((Delivery(payload, ready, ready),))

        def catalog(cutoff: pd.Timestamp) -> InstrumentCatalog:
            return InstrumentCatalog(
                ledger.open_snapshot(ledger.seal(cutoff)), "demo/catalog", (terms, route)
            )

        for record in (terms, route):
            capture(
                observation_payload(
                    ObservationKey("demo/catalog", record.scope_id, known),
                    "initial",
                    0,
                    (record.record_id,),
                    MeasurementKind.POINT,
                ),
                known,
            )
        for row in tape:
            capture(
                observation_payload(
                    ObservationKey(
                        row.source_id,
                        instrument.instrument_id,
                        row.available_at - pd.Timedelta(milliseconds=1),
                    ),
                    "close",
                    0,
                    100.0,
                    MeasurementKind.POINT,
                ),
                row.available_at,
            )
        policy = VerifiedBookAdmission(
            catalog(end), {instrument.symbol: InstrumentRoute(instrument)}, "USD"
        )
        book = replay_verified(
            schedule,
            desired,
            tape,
            sources={instrument.symbol: terms.market_source_id},
            admission=policy,
            expected_tape_sha256=market_tape_sha256(tape),
            expected_desired_sha256=desired_stream_sha256(desired),
        )

        def witness(left: pd.Timestamp, ids: tuple[str, ...], ready: pd.Timestamp) -> None:
            claim = CoverageWitness(
                scope.scope_id,
                left,
                left + HOUR,
                ids,
                evidence,
                "only this synthetic query",
            )
            capture(claim.payload(scope, "initial", 0), ready)

        def settle(cutoff: pd.Timestamp):
            return canonical_verified_funding(
                book,
                catalog=catalog(cutoff),
                retrieval_scope=scope.retrieval_id,
                cutoff=cutoff,
                expected_book_sha256=book.instrument_sha256,
            )

        cutoff = end + HOUR
        for row in events:
            capture(row.payload(scope, "initial", 0), cutoff)
        witness(start, (), cutoff)
        witness(start + HOUR, (events[0].event_id,), cutoff)
        partial = settle(cutoff)
        witness(start + 2 * HOUR, (events[1].event_id,), cutoff + HOUR)
        complete = settle(cutoff + HOUR)

    # The targets are +/-0.001 at a trading mark of 100. The existing turnover cap
    # permits all three transitions in full. Both rates are fractions per settlement.
    expected_events = (
        -Decimal("0.00001") * Decimal("125") * Decimal("0.02"),
        Decimal("0.00001") * Decimal("110") * Decimal("0.01"),
    )
    expected_funding = sum(expected_events)
    expected_fees = Decimal("0.004") * Decimal("0.0015")
    expected_net = expected_funding - expected_fees

    def present(result):
        account = summarize_verified_futures(
            result, expected_settlement_sha256=result.settlement_sha256
        )
        observed_events = [
            e.cashflow for step in result.steps for cell in step.positions for e in cell.settlements
        ]
        for actual, expected in zip(observed_events, expected_events, strict=True):
            assert abs(Decimal(str(actual)) - expected) < Decimal("1e-18")
        assert abs(Decimal(str(account.partial_observed_net)) - expected_net) < Decimal("1e-18")
        return {
            "funding_sha256": result.settlement_sha256,
            "event_cashflows": observed_events,
            "observed_funding": result.totals.observed_cashflow,
            "complete_funding": result.totals.complete_cashflow,
            "unknown_provider_intervals": result.totals.unknown_intervals,
            "unknown_exposed_intervals": result.totals.unknown_exposed_intervals,
            "unknown_reference_gross": result.totals.unknown_gross_notional,
            "partial_observed_net": account.partial_observed_net,
            "complete_net": account.complete_net,
            "coverage": [cell.coverage.value for step in result.steps for cell in step.positions],
        }

    partial_out, complete_out = present(partial), present(complete)
    assert partial_out["complete_net"] is None
    assert complete_out["complete_net"] == complete_out["partial_observed_net"]
    print(
        canonical_metadata_bytes(
            {
                "status": "SYNTHETIC_VERIFIED_FUNDING_PASSED",
                "book_sha256": book.instrument_sha256,
                "decimal_oracle": {
                    "event_cashflows": [str(value) for value in expected_events],
                    "funding": str(expected_funding),
                    "fees": str(expected_fees),
                    "net": str(expected_net),
                },
                "partial": partial_out,
                "financially_complete": complete_out,
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
