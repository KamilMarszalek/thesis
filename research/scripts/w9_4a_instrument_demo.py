"""Exercise verified C12-to-C13 admission using invented instruments and receipts."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crypto_quant.execution.book_replay import (
    MarketRow,
    SourceAvailability,
    VerifiedBookAdmission,
    desired_from_c12,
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
from crypto_quant.portfolio.sleeves.xsec_weights import TargetWeights
from crypto_quant.provenance.contracts import canonical_metadata_bytes
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    observation_payload,
)


def main() -> None:
    start = pd.Timestamp("2040-02-01T00:00:00Z")
    known = start - HOUR
    end = start + 4 * HOUR
    termination = end + HOUR
    evidence = sha256(b"invented instrument declarations").hexdigest()
    spot_id = InstrumentIdentity("DEMO", MarketClass.SPOT, "QXZUSD", "spot-lifecycle")
    perp_id = InstrumentIdentity("DEMO", MarketClass.LINEAR_PERPETUAL, "QXZUSD", "perp-lifecycle")
    spot = InstrumentMetadata(
        spot_id,
        "spot-native",
        "QXZ",
        "USD",
        None,
        None,
        None,
        QuantityUnit.BASE_ASSET,
        Payoff.NONE,
        known,
        termination,
        known,
        termination,
        "demo/spot",
        None,
        evidence,
    )
    perp = InstrumentMetadata(
        perp_id,
        "perp-native",
        "QXZ",
        "USD",
        "USD",
        "USD",
        1.0,
        QuantityUnit.BASE_ASSET,
        Payoff.LINEAR,
        known,
        termination,
        known,
        termination,
        "demo/perp",
        "demo/funding",
        evidence,
    )
    mapping = InstrumentMapping(
        spot_id.instrument_id,
        perp_id.instrument_id,
        spot.record_id,
        perp.record_id,
        known,
        termination,
        evidence,
    )
    records = (spot, perp, mapping)
    schedule = FoldSchedule(0, start, end)
    weights = pd.Series(
        [0.04],
        index=pd.MultiIndex.from_tuples([(start, perp_id.symbol)], names=["timestamp", "symbol"]),
    )
    sources = {perp_id.symbol: perp.market_source_id}
    desired = desired_from_c12(TargetWeights(schedule, "XSEC+B3", weights), sources)
    tape = tuple(
        MarketRow(
            0,
            hour,
            perp_id.symbol,
            perp.market_source_id,
            80.0 + index,
            True,
            hour + HOUR,
            SourceAvailability.VERIFIED,
        )
        for index, hour in enumerate(schedule.grid)
    )
    with TemporaryDirectory() as folder:
        ledger = CaptureLedger(
            Path(folder) / "capture.sqlite", CaptureTrust("w9.4a-demo", "synthetic", b"d" * 32)
        )
        ledger.capture(
            Delivery(
                observation_payload(
                    ObservationKey("demo/catalog", record.scope_id, known),
                    "terms",
                    0,
                    (record.record_id,),
                    MeasurementKind.POINT,
                ),
                known,
                known,
            )
            for record in records
        )
        ledger.capture(
            Delivery(
                observation_payload(
                    ObservationKey(
                        row.source_id,
                        perp_id.instrument_id,
                        row.timestamp + HOUR - pd.Timedelta(1, unit="ms"),
                    ),
                    "close",
                    0,
                    row.price,
                    MeasurementKind.POINT,
                ),
                row.available_at,
                row.available_at,
            )
            for row in tape
        )
        snapshot = ledger.open_snapshot(ledger.seal(end))
        catalog = InstrumentCatalog(snapshot, "demo/catalog", records)
        policy = VerifiedBookAdmission(catalog, {perp_id.symbol: InstrumentRoute(spot_id)}, "USD")
        book = replay_verified(
            schedule,
            desired,
            tape,
            sources=sources,
            admission=policy,
            expected_tape_sha256=market_tape_sha256(tape),
            expected_desired_sha256=desired_stream_sha256(desired),
        )
    assert spot_id.instrument_id != perp_id.instrument_id
    assert book.instrument_admissions[0].decision.execution.record == perp
    assert book.terminal.positions[0].post_quantity > 0
    print(
        canonical_metadata_bytes(
            {
                "status": "SYNTHETIC_C13_ADMISSION_PASSED",
                "ticker": perp_id.symbol,
                "signal_instrument_id": spot_id.instrument_id,
                "execution_instrument_id": perp_id.instrument_id,
                "admitted_rows": len(book.instrument_admissions),
                "instrument_sha256": book.instrument_sha256,
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
