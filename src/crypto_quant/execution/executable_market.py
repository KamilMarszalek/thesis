"""Authenticated execution constraints and executable top-of-book evidence."""

from dataclasses import dataclass
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    localcontext,
)

import pandas as pd

from crypto_quant.execution.instruments import InstrumentMetadata
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationVersion,
)
from crypto_quant.provenance.receipt_ledger import LedgerSnapshot

ZERO = Decimal(0)
QUOTE_SCHEMA = "EXECUTABLE_BBO_V1"
TERMS_SCHEMA = "EXECUTION_CONSTRAINTS_V1"
SCENARIO_QUOTE_SCHEMA = "MODELED_SCENARIO_BBO_V1"
SCENARIO_TERMS_SCHEMA = "MODELED_SCENARIO_CONSTRAINTS_V1"
_UNITS = {"price_unit": "QUOTE_PER_BASE", "quantity_unit": "BASE_ASSET"}

# Executable inputs have at most 18 integer and 12 fractional digits.
_ARITHMETIC = Context(
    prec=100,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow, Inexact],
)


def execution_context():
    return localcontext(_ARITHMETIC)


def decimal_text(value: Decimal) -> str:
    """Exact decimal text for receipt bodies and content identities."""
    if value.is_zero():
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def check_decimal(value: Decimal, minimum: Decimal | None = None) -> None:
    if type(value) is not Decimal or not value.is_finite():
        raise ValueError("Expected bounded, finite execution decimal")
    scale = value.as_tuple().exponent
    if (
        not isinstance(scale, int)
        or scale < -12
        or not (value.adjusted() < 18 and (minimum is None or value >= minimum))
    ):
        raise ValueError("Expected bounded, finite execution decimal")


def _parse(text: str, minimum: Decimal = ZERO) -> Decimal:
    if len(text) > 31:
        raise ValueError("Execution decimal text exceeds the supported bounds")
    try:
        value = Decimal(text)
    except ArithmeticError as error:
        raise ValueError("Invalid execution decimal text") from error
    check_decimal(value, minimum)
    if text != decimal_text(value):
        raise ValueError("Expected canonical execution decimal text")
    return value


def _body(
    snapshot: LedgerSnapshot, version: ObservationVersion, schema: str, fields: set[str]
) -> dict[str, str]:
    snapshot.payload(version)
    value = version.value
    if (
        version.measurement_kind is not MeasurementKind.POINT
        or type(value) is not tuple
        or not value
        or value[0] != schema
        or snapshot.numeric_fields(version)
    ):
        raise ValueError("Unexpected executable-market observation schema")
    body = {}
    for item in value[1:]:
        name, sep, data = item.partition("=")
        if not sep or name in body:
            raise ValueError("Invalid or duplicate executable-market field")
        body[name] = data
    if body.keys() != fields | _UNITS.keys() or any(body[k] != v for k, v in _UNITS.items()):
        raise ValueError("Unexpected executable-market fields or units")
    return body


@dataclass(frozen=True, slots=True)
class ExecutionTerms:
    observation: ObservationVersion
    instrument_metadata_id: str
    tick_size: Decimal
    quantity_step: Decimal
    minimum_quantity: Decimal
    minimum_notional: Decimal
    maximum_quantity: Decimal | None

    @classmethod
    def from_receipt(
        cls,
        snapshot: LedgerSnapshot,
        version: ObservationVersion,
        metadata: InstrumentMetadata,
        *,
        scenario_id: str | None = None,
    ) -> ExecutionTerms:
        body = _body(
            snapshot,
            version,
            TERMS_SCHEMA if scenario_id is None else SCENARIO_TERMS_SCHEMA,
            {
                "metadata",
                "tick",
                "step",
                "minimum_quantity",
                "minimum_notional",
                "maximum_quantity",
            }
            | ({"scenario"} if scenario_id is not None else set()),
        )
        if (
            (scenario_id is not None and body["scenario"] != scenario_id)
            or body["metadata"] != metadata.record_id
            or version.key.instrument_id != metadata.scope_id
            or version.key.event_at != metadata.valid_from
        ):
            raise ValueError("Execution constraints do not bind the selected temporal metadata")
        tick = _parse(body["tick"])
        step = _parse(body["step"])
        minimum = _parse(body["minimum_quantity"])
        notional = _parse(body["minimum_notional"])
        maximum_text = body["maximum_quantity"]
        maximum = None if maximum_text == "NONE" else _parse(maximum_text)
        if tick <= ZERO or step <= ZERO or minimum <= ZERO or notional <= ZERO:
            raise ValueError("Execution increments and minimums must be positive")
        if maximum is not None and (maximum < minimum or floor_step(maximum, step) < minimum):
            raise ValueError("Maximum quantity cannot satisfy the minimum")
        return cls(version, metadata.record_id, tick, step, minimum, notional, maximum)


@dataclass(frozen=True, slots=True)
class ExecutableQuote:
    observation: ObservationVersion
    bid: Decimal
    ask: Decimal
    bid_size: Decimal
    ask_size: Decimal

    @classmethod
    def from_receipt(
        cls,
        snapshot: LedgerSnapshot,
        version: ObservationVersion,
        *,
        scenario_id: str | None = None,
    ) -> ExecutableQuote:
        fields = {"bid", "ask", "bid_size", "ask_size"}
        if scenario_id is None:
            body = _body(snapshot, version, QUOTE_SCHEMA, fields)
        else:
            body = _body(
                snapshot,
                version,
                SCENARIO_QUOTE_SCHEMA,
                fields | {"scenario", "reference_close_ns", "reference_id"},
            )
            reference_close = int(body["reference_close_ns"])
            if (
                body["scenario"] != scenario_id
                or reference_close > version.key.event_at.value
                or not body["reference_id"].startswith("sha256:")
            ):
                raise ValueError(
                    "Modeled quote lacks the applicable scenario and causal reference binding"
                )
        bid, ask = _parse(body["bid"]), _parse(body["ask"])
        if not ZERO < bid <= ask:
            raise ValueError("Executable prices must be positive and uncrossed")
        return cls(version, bid, ask, _parse(body["bid_size"]), _parse(body["ask_size"]))


def floor_step(amount: Decimal, step: Decimal) -> Decimal:
    with execution_context():
        return (amount // step) * step


class EvidenceIndex:
    """Read the newest received event and revision inside the requested causal window."""

    def __init__(self, snapshot: LedgerSnapshot) -> None:
        self.snapshot = snapshot
        self._keys: dict[str, dict[str, list[ObservationKey]]] = {}

    def latest(
        self, source: str, instrument: str, cutoff: pd.Timestamp, *, earliest_ns: int
    ) -> ObservationVersion | None:
        if source not in self._keys:
            instruments: dict[str, list[ObservationKey]] = {}
            for key in self.snapshot.observation_keys(source):
                instruments.setdefault(key.instrument_id, []).append(key)
            self._keys[source] = instruments
        for key in reversed(self._keys[source].get(instrument, [])):
            if key.event_at.value > cutoff.value:
                continue
            if key.event_at.value < earliest_ns:
                break
            received = self.snapshot.received_history(key, cutoff)
            if received:
                # Retain explicit invalidations and unusable received envelopes. A later
                # bad revision must never silently resurrect an older executable quote.
                return max(received, key=lambda row: row.revision_sequence)
        return None
