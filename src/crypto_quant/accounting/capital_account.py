"""Exact account state, authenticated marks, and modeled cross-margin constraints."""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import pandas as pd

from crypto_quant.accounting.funding.verified_funding import FundingScope
from crypto_quant.execution.executable_market import (
    ZERO,
    EvidenceIndex,
    check_decimal,
    decimal_text,
)
from crypto_quant.execution.instruments import (
    InstrumentCatalog,
    InstrumentIdentity,
    InstrumentRoute,
)
from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationVersion,
    provenance_id,
    require_identifier,
)
from crypto_quant.provenance.receipt_ledger import observation_payload

_MARK = "REFERENCE_MARK_V1"
_NIL = Fraction(0)


@dataclass(frozen=True, slots=True)
class RiskPolicy:
    initial_capital: Decimal
    initial_margin_fraction: Decimal
    maximum_gross_ratio: Decimal
    maximum_net_ratio: Decimal
    maximum_leverage: Decimal
    maximum_mark_age_ns: int

    def __post_init__(self) -> None:
        for value in (
            self.initial_capital,
            self.initial_margin_fraction,
            self.maximum_gross_ratio,
            self.maximum_net_ratio,
            self.maximum_leverage,
        ):
            check_decimal(value, ZERO)
        if (
            self.initial_capital <= ZERO
            or not ZERO < self.initial_margin_fraction <= 1
            or self.maximum_gross_ratio <= ZERO
            or self.maximum_leverage <= ZERO
            or type(self.maximum_mark_age_ns) is not int
            or not 0 <= self.maximum_mark_age_ns < 2**63
        ):
            raise ValueError("Invalid modeled account and margin policy")

    @property
    def policy_id(self) -> str:
        return provenance_id(
            {
                "schema": "W9_5B_CROSS_MARGIN_V1",
                "capital": decimal_text(self.initial_capital),
                "initial_margin_factor": decimal_text(self.initial_margin_fraction),
                "gross_ratio": decimal_text(self.maximum_gross_ratio),
                "net_ratio": decimal_text(self.maximum_net_ratio),
                "maximum_leverage": decimal_text(self.maximum_leverage),
                "maximum_mark_age_ns": self.maximum_mark_age_ns,
            }
        )


@dataclass(frozen=True, slots=True)
class AccountInstrument:
    route: InstrumentRoute
    mark_source_id: str
    funding_scope: FundingScope

    def __post_init__(self) -> None:
        require_identifier(self.mark_source_id)
        if type(self.funding_scope) is not FundingScope or (
            self.funding_scope.instrument_id != self.instrument.instrument_id
        ):
            raise ValueError("Account funding scope must bind the executable lifecycle")

    @property
    def instrument(self) -> InstrumentIdentity:
        if type(self.route) is not InstrumentRoute or self.route.execution is None:
            raise ValueError("Account requires a pinned executable lifecycle")
        return self.route.execution


def reference_mark_payload(
    key: ObservationKey, revision_id: str, sequence: int, metadata_id: str, price: Decimal
) -> bytes:
    """A separate reference-mark schema, with quote-per-base units and metadata identity."""
    require_identifier(metadata_id)
    check_decimal(price, ZERO)
    if price <= ZERO:
        raise ValueError("Reference mark must be positive")
    return observation_payload(
        key,
        revision_id,
        sequence,
        (
            _MARK,
            f"metadata={metadata_id}",
            f"price={decimal_text(price)}",
            "price_unit=QUOTE_PER_BASE",
        ),
        MeasurementKind.POINT,
    )


@dataclass(frozen=True, slots=True)
class ReferenceMark:
    price: Fraction
    receipt: ObservationVersion
    metadata_id: str


class MarkEvidence:
    def __init__(self, catalog: InstrumentCatalog, settlement_asset: str, maximum_age: int):
        self.catalog = catalog
        self.evidence = EvidenceIndex(catalog.snapshot)
        self.settlement_asset = settlement_asset
        self.maximum_age = maximum_age

    def at(self, binding: AccountInstrument, cutoff: pd.Timestamp) -> ReferenceMark | None:
        instrument = binding.instrument
        row = self.evidence.latest(
            binding.mark_source_id,
            instrument.instrument_id,
            cutoff,
            earliest_ns=cutoff.value - self.maximum_age,
        )
        if (
            row is None
            or row.measurement_kind is not MeasurementKind.POINT
            or row.strictly_available_at is None
            or row.strictly_available_at > cutoff
        ):
            return None
        try:
            record = self.catalog.classify(instrument, row.key.event_at, cutoff).record
            current = self.catalog.classify(instrument, cutoff, cutoff).record
            record.require_execution_terms()
            if (
                current.record_id != record.record_id
                or record.settlement_asset != self.settlement_asset
                or row.key.source_id == record.market_source_id
                or row.key.source_id == record.funding_source_id
                or type(row.value) is not tuple
                or len(row.value) != 4
                or row.value[0] != _MARK
            ):
                return None
            value = row.value[2]
            if not value.startswith("price=") or len(value) > 37:
                return None
            price = Decimal(value[6:])
            expected = reference_mark_payload(
                row.key, row.revision_id, row.revision_sequence, record.record_id, price
            )
            if self.evidence.snapshot.payload(row) != expected:
                return None
        except ArithmeticError, ValueError:
            return None
        # Reference marks value inventory only; they never establish execution feasibility.
        return ReferenceMark(Fraction(price), row, record.record_id)


@dataclass(frozen=True, slots=True)
class Lot:
    quantity: Fraction
    entry_price: Fraction | None

    @classmethod
    def flat(cls) -> Lot:
        return cls(_NIL, None)

    def trade(self, signed: Fraction, price: Fraction) -> tuple[Lot, Fraction]:
        """Average-cost lots retain an exact rational entry basis."""
        old, basis = self.quantity, self.entry_price
        if signed == 0 or price <= 0:
            raise ValueError("P&L requires a nonzero fill and a positive executed price")
        if old == 0:
            return Lot(signed, price), _NIL
        assert basis is not None
        new = old + signed
        if old * signed > 0:
            return Lot(new, (old * basis + signed * price) / new), _NIL
        closed = min(abs(old), abs(signed)) * (1 if old > 0 else -1)
        realized = closed * (price - basis)
        if new == 0:
            return Lot.flat(), realized
        return Lot(new, basis if new * old > 0 else price), realized

    def unrealized(self, price: Fraction) -> Fraction:
        if self.entry_price is None:
            return _NIL
        return self.quantity * (price - self.entry_price)


def opening_quantity(old: Fraction, new: Fraction) -> Fraction:
    """Signed new risk, excluding any quantity spent closing carried exposure."""
    return new if old * new < 0 else (new - old if abs(new) > abs(old) else _NIL)


@dataclass(frozen=True, slots=True)
class Holding:
    instrument: InstrumentIdentity
    lot: Lot
    position_id: str
    mark: ReferenceMark | None


@dataclass(frozen=True, slots=True)
class Reservation:
    """Worst-case requirement of one outstanding IOC order beyond the carried position.

    ``signed_notional`` is the full signed move of the order at its sizing mark, applied to
    net exposure in its own direction. ``gross_notional`` is the nonnegative gross increase
    if the order fills completely. An IOC reversal can open the opposite side only after its
    closing quantity has filled in the same execution, so its worst gross state is one of
    its two endpoints. ``margin`` is initial margin on ``gross_notional``.
    """

    target_id: str
    signed_notional: Fraction
    gross_notional: Fraction
    margin: Fraction
    fee: Fraction


@dataclass(frozen=True, slots=True)
class AccountState:
    account_id: str
    state_id: str
    cutoff: pd.Timestamp
    settlement_asset: str
    initial_capital: Fraction
    holdings: tuple[Holding, ...]
    wallet: Fraction
    realized_pnl: Fraction
    unrealized_pnl: Fraction | None
    observed_funding: Fraction
    fees: Fraction
    observed_equity: Fraction | None
    equity: Fraction | None
    gross: Fraction | None
    net: Fraction | None
    used_margin: Fraction | None
    available_margin: Fraction | None
    leverage: Fraction | None
    reservations: tuple[Reservation, ...]
    flags: tuple[str, ...]


def valuation(
    holdings: Iterable[Holding],
) -> tuple[Fraction, Fraction, Fraction] | None:
    unrealized = gross = net = _NIL
    for hold in holdings:
        if not hold.lot.quantity:
            continue
        if hold.mark is None:
            return None
        notional = hold.lot.quantity * hold.mark.price
        gross += abs(notional)
        net += notional
        unrealized += hold.lot.unrealized(hold.mark.price)
    return unrealized, gross, net


def limit_breaches(
    equity: Fraction,
    gross: Fraction,
    net: Fraction,
    policy: RiskPolicy,
    reserves: Iterable[Reservation] = (),
) -> tuple[str, ...]:
    """Name every modeled portfolio-wide limit that the marked state plus reservations breaks.

    Reserved gross increases are added to gross exposure, and reserved signed moves are added
    to net exposure in their worst combined direction. Reserved fees are deducted from equity
    before every ratio test.
    """
    holds = tuple(reserves)
    added_long = sum((max(_NIL, x.signed_notional) for x in holds), _NIL)
    added_short = sum((min(_NIL, x.signed_notional) for x in holds), _NIL)
    fees = sum((x.fee for x in holds), _NIL)
    margins = sum((x.margin for x in holds), _NIL)
    free_equity = equity - fees
    if free_equity <= 0:
        return ("NONPOSITIVE_FREE_EQUITY",)
    total_gross = gross + sum((x.gross_notional for x in holds), _NIL)
    breaches = []
    if total_gross > free_equity * Fraction(policy.maximum_gross_ratio):
        breaches.append("GROSS")
    if total_gross > free_equity * Fraction(policy.maximum_leverage):
        breaches.append("LEVERAGE")
    if max(abs(net + added_long), abs(net + added_short)) > free_equity * Fraction(
        policy.maximum_net_ratio
    ):
        breaches.append("NET")
    if gross * Fraction(policy.initial_margin_fraction) + margins > free_equity:
        breaches.append("MARGIN")
    return tuple(breaches)


def fits_limits(
    equity: Fraction,
    gross: Fraction,
    net: Fraction,
    policy: RiskPolicy,
    reserves: Iterable[Reservation] = (),
) -> bool:
    return not limit_breaches(equity, gross, net, policy, reserves)
