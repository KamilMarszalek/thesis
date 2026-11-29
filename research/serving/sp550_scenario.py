"""Archive-based SP550 scenario replay through the accepted IOC and capital engine."""

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import ROUND_CEILING, Decimal, Inexact
from pathlib import Path

import pandas as pd

from crypto_quant.accounting.capital_account import (
    AccountInstrument,
    RiskPolicy,
    reference_mark_payload,
)
from crypto_quant.accounting.funding.verified_funding import FundingObservation, FundingScope
from crypto_quant.execution.capital_replay import (
    CapitalReplay,
    CapitalTarget,
    HistoricalScenario,
    replay_capital_account,
)
from crypto_quant.execution.executable_market import (
    SCENARIO_QUOTE_SCHEMA,
    SCENARIO_TERMS_SCHEMA,
    check_decimal,
    decimal_text,
    execution_context,
    floor_step,
)
from crypto_quant.execution.fill_replay import ExecutionPolicy
from crypto_quant.execution.instruments import (
    CatalogRecord,
    InstrumentIdentity,
    InstrumentMapping,
    InstrumentMetadata,
    InstrumentRoute,
    MarketClass,
    Payoff,
    QuantityUnit,
)
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey, provenance_id
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    LedgerCheckpoint,
    observation_payload,
)

SCHEMA = "W9_6B_SP550_SCENARIO_V2"
SYNTHETIC = "SYNTHETIC_FIXTURE"
HISTORICAL = "HISTORICAL_ARCHIVE"
CLASSIFICATION = "RETROSPECTIVE_MODELED_EXECUTION"
OBSERVED_ACCOUNTING = "OBSERVED_FUNDING_COVERAGE_UNRESOLVED"
CONDITIONAL_ACCOUNTING = "CONDITIONAL_OBSERVED_FUNDING_ONLY"
CATALOG = "scenario-assumed-catalog"
TERMS = "scenario-modeled-constraints"
QUOTES = "scenario-modeled-attempt-quote"
MARKS = "scenario-assumed-availability-completed-reference-close"
FUNDING = "scenario-archived-rates-modeled-valuation"
HOUR = pd.Timedelta(hours=1)
ZERO = Decimal(0)
BPS = Decimal(10_000)


@dataclass(frozen=True, slots=True)
class ScenarioCost:
    id: str
    fee_bps: str
    spread_bps: str
    slippage_bps: str
    latency_seconds: int
    per_side_quote_notional: str

    def __post_init__(self) -> None:
        if (
            not self.id
            or type(self.latency_seconds) is not int
            or not 0 < self.latency_seconds < 3600
        ):
            raise ValueError("A named scenario requires a positive sub-hour execution delay")
        for name in ("fee_bps", "spread_bps", "slippage_bps"):
            cost = Decimal(getattr(self, name))
            check_decimal(cost, ZERO)
            if cost >= BPS:
                raise ValueError("Scenario costs must each be below 100%")
        depth = Decimal(self.per_side_quote_notional)
        check_decimal(depth, ZERO)
        if depth <= ZERO:
            raise ValueError("Modeled depth must be positive")

    @property
    def identity(self) -> str:
        return provenance_id({"schema": SCHEMA, "execution_assumptions": asdict(self)})


@dataclass(frozen=True, slots=True)
class ScenarioTerms:
    price_tick: str
    quantity_step: str
    minimum_quantity: str
    minimum_notional: str
    maximum_quantity: str

    def __post_init__(self) -> None:
        for value in asdict(self).values():
            check_decimal(Decimal(value), ZERO)
        if (
            min(
                Decimal(self.price_tick),
                Decimal(self.quantity_step),
                Decimal(self.maximum_quantity),
            )
            <= ZERO
        ):
            raise ValueError("Price tick, lot step and maximum quantity must be positive")
        if Decimal(self.minimum_quantity) > Decimal(self.maximum_quantity):
            raise ValueError("Modeled quantity constraints are inverted")


@dataclass(frozen=True, slots=True)
class Reference:
    symbol: str
    open_at: pd.Timestamp
    close: Decimal
    source_sha256: str

    @property
    def available_at(self) -> pd.Timestamp:
        return self.open_at + HOUR

    @property
    def identity(self) -> str:
        return provenance_id(
            {
                "schema": "SP550_ARCHIVED_REFERENCE_V1",
                "symbol": self.symbol,
                "candle_open_ns": self.open_at.value,
                "close": decimal_text(self.close),
                "artifact": self.source_sha256,
            }
        )


@dataclass(frozen=True, slots=True)
class ScenarioQuote:
    reference: Reference
    at: pd.Timestamp
    bid: Decimal
    ask: Decimal
    size: Decimal


def model_quote(
    reference: Reference, at: pd.Timestamp, policy: ScenarioCost, terms: ScenarioTerms
) -> ScenarioQuote:
    """Freeze admissibility, spread and a fixed per-side cash ceiling using one completed close."""
    if at < reference.available_at:
        raise ValueError("Modeled execution cannot use an unfinished reference candle")
    if reference.close <= ZERO:
        raise ValueError("Modeled quote requires a positive reference")
    tick, step = Decimal(terms.price_tick), Decimal(terms.quantity_step)
    with execution_context() as context:
        # Divisions can be recurring. Rounding is explicit and always to the safer tick or lot.
        context.traps[Inexact] = False
        half_spread = Decimal(policy.spread_bps) / (2 * BPS)
        bid = floor_step(reference.close * (1 - half_spread), tick)
        ask = (reference.close * (1 + half_spread) / tick).to_integral_value(
            rounding=ROUND_CEILING
        ) * tick
        if bid <= ZERO:
            raise ValueError("Causal reference is below the modeled price tick")
        # Using the larger touch keeps both legs inside the modeled cash cap.
        size = floor_step(Decimal(policy.per_side_quote_notional) / ask, step)
    return ScenarioQuote(reference, at, bid, ask, size)


def _rounded_reference(raw: float) -> Decimal:
    return Decimal(str(raw)).quantize(Decimal("0.000000000001")).normalize()


def reference_rows(
    market: pd.DataFrame, source_hash: str
) -> tuple[dict[tuple[pd.Timestamp, str], Reference], int]:
    """W8.3 tradability: a bar is valid iff open, high, low and close are finite and positive.

    OHLC ordering is not a W8.3 validity rule. Disordered valid bars are counted, not dropped.
    """
    refs = {}
    disordered = 0
    for row in market.itertuples(index=False, name=None):
        symbol, opens, opening, high, low, close = row
        if not isinstance(symbol, str) or type(opens) is not int or (opens % HOUR.value):
            raise ValueError(
                "Reference market requires symbol and exact hourly integer nanoseconds"
            )
        clock = pd.Timestamp(opens, unit="ns", tz="UTC")
        key = clock, symbol
        if key in refs:
            raise ValueError("Duplicate market reference key")
        finite = all(
            pd.notna(value) and 0 < float(value) < float("inf")
            for value in (opening, high, low, close)
        )
        if finite:
            price = _rounded_reference(close)
            if price > ZERO:
                refs[key] = Reference(symbol, clock, price, source_hash)
                disordered += not low <= min(opening, close) <= max(opening, close) <= high
    return refs, disordered


def last_reference(
    references: Mapping[tuple[pd.Timestamp, str], Reference],
    by_symbol: Mapping[str, list[pd.Timestamp]],
    symbol: str,
    at: pd.Timestamp,
) -> Reference | None:
    """Latest completed reference whose close is at or before ``at`` (W8.3 last valid mark)."""
    from bisect import bisect_right

    opens = by_symbol.get(symbol, [])
    index = bisect_right(opens, at - HOUR)
    return references[opens[index - 1], symbol] if index else None


def _body(schema: str, fields: Mapping[str, str]) -> tuple[str, ...]:
    return (
        schema,
        *sorted(
            (
                "price_unit=QUOTE_PER_BASE",
                "quantity_unit=BASE_ASSET",
                *(f"{key}={val}" for key, val in fields.items()),
            )
        ),
    )


def _delivery(
    source: str, scope: str, at: pd.Timestamp, value: tuple[str, ...], available: pd.Timestamp
) -> Delivery:
    key = ObservationKey(source, scope, at)
    return Delivery(
        observation_payload(key, "scenario-v1", 0, value, MeasurementKind.POINT),
        available,
        available,
    )


@dataclass(frozen=True, slots=True)
class ScenarioEvidence:
    ledger: CaptureLedger
    checkpoint: LedgerCheckpoint
    records: tuple[CatalogRecord, ...]
    instruments: Mapping[str, AccountInstrument]
    execution: ExecutionPolicy
    quotations: Mapping[tuple[pd.Timestamp, str], ScenarioQuote]
    unpriced_funding_events: int
    funding_attempted_events: int
    unpriced_after_first_reference: int


def prepare_evidence(
    path: Path,
    scenario_id: str,
    settlement: str,
    fold_roster: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
    decision_times: tuple[pd.Timestamp, ...],
    references: Mapping[tuple[pd.Timestamp, str], Reference],
    funding: pd.DataFrame,
    costs: ScenarioCost,
    terms: ScenarioTerms,
) -> ScenarioEvidence:
    """Capture scenario facts on a hypothetical clock, without issuing any funding witness."""
    if path.exists():
        raise ValueError("Scenario evidence requires a fresh ledger path")
    ledger = CaptureLedger(
        path,
        CaptureTrust(
            scenario_id, "HYPOTHETICAL_MODEL_CLOCK", hashlib.sha256(scenario_id.encode()).digest()
        ),
    )
    start_terms = start - 2 * HOUR
    stop_terms = end + HOUR
    deliveries: list[Delivery] = []
    records: list[CatalogRecord] = []
    accounts: dict[str, AccountInstrument] = {}
    metadata: dict[str, InstrumentMetadata] = {}
    for symbol in fold_roster:
        route = InstrumentIdentity(
            "scenario-venue", MarketClass.LINEAR_PERPETUAL, symbol, "modeled-fold-lifecycle"
        )
        assumed = hashlib.sha256(f"{scenario_id}:{symbol}".encode()).hexdigest()
        spec = InstrumentMetadata(
            route,
            symbol,
            symbol,
            settlement,
            settlement,
            settlement,
            1.0,
            QuantityUnit.BASE_ASSET,
            Payoff.LINEAR,
            start_terms,
            None,
            start_terms,
            stop_terms,
            QUOTES,
            FUNDING,
            assumed,
        )
        mapping = InstrumentMapping(
            spec.scope_id,
            spec.scope_id,
            spec.record_id,
            spec.record_id,
            start_terms,
            stop_terms,
            assumed,
        )
        for record in (spec, mapping):
            records.append(record)
            deliveries.append(
                _delivery(CATALOG, record.scope_id, start_terms, (record.record_id,), start_terms)
            )
        deliveries.append(
            _delivery(
                TERMS,
                spec.scope_id,
                start_terms,
                _body(
                    SCENARIO_TERMS_SCHEMA,
                    {
                        "scenario": scenario_id,
                        "metadata": spec.record_id,
                        "tick": terms.price_tick,
                        "step": terms.quantity_step,
                        "minimum_quantity": terms.minimum_quantity,
                        "minimum_notional": terms.minimum_notional,
                        "maximum_quantity": terms.maximum_quantity,
                    },
                ),
                start_terms,
            )
        )
        scope = FundingScope(route.instrument_id, FUNDING, "archive-observed-not-proven-complete")
        accounts[symbol] = AccountInstrument(InstrumentRoute(route, route), MARKS, scope)
        metadata[symbol] = spec

    quotations = {}
    for (_, symbol), reference in sorted(references.items()):
        available = reference.available_at
        if symbol not in metadata or not start - HOUR <= available <= end:
            continue
        spec = metadata[symbol]
        key = ObservationKey(MARKS, spec.scope_id, available)
        payload = reference_mark_payload(key, "scenario-v1", 0, spec.record_id, reference.close)
        deliveries.append(Delivery(payload, available, available))
    lag = pd.Timedelta(seconds=costs.latency_seconds)
    for stamp in decision_times:
        at = stamp + lag
        for symbol in fold_roster:
            reference = references.get((at.floor("h") - HOUR, symbol))
            if reference is None:
                continue
            quote = model_quote(reference, at, costs, terms)
            quotations[stamp, symbol] = quote
            fields = {
                "scenario": scenario_id,
                "reference_id": quote.reference.identity,
                "reference_close_ns": str(quote.reference.available_at.value),
                "bid": decimal_text(quote.bid),
                "ask": decimal_text(quote.ask),
                "bid_size": decimal_text(quote.size),
                "ask_size": decimal_text(quote.size),
            }
            spec = metadata[symbol]
            deliveries.append(
                _delivery(QUOTES, spec.scope_id, at, _body(SCENARIO_QUOTE_SCHEMA, fields), at)
            )

    by_symbol: dict[str, list[pd.Timestamp]] = {}
    for opened, symbol in sorted(references):
        by_symbol.setdefault(symbol, []).append(opened)
    funding_keys = set()
    unpriced = unpriced_late = 0
    for symbol, ns, rate, _ in funding.itertuples(index=False, name=None):
        if symbol not in accounts:
            continue
        clock = pd.Timestamp(ns, unit="ns", tz="UTC")
        if not start < clock <= end:
            continue
        key = (symbol, ns)
        if key in funding_keys:
            raise ValueError("Duplicate archived funding event key")
        funding_keys.add(key)
        if pd.isna(rate) or not abs(float(rate)) < 1:
            raise ValueError("Archived funding rate is invalid")
        # Valued at the last completed reference close, as W8.3 charges -carried * rate.
        reference = last_reference(references, by_symbol, symbol, clock)
        if reference is None:
            unpriced += 1
            # Before the first completed reference no modeled quote, fill or position exists.
            opens = by_symbol.get(symbol, [])
            unpriced_late += bool(opens) and opens[0] + HOUR <= clock
            continue
        spec = metadata[symbol]
        account = accounts[symbol]
        row = FundingObservation(
            spec.scope_id,
            spec.identity.venue,
            spec.identity.lifecycle_id,
            clock,
            f"archived-rate-{ns}",
            float(rate),
            settlement,
            spec.record_id,
            clock,
            float(reference.close),
        )
        payload = row.payload(account.funding_scope, "scenario-valued-archived-rate-1", 0)
        # Archived rate use is assigned to the hypothetical settlement clock.
        deliveries.append(Delivery(payload, clock, clock))

    ledger.capture(sorted(deliveries, key=lambda item: item.ingested_at))
    checkpoint = ledger.seal(end)
    execution = ExecutionPolicy(
        TERMS,
        settlement,
        lag.value,
        0,
        0,
        Decimal(costs.slippage_bps),
        Decimal(costs.fee_bps),
        scenario_id,
    )
    return ScenarioEvidence(
        ledger,
        checkpoint,
        tuple(records),
        accounts,
        execution,
        quotations,
        unpriced,
        len(funding_keys),
        unpriced_late,
    )


def replay_scenario(
    evidence: ScenarioEvidence,
    scenario_id: str,
    arm: str,
    targets: tuple[CapitalTarget, ...],
    risk: RiskPolicy,
    times: tuple[pd.Timestamp, ...],
    edges: tuple[pd.Timestamp, ...],
    *,
    conditional: bool,
) -> CapitalReplay:
    if evidence.execution.fee_assumption_id != scenario_id:
        raise ValueError("Scenario policy does not match the captured modeled evidence")
    if conditional and evidence.unpriced_after_first_reference:
        raise ValueError(
            "Observed-funding-only assumptions cannot silently drop unpriced observed funding rates"
        )
    return replay_capital_account(
        evidence.ledger,
        evidence.checkpoint,
        catalog_source_id=CATALOG,
        catalog_records=evidence.records,
        targets=targets,
        instruments=evidence.instruments,
        execution_policy=evidence.execution,
        risk_policy=risk,
        book_scope_id=f"{arm}-{CONDITIONAL_ACCOUNTING if conditional else OBSERVED_ACCOUNTING}",
        valuation_times=times,
        funding_edges=edges,
        scenario=HistoricalScenario(scenario_id, conditional),
    )
