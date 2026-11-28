"""Offline W9.5B exercise. Every market, account, receipt and timestamp in this file is invented.

The scenario runs authenticated synthetic receipts through C12 desired rows, capital-dependent
sizing, modeled cross-margin admission, the W9.5A IOC engine, actual-position funding and the
account-equity summary. An independent Decimal oracle at the bottom re-derives every expected
number from the declared scenario tables without importing the accounting implementation.
"""

import hashlib
import json
import tempfile
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import pandas as pd

from crypto_quant.accounting.capital_account import (
    AccountInstrument,
    RiskPolicy,
    reference_mark_payload,
)
from crypto_quant.accounting.funding.verified_funding import (
    CoverageWitness,
    FundingObservation,
    FundingScope,
)
from crypto_quant.execution.book_replay import (
    CAUSAL_TIE_POLICY_ID,
    CAUSAL_TIE_POLICY_SHA256,
    DesiredRow,
    desired_stream_sha256,
)
from crypto_quant.execution.capital_replay import (
    CapitalReplay,
    CapitalTarget,
    replay_capital_account,
    targets_from_c12,
)
from crypto_quant.execution.executable_market import QUOTE_SCHEMA, TERMS_SCHEMA, decimal_text
from crypto_quant.execution.fill_replay import ExecutionPolicy
from crypto_quant.execution.instruments import (
    InstrumentIdentity,
    InstrumentMapping,
    InstrumentMetadata,
    InstrumentRoute,
    MarketClass,
    Payoff,
    QuantityUnit,
)
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import (
    CaptureLedger,
    CaptureTrust,
    Delivery,
    observation_payload,
)

D = Decimal
F = Fraction
_BASE = pd.Timestamp("2033-03-01T00:00:00Z")
HOUR = 3600


def at(seconds: float) -> pd.Timestamp:
    return _BASE + pd.Timedelta(seconds, unit="s")


def hours(hour: int, second: int = 0) -> int:
    return hour * HOUR + second


def _body(schema, **fields):
    fields.update(price_unit="QUOTE_PER_BASE", quantity_unit="BASE_ASSET")
    return (schema, *sorted(f"{name}={value}" for name, value in fields.items()))


class CapitalScenario:
    """Invented two-or-more-instrument account with controlled receipt clocks."""

    def __init__(
        self,
        directory: Path,
        *,
        filename: str = "capital.sqlite",
        ledger_id: str = "w9-5b-synthetic-ledger",
        symbols: tuple[str, ...] = ("AAA", "BBB"),
        settlement: str = "USDQ",
        initial: str = "10000",
        initial_margin: str = "0.4",
        gross: str = "3",
        net: str = "2",
        leverage: str = "2.5",
        mark_age: int = 3 * HOUR,
        fee_bps: str = "10",
        slippage_bps: str = "5",
        tick: str = "0.01",
        step: str = "0.001",
        minimum_quantity: str = "0.001",
        minimum_notional: str = "5",
        maximum_quantity: str = "1000",
    ) -> None:
        self.ledger = CaptureLedger(
            Path(directory) / filename, CaptureTrust(ledger_id, "controlled-clock", b"w" * 32)
        )
        self.settlement = settlement
        self.execution_policy = ExecutionPolicy(
            "contract-rules",
            settlement,
            10**9,
            10**9,
            2 * 10**9,
            D(slippage_bps),
            D(fee_bps),
            "invented-fee",
        )
        self.risk_policy = RiskPolicy(
            D(initial), D(initial_margin), D(gross), D(net), D(leverage), mark_age * 10**9
        )
        self.deliveries: list[Delivery] = []
        self.records: list = []
        self.identity: dict[str, InstrumentIdentity] = {}
        self.metadata: dict[str, InstrumentMetadata] = {}
        self.scope: dict[str, FundingScope] = {}
        self.instruments: dict[str, AccountInstrument] = {}
        for symbol in symbols:
            self.add_instrument(
                symbol,
                tick=tick,
                step=step,
                minimum_quantity=minimum_quantity,
                minimum_notional=minimum_notional,
                maximum_quantity=maximum_quantity,
            )

    def deliver(self, payload: bytes, received: float, ingested: float | None = None) -> None:
        self.deliveries.append(
            Delivery(payload, at(received), at(received if ingested is None else ingested))
        )

    def entry(self, source, scope, event, available, value, *, revision=0, ingested=None):
        payload = observation_payload(
            ObservationKey(source, scope, at(event)),
            f"revision-{revision}",
            revision,
            value,
            MeasurementKind.POINT,
        )
        self.deliver(payload, available, ingested)

    def add_instrument(self, symbol, *, settlement=None, lifecycle="listing-1", **terms):
        identity = InstrumentIdentity(
            "invented-venue", MarketClass.LINEAR_PERPETUAL, symbol, lifecycle
        )
        currency = self.settlement if settlement is None else settlement
        metadata = InstrumentMetadata(
            identity,
            f"native-{symbol}-{lifecycle}",
            symbol,
            currency,
            currency,
            currency,
            1.0,
            QuantityUnit.BASE_ASSET,
            Payoff.LINEAR,
            at(-2 * HOUR),
            None,
            at(-2 * HOUR),
            at(400 * HOUR),
            "executable-bbo",
            "funding-feed",
            "c" * 64,
        )
        mapping = InstrumentMapping(
            metadata.scope_id,
            metadata.scope_id,
            metadata.record_id,
            metadata.record_id,
            at(-2 * HOUR),
            at(400 * HOUR),
            "d" * 64,
        )
        for record in (metadata, mapping):
            self.records.append(record)
            self.entry("catalog", record.scope_id, -2 * HOUR, -HOUR, (record.record_id,))
        fields = dict(
            metadata=metadata.record_id,
            tick=terms["tick"],
            step=terms["step"],
            minimum_quantity=terms["minimum_quantity"],
            minimum_notional=terms["minimum_notional"],
            maximum_quantity=terms["maximum_quantity"],
        )
        self.entry(
            "contract-rules",
            identity.instrument_id,
            -2 * HOUR,
            -HOUR,
            _body(TERMS_SCHEMA, **fields),
        )
        scope = FundingScope(identity.instrument_id, "funding-feed", f"complete-query-{symbol}")
        self.identity[symbol] = identity
        self.metadata[symbol] = metadata
        self.scope[symbol] = scope
        self.instruments[symbol] = AccountInstrument(
            InstrumentRoute(identity, identity), "reference-mark", scope
        )

    def mark(self, symbol, event, price, *, received=None, revision=0):
        metadata = self.metadata[symbol]
        key = ObservationKey("reference-mark", metadata.scope_id, at(event))
        payload = reference_mark_payload(
            key, f"revision-{revision}", revision, metadata.record_id, D(str(price))
        )
        self.deliver(payload, event if received is None else received)

    def quote(self, symbol, event, *, bid, ask, bid_size="500", ask_size="500", received=None):
        values = {
            name: decimal_text(D(str(value)))
            for name, value in dict(bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size).items()
        }
        self.entry(
            "executable-bbo",
            self.identity[symbol].instrument_id,
            event,
            event if received is None else received,
            _body(QUOTE_SCHEMA, **values),
        )

    def funding(self, symbol, settlement, price, rate, *, received=None, revision=0, **fields):
        metadata = self.metadata[symbol]
        identity = self.identity[symbol]
        base = FundingObservation(
            identity.instrument_id,
            identity.venue,
            identity.lifecycle_id,
            at(settlement),
            f"{symbol}-settlement-{settlement}",
            float(rate),
            self.settlement,
            metadata.record_id,
            at(settlement),
            float(price),
        )
        row = replace(base, **fields)
        self.deliver(
            row.payload(self.scope[symbol], f"revision-{revision}", revision),
            settlement if received is None else received,
        )
        return row.event_id

    def witness(self, symbol, left, right, *events, received=None, revision=0):
        scope = self.scope[symbol]
        row = CoverageWitness(
            scope.scope_id,
            at(left),
            at(right),
            tuple(sorted(events)),
            "e" * 64,
            "Invented exact retrieval",
        )
        self.deliver(
            row.payload(scope, f"proof-{revision}", revision),
            right if received is None else received,
        )

    def seal(self, through):
        self.ledger.capture(sorted(self.deliveries, key=lambda row: row.ingested_at))
        self.deliveries.clear()
        return self.ledger.seal(at(through))

    def run(self, targets, valuation_times, edges, *, pin=None, scope_id="w9-5b-account"):
        checkpoint = self.seal(valuation_times[-1]) if pin is None else pin
        return replay_capital_account(
            self.ledger,
            checkpoint,
            catalog_source_id="catalog",
            catalog_records=tuple(self.records),
            targets=tuple(targets),
            instruments=self.instruments,
            execution_policy=self.execution_policy,
            risk_policy=self.risk_policy,
            book_scope_id=scope_id,
            valuation_times=tuple(map(at, valuation_times)),
            funding_edges=tuple(map(at, edges)),
        )


def c12_rows(weights: dict[tuple[int, str], str]) -> tuple[DesiredRow, ...]:
    """C12 joint causal rows labelled at hour ``h - 1`` and usable at decision hour ``h``."""
    rows = []
    for (decision_hour, symbol), weight in sorted(weights.items()):
        label = at(hours(decision_hour - 1))
        rows.append(
            DesiredRow(
                0,
                label,
                symbol,
                f"invented-source-{symbol}",
                CAUSAL_TIE_POLICY_ID,
                CAUSAL_TIE_POLICY_SHA256,
                label,
                label + pd.Timedelta(hours=1),
                float(weight),
                "XSEC+B3",
            )
        )
    return tuple(rows)


# --------------------------------------------------------------------------- scenario tables
# All prices are invented and quote-per-base; rates are fractional per settlement.
MARK_TABLE = {
    "AAA": ((0, 100), (10, 110), (30, 108), (50, 104)),
    "BBB": ((0, 200), (10, 190), (30, 170), (50, 180)),
}
MISSING_MARK_HOURS = {"BBB": range(41, 47)}
QUOTES = {  # decision hour -> symbol -> (bid, ask, bid size, ask size); attempt is +2 s.
    1: {"AAA": ("99.95", "100", "500", "500"), "BBB": ("199.9", "200", "500", "10")},
    12: {"AAA": ("110", "110.05", "500", "500")},
    17: {"BBB": ("189.9", "190", "500", "500")},
    25: {"BBB": ("190", "190.1", "500", "500")},
    33: {"BBB": ("170", "170.1", "500", "500")},
    41: {"AAA": ("107.95", "108", "500", "500")},
}
WEIGHTS = {
    (1, "AAA"): "0.5",
    (1, "BBB"): "0.5",  # shared budget; BBB fills partially
    (2, "BBB"): "2",  # breaches leverage, net and margin
    (12, "AAA"): "0.25",  # profitable reduction from updated equity
    (17, "BBB"): "0.5",  # increase sized from updated equity
    (25, "AAA"): "0.4",
    (25, "BBB"): "0.3",  # increase suspended; reduction admitted
    (33, "BBB"): "-0.3",  # loss-making reversal
    (41, "AAA"): "0.25",  # same weight, updated capital
    (45, "AAA"): "0.3",  # suspended by a stale exposed mark
}
FORCED_EXITS = ((61, "BBB"),)  # no executable quote exists
EDGES = tuple(range(8, 73, 8))
VALUATION_HOURS = tuple(range(0, 73, 8))
OFF_GRID = (("AAA", hours(5), "0.0001"), ("BBB", hours(33, 2), "0.0002"))
CORRECTION = ("AAA", hours(5), "0.0003", hours(20))
LATE_WITNESS = ("AAA", 24, hours(26))


def mark_price(symbol: str, hour: int) -> int:
    return [price for start, price in MARK_TABLE[symbol] if start <= hour][-1]


def edge_rate(symbol: str, hour: int) -> str:
    if symbol == "AAA":
        return "-0.0001" if hour == 48 else "0.0001"
    return "0.0002"


def build(
    directory: Path,
    *,
    filename="capital.sqlite",
    drop_last_witness=False,
    quote_overrides=None,
    ledger_id="w9-5b-synthetic-ledger",
):
    scenario = CapitalScenario(directory, filename=filename, ledger_id=ledger_id)
    for symbol in MARK_TABLE:
        for hour in range(0, 73):
            if hour not in MISSING_MARK_HOURS.get(symbol, ()):
                scenario.mark(symbol, hours(hour), mark_price(symbol, hour))
    quotes = {h: dict(v) for h, v in QUOTES.items()}
    for (hour, symbol), values in (quote_overrides or {}).items():
        quotes.setdefault(hour, {})[symbol] = values
    for hour, rows in quotes.items():
        for symbol, (bid, ask, bid_size, ask_size) in rows.items():
            scenario.quote(
                symbol, hours(hour, 2), bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size
            )
    events: dict[tuple[str, int], list[str]] = {}

    def window(symbol, clock):
        return symbol, next(edge for edge in EDGES if hours(edge) >= clock)

    for symbol in MARK_TABLE:
        for hour in EDGES:
            received = hours(hour) if hour == EDGES[-1] else hours(hour, 10)
            events.setdefault((symbol, hour), []).append(
                scenario.funding(
                    symbol,
                    hours(hour),
                    mark_price(symbol, hour),
                    D(edge_rate(symbol, hour)),
                    received=received,
                )
            )
    for symbol, clock, rate in OFF_GRID:
        events.setdefault(window(symbol, clock), []).append(
            scenario.funding(
                symbol,
                clock,
                mark_price(symbol, clock // HOUR),
                D(rate),
                received=clock + 10,
            )
        )
    symbol, clock, rate, received = CORRECTION
    corrected = scenario.funding(
        symbol, clock, mark_price(symbol, clock // HOUR), D(rate), received=received, revision=1
    )
    if corrected not in events[window(symbol, clock)]:
        raise AssertionError("A correction must keep its logical funding event identity")
    for (symbol, hour), roster in events.items():
        if drop_last_witness and (symbol, hour) == ("AAA", EDGES[-1]):
            continue
        received = hours(hour) if hour == EDGES[-1] else hours(hour, 60)
        if (symbol, hour) == LATE_WITNESS[:2]:
            received = LATE_WITNESS[2]
        scenario.witness(symbol, hours(hour - 8), hours(hour), *roster, received=received)
    rows = c12_rows({(h, s): w for (h, s), w in WEIGHTS.items()})
    targets = targets_from_c12(rows, expected_desired_sha256=desired_stream_sha256(rows))
    forced = tuple(
        CapitalTarget(f"forced-exit-{s}-{h}", s, at(hours(h - 1)), at(hours(h)), F(0), True)
        for h, s in FORCED_EXITS
    )
    return scenario, (*targets, *forced), rows


def run_main(directory: Path, **options) -> tuple[CapitalScenario, CapitalReplay]:
    scenario, targets, _ = build(directory, **options)
    replay = scenario.run(targets, tuple(map(hours, VALUATION_HOURS)), tuple(map(hours, EDGES)))
    return scenario, replay


# ----------------------------------------------------------------------- independent oracle
_ORACLE_PREC = 60
_YEAR_SECONDS = D(365 * 24 * 3600)


class _OracleBook:
    """Separately written Decimal reference for the declared scenario rules only."""

    def __init__(self, *, drop_last_witness=False, quote_overrides=None):
        self.initial = D(10000)
        self.imf, self.gross_ratio, self.net_ratio, self.leverage = D("0.4"), D(3), D(2), D("2.5")
        self.fee_rate, self.slip = D("0.001"), D("0.0005")
        self.tick, self.step = D("0.01"), D("0.001")
        self.fills: list[tuple[int, str, Decimal, Decimal, Decimal]] = []  # t, sym, signed, px, fee
        self.drop_last_witness = drop_last_witness
        self.quotes = {h: dict(v) for h, v in QUOTES.items()}
        for (hour, symbol), values in (quote_overrides or {}).items():
            self.quotes.setdefault(hour, {})[symbol] = values

    # Market evidence ----------------------------------------------------------------------
    @staticmethod
    def mark(symbol, clock):
        hour = clock // HOUR
        while hour >= 0 and hour in MISSING_MARK_HOURS.get(symbol, ()):
            hour -= 1
        if hour < 0 or clock - hours(hour) > 3 * HOUR or hour > 72:
            return None
        return D(mark_price(symbol, hour))

    # Inventory ----------------------------------------------------------------------------
    def position(self, symbol, clock, *, inclusive):
        rows = [
            r
            for r in self.fills
            if r[1] == symbol and (r[0] <= clock if inclusive else r[0] < clock)
        ]
        qty = cost = realized = fees = D(0)
        for _, _, signed, price, fee in rows:
            fees += fee
            if qty == 0 or (qty > 0) == (signed > 0):
                qty, cost = qty + signed, cost + signed * price
                continue
            entry = cost / qty
            closing = signed if abs(signed) <= abs(qty) else -qty
            realized += -closing * (price - entry)
            remaining = qty + signed
            if remaining == 0:
                qty, cost = D(0), D(0)
            elif (remaining > 0) == (qty > 0):
                qty, cost = remaining, remaining * entry
            else:
                qty, cost = remaining, remaining * price
        return qty, cost, realized, fees

    # Funding ------------------------------------------------------------------------------
    def settlements(self):
        rows = []
        for symbol in MARK_TABLE:
            for hour in EDGES:
                received = hours(hour) if hour == EDGES[-1] else hours(hour, 10)
                rows.append(
                    [
                        symbol,
                        hours(hour),
                        D(mark_price(symbol, hour)),
                        [(received, D(edge_rate(symbol, hour)))],
                    ]
                )
        for symbol, clock, rate in OFF_GRID:
            rows.append(
                [symbol, clock, D(mark_price(symbol, clock // HOUR)), [(clock + 10, D(rate))]]
            )
        symbol, clock, rate, received = CORRECTION
        next(r for r in rows if r[:2] == [symbol, clock])[3].append((received, D(rate)))
        return rows

    def amount(self, row, rate):
        symbol, clock, price, _ = row
        quantity = self.position(symbol, clock, inclusive=False)[0]
        return -quantity * price * rate

    def known_funding(self, clock):
        total = D(0)
        for row in self.settlements():
            visible = [rate for received, rate in row[3] if received <= clock]
            if visible:
                total += self.amount(row, visible[-1])
        return total

    def economic_funding(self, clock):
        return sum(
            (self.amount(row, row[3][-1][1]) for row in self.settlements() if row[1] <= clock), D(0)
        )

    def witness_clock(self, symbol, edge):
        if self.drop_last_witness and (symbol, edge) == ("AAA", EDGES[-1]):
            return None
        if (symbol, edge) == LATE_WITNESS[:2]:
            return LATE_WITNESS[2]
        return hours(edge) if edge == EDGES[-1] else hours(edge, 60)

    def exposed(self, symbol, left, right):
        if self.position(symbol, left, inclusive=True)[0] != 0:
            return True
        return any(
            r[1] == symbol
            and left < r[0] < right
            and self.position(symbol, r[0], inclusive=True)[0] != 0
            for r in self.fills
        )

    def decision_unresolved(self, clock):
        for symbol in MARK_TABLE:
            for edge in EDGES:
                if hours(edge) > clock:
                    break
                proof = self.witness_clock(symbol, edge)
                if (proof is None or proof > clock) and self.exposed(
                    symbol, hours(edge - 8), hours(edge)
                ):
                    return True
        return False

    def reconciled_unresolved(self, clock):
        for symbol in MARK_TABLE:
            for edge in EDGES:
                left = hours(edge - 8)
                if left >= clock:
                    break
                if self.witness_clock(symbol, edge) is None and self.exposed(
                    symbol, left, min(hours(edge), clock)
                ):
                    return True
        return False

    # Account ------------------------------------------------------------------------------
    def account(self, clock, *, funding):
        realized = fees = unrealized = gross = net = D(0)
        missing = False
        quantities = {}
        for symbol in MARK_TABLE:
            qty, cost, r, f = self.position(symbol, clock, inclusive=True)
            realized, fees = realized + r, fees + f
            quantities[symbol] = (qty, cost)
            if qty == 0:
                continue
            mark = self.mark(symbol, clock)
            if mark is None:
                missing = True
                continue
            unrealized += qty * mark - cost
            gross += abs(qty * mark)
            net += qty * mark
        wallet = self.initial + realized - fees + funding
        return dict(
            wallet=wallet,
            realized=realized,
            fees=fees,
            funding=funding,
            unrealized=None if missing else unrealized,
            gross=None if missing else gross,
            net=None if missing else net,
            quantities=quantities,
        )

    def breaches(
        self,
        equity,
        gross,
        net,
        *,
        added_gross=0,
        long=0,
        short=0,
        margins=0,
        fees=0,
    ):
        free = equity - fees
        if free <= 0:
            return {"NONPOSITIVE_FREE_EQUITY"}
        total = gross + added_gross
        out = set()
        if total > free * self.gross_ratio:
            out.add("GROSS")
        if total > free * self.leverage:
            out.add("LEVERAGE")
        if max(abs(net + long), abs(net + short)) > free * self.net_ratio:
            out.add("NET")
        if gross * self.imf + margins > free:
            out.add("MARGIN")
        return out

    def after_trade(self, clock, symbol, signed, price, fee, funding):
        """Account values after a hypothetical fill at ``clock``, valued at current marks."""
        saved = self.fills
        self.fills = [*saved, (clock, symbol, signed, price, fee)]
        try:
            state = self.account(clock, funding=funding)
        finally:
            self.fills = saved
        return state["wallet"] + state["unrealized"], state["gross"], state["net"]

    def execution_price(self, bid, ask, buy):
        touch = D(ask) if buy else D(bid)
        slipped = touch * (1 + self.slip) if buy else touch * (1 - self.slip)
        price = (slipped // self.tick) * self.tick
        if buy and price < slipped:
            price += self.tick
        return touch, price

    def run(self):
        decisions = sorted(
            [(h, s, D(w), False) for (h, s), w in WEIGHTS.items()]
            + [(h, s, D(0), True) for h, s in FORCED_EXITS]
        )
        out = []
        for hour in sorted({h for h, *_ in decisions}):
            clock = hours(hour)
            reserves = []  # (symbol, signed move, gross increase, margin, fee)
            pending = []
            for _, symbol, weight, forced in [d for d in decisions if d[0] == hour]:
                state = self.account(clock, funding=self.known_funding(clock))
                unresolved = self.decision_unresolved(clock) or state["unrealized"] is None
                observed = (
                    None if state["unrealized"] is None else state["wallet"] + state["unrealized"]
                )
                equity = None if unresolved else observed
                mark = self.mark(symbol, clock)
                old = state["quantities"][symbol][0]
                row = dict(
                    hour=hour,
                    symbol=symbol,
                    weight=weight,
                    forced=forced,
                    equity=equity,
                    observed_equity=observed,
                    mark=mark,
                    old=old,
                )
                if weight == 0:
                    row.update(reason="submitted", requested=D(0), target=D(0))
                else:
                    basis = observed if equity is None else equity
                    if basis is None:
                        row.update(reason="unresolved_equity", requested=None, target=None)
                        out.append(row)
                        continue
                    raw = weight * basis / mark
                    target = (abs(raw) // self.step) * self.step * (1 if raw >= 0 else -1)
                    row.update(requested=raw)
                    reduction = target * old >= 0 and abs(target) <= abs(old)
                    if equity is None and not reduction:
                        row.update(reason="unresolved_equity", target=None)
                        out.append(row)
                        continue
                    delta = target - old
                    fee = abs(delta) * mark * self.fee_rate
                    if not (old * delta <= 0 and abs(delta) <= abs(old)):
                        e2, g2, n2 = self.after_trade(
                            clock, symbol, delta, mark, fee, state["funding"]
                        )
                        long = sum((x[1] for x in reserves if x[1] > 0), D(0))
                        short = sum((x[1] for x in reserves if x[1] < 0), D(0))
                        found = self.breaches(
                            e2,
                            g2,
                            n2,
                            long=long,
                            short=short,
                            added_gross=sum((x[2] for x in reserves), D(0)),
                            margins=sum((x[3] for x in reserves), D(0)),
                            fees=sum((x[4] for x in reserves), D(0)),
                        )
                        if found:
                            row.update(reason="risk_at_sizing", breaches=found, target=None)
                            out.append(row)
                            continue
                    if not (target * old >= 0 and abs(target) <= abs(old)):
                        increase = max(D(0), abs(target) - abs(old)) * mark
                        reserves.append((symbol, delta * mark, increase, increase * self.imf, fee))
                    row.update(
                        reason="submitted_reduction_only" if equity is None else "submitted",
                        target=target,
                    )
                pending.append(row)
                out.append(row)
            # IOC attempts two seconds later; independent fills do not interact in this scenario.
            for row in pending:
                symbol, target = row["symbol"], row["target"]
                attempt = clock + 2
                old = self.position(symbol, attempt, inclusive=False)[0]
                delta = target - old
                row["requested_order"] = abs(delta)
                if delta == 0:
                    row.update(status="NO_CHANGE", filled=D(0))
                    continue
                quote = self.quotes.get(hour, {}).get(symbol)
                if quote is None:
                    row.update(status="UNAVAILABLE", filled=D(0))
                    continue
                bid, ask, bid_size, ask_size = quote
                buy = delta > 0
                touch, price = self.execution_price(bid, ask, buy)
                admitted = (min(abs(delta), D(1000)) // self.step) * self.step
                filled = (min(admitted, D(ask_size if buy else bid_size)) // self.step) * self.step
                signed = filled if buy else -filled
                fee = filled * price * self.fee_rate
                self.fills.append((attempt, symbol, signed, price, fee))
                mid = (D(bid) + D(ask)) / 2
                row.update(
                    status="FILLED" if filled == abs(delta) else "PARTIAL",
                    filled=filled,
                    price=price,
                    fee=fee,
                    notional=filled * price,
                    touch=touch,
                    shortfall=(price - mid) * filled * (1 if buy else -1),
                )
        return out

    def summary(self):
        decisions = self.run()
        decision_samples, reconciled = [], []
        for hour in VALUATION_HOURS:
            clock = hours(hour)
            known = self.account(clock, funding=self.known_funding(clock))
            unknown = self.decision_unresolved(clock) or known["unrealized"] is None
            decision_samples.append(None if unknown else known["wallet"] + known["unrealized"])
            economic = self.account(clock, funding=self.economic_funding(clock))
            unknown = self.reconciled_unresolved(clock) or economic["unrealized"] is None
            economic["equity"] = None if unknown else economic["wallet"] + economic["unrealized"]
            reconciled.append((hour, economic))
        equities = [row["equity"] for _, row in reconciled]
        metrics = None
        if all(e is not None and e > 0 for e in equities):
            returns = [b / a - 1 for a, b in zip(equities, equities[1:], strict=False)]
            total = equities[-1] / equities[0] - 1
            elapsed = D(hours(VALUATION_HOURS[-1] - VALUATION_HOURS[0]))
            cagr = ((1 + total).ln() * _YEAR_SECONDS / elapsed).exp() - 1
            peak, drawdown = equities[0], D(0)
            for equity in equities[1:]:
                peak = max(peak, equity)
                drawdown = min(drawdown, equity / peak - 1)
            n = len(returns)
            mean = sum(returns, D(0)) / n
            sd = (sum(((r - mean) ** 2 for r in returns), D(0)) / (n - 1)).sqrt()
            scale = (_YEAR_SECONDS / D(8 * HOUR)).sqrt()
            metrics = dict(
                returns=returns,
                total_return=total,
                cagr=cagr,
                max_drawdown=drawdown,
                annualized_volatility=sd * scale,
                sharpe=mean / sd * scale,
            )
        turnover = sum((r.get("notional", D(0)) for r in decisions), D(0))
        return dict(
            decisions=decisions,
            decision_samples=decision_samples,
            reconciled=reconciled,
            metrics=metrics,
            turnover=turnover,
            fees=sum((r.get("fee", D(0)) for r in decisions), D(0)),
            funding=self.economic_funding(hours(72)),
        )


def oracle(**options) -> dict:
    with localcontext() as context:
        context.prec = _ORACLE_PREC
        return _OracleBook(**options).summary()


# ------------------------------------------------------------------------------ comparison
_TOL = D("1e-40")


def _close(actual, expected) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    with localcontext() as context:
        context.prec = _ORACLE_PREC
        value = D(actual.numerator) / D(actual.denominator) if isinstance(actual, F) else D(actual)
        return abs(value - D(expected)) <= _TOL


def _close_float(actual, expected) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    return abs(actual - float(expected)) <= 1e-12 * max(1.0, abs(float(expected)))


def compare(replay: CapitalReplay, expected: dict, symbols: dict[str, str]) -> list[str]:
    """Return every disagreement between the implementation and the oracle."""
    problems = []
    by_instrument = {v: k for k, v in symbols.items()}
    decisions = expected["decisions"]
    if len(decisions) != len(replay.sizing):
        return [f"sizing count {len(replay.sizing)} != {len(decisions)}"]
    ordered = sorted(replay.sizing, key=lambda x: (x.target.decision_at, x.target.symbol))
    orders = {o.order.target.source_target_id: o for o in replay.execution.orders}
    for row, actual in zip(decisions, ordered, strict=True):
        label = f"h{row['hour']}:{row['symbol']}"
        reason = actual.reason.split(":")[0]
        if reason != row["reason"]:
            problems.append(f"{label} reason {actual.reason} != {row['reason']}")
        if row.get("breaches") and set(actual.reason.split(":")[1].split("+")) != row["breaches"]:
            problems.append(f"{label} breaches {actual.reason} != {row['breaches']}")
        for name, value in (
            ("equity", actual.account.equity),
            ("observed_equity", actual.account.observed_equity),
            ("requested", actual.requested_quantity),
            ("target", actual.admitted_target_quantity),
        ):
            if not _close(value, row.get(name)):
                problems.append(f"{label} {name} {value} != {row.get(name)}")
        order = orders.get(actual.sizing_id)
        if row.get("target") is None:
            if order is not None:
                problems.append(f"{label} unexpected order")
            continue
        if order is None or str(order.status) != row["status"]:
            problems.append(f"{label} status {order and order.status} != {row['status']}")
            continue
        fill = order.fill
        if not _close(order.order.requested_quantity, row["requested_order"]):
            problems.append(f"{label} order quantity")
        if row["status"] in ("FILLED", "PARTIAL"):
            if fill is None:
                problems.append(f"{label} missing fill")
                continue
            for name, value in (
                ("filled", fill.quantity),
                ("price", fill.price),
                ("fee", fill.fee),
                ("notional", fill.notional),
                ("shortfall", fill.execution_shortfall),
            ):
                if not _close(value, row[name]):
                    problems.append(f"{label} {name} {value} != {row[name]}")
        elif fill is not None:
            problems.append(f"{label} unexpected fill")
    for state, value in zip(replay.valuations, expected["decision_samples"], strict=True):
        if not _close(state.equity, value):
            problems.append(f"decision-time equity at {state.cutoff}: {state.equity} != {value}")
    for sample, (hour, row) in zip(replay.reconciled, expected["reconciled"], strict=True):
        for name in (
            "wallet",
            "realized",
            "fees",
            "funding",
            "unrealized",
            "gross",
            "net",
            "equity",
        ):
            value = getattr(
                sample, {"realized": "realized_pnl", "unrealized": "unrealized_pnl"}.get(name, name)
            )
            if not _close(value, row[name]):
                problems.append(f"reconciled h{hour} {name} {value} != {row[name]}")
        quantities = {by_instrument[k]: v for k, v in sample.open_quantities}
        for symbol, (qty, _) in row["quantities"].items():
            if not _close(quantities.get(symbol, F(0)), qty):
                problems.append(f"reconciled h{hour} {symbol} quantity")
    perf, metrics = replay.performance, expected["metrics"]
    if metrics is None:
        if perf.total_return is not None or perf.cagr is not None or perf.sharpe is not None:
            problems.append("incomplete path reported performance")
    else:
        for name in ("total_return", "max_drawdown"):
            if not _close(getattr(perf, name), metrics[name]):
                problems.append(f"{name} {getattr(perf, name)} != {metrics[name]}")
        for a, b in zip(perf.periodic_returns or (), metrics["returns"], strict=True):
            if not _close(a, b):
                problems.append("periodic return")
        for name in ("cagr", "annualized_volatility", "sharpe"):
            if not _close_float(getattr(perf, name), metrics[name]):
                problems.append(f"{name} {getattr(perf, name)} != {metrics[name]}")
    for name, value in (("turnover", perf.turnover_notional), ("fees", perf.fees)):
        if not _close(value, expected[name]):
            problems.append(f"{name} {value} != {expected[name]}")
    if not _close(replay.reconciled[-1].funding, expected["funding"]):
        problems.append("terminal funding")
    return problems


# ---------------------------------------------------------------------------- reporting
def _text(value):
    if isinstance(value, F):
        return str(value) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    return value


def _approx(value):
    if value is None:
        return None
    with localcontext() as context:
        context.prec = 30
        return (
            str(D(value.numerator) / D(value.denominator)) if isinstance(value, F) else str(value)
        )


def describe(replay: CapitalReplay, symbols: dict[str, str]) -> dict:
    names = {v: k for k, v in symbols.items()}
    orders = {o.order.target.source_target_id: o for o in replay.execution.orders}
    sizing = []
    for row in replay.sizing:
        order = orders.get(row.sizing_id)
        sizing.append(
            {
                "symbol": row.target.symbol,
                "decision_at": row.target.decision_at,
                "source_target_id": row.target.source_target_id,
                "weight": _text(row.target.weight),
                "forced_exit": row.target.forced_exit,
                "account_state_id": row.account.state_id,
                "decision_equity": _approx(row.account.equity),
                "observed_equity": _approx(row.account.observed_equity),
                "available_margin": _approx(row.account.available_margin),
                "account_flags": list(row.account.flags),
                "sizing_mark": None if row.sizing_mark is None else _approx(row.sizing_mark.price),
                "sizing_mark_binding": None
                if row.sizing_mark is None
                else row.sizing_mark.receipt.binding_id,
                "requested_quantity": _approx(row.requested_quantity),
                "admitted_target_quantity": row.admitted_target_quantity,
                "reason": row.reason,
                "sizing_id": row.sizing_id,
                "order": None
                if order is None
                else {
                    "status": order.status,
                    "reason": order.reason,
                    "requested": order.order.requested_quantity,
                    "side": order.order.side,
                    "attempt_at": order.order.attempt_at,
                    "filled": None if order.fill is None else order.fill.quantity,
                    "price": None if order.fill is None else order.fill.price,
                    "fee": None if order.fill is None else order.fill.fee,
                    "notional": None if order.fill is None else order.fill.notional,
                    "execution_shortfall": None
                    if order.fill is None
                    else order.fill.execution_shortfall,
                    "fill_id": None if order.fill is None else order.fill.fill_id,
                },
            }
        )
    funding = [
        {
            "symbol": names[x.event.instrument_id],
            "settlement_at": x.event.settlement_at,
            "provider_event_id": x.event.provider_event_id,
            "event_id": x.event.event_id,
            "rate": repr(x.event.rate),
            "settlement_price": repr(x.event.settlement_price),
            "owned_quantity": x.ownership.quantity,
            "position_id": x.ownership.position_id,
            "receipt": x.receipt.binding_id,
            "received_at": x.receipt.ingested_at,
            "amount": _approx(x.amount),
        }
        for x in replay.reconciled_funding.cashflows
    ]
    recognition = [
        {
            "recognized_at": x.recognized_at,
            "event_id": x.settlement.event.event_id,
            "settlement_at": x.settlement.event.settlement_at,
            "previous_amount": _approx(x.previous_amount),
            "cash_delta": _approx(x.cash_delta),
        }
        for x in replay.funding_recognition
    ]
    perf = replay.performance
    return {
        "account_id": replay.timeline[0].account_id if replay.timeline else None,
        "sizing": sizing,
        "funding_settlements": funding,
        "funding_recognition": recognition,
        "decision_time_valuations": [
            {
                "cutoff": x.cutoff,
                "equity": _approx(x.equity),
                "observed_equity": _approx(x.observed_equity),
                "wallet": _approx(x.wallet),
                "flags": list(x.flags),
                "state_id": x.state_id,
            }
            for x in replay.valuations
        ],
        "reconciled": [
            {
                "timestamp": x.timestamp,
                "wallet": _approx(x.wallet),
                "realized_pnl": _approx(x.realized_pnl),
                "fees": _approx(x.fees),
                "funding": _approx(x.funding),
                "unrealized_pnl": _approx(x.unrealized_pnl),
                "equity": _approx(x.equity),
                "gross": _approx(x.gross),
                "net": _approx(x.net),
                "leverage": _approx(x.leverage),
                "flags": list(x.flags),
                "open_quantities": {names[k]: _approx(v) for k, v in x.open_quantities},
            }
            for x in replay.reconciled
        ],
        "performance": {
            "initial_equity": _approx(perf.initial_equity),
            "final_marked_equity": _approx(perf.final_equity),
            "terminal_cash_wallet": _approx(perf.terminal_cash),
            "total_return": _approx(perf.total_return),
            "cagr": perf.cagr,
            "max_drawdown": _approx(perf.max_drawdown),
            "annualized_volatility": perf.annualized_volatility,
            "sharpe": perf.sharpe,
            "risk_free_rate": "0",
            "sampling": "8 h regular marked grid, 365-day year, sample variance",
            "turnover_notional": _approx(perf.turnover_notional),
            "fees": _approx(perf.fees),
            "observed_funding": _approx(perf.observed_funding),
            "complete_funding": _approx(perf.complete_funding),
            "terminal_gross": _approx(perf.terminal_gross),
            "max_gross": _approx(perf.max_gross),
            "terminal_leverage": _approx(perf.terminal_leverage),
            "max_leverage": _approx(perf.max_leverage),
            "fill_ratio": _approx(perf.fill_ratio),
            "unresolved_orders": perf.unresolved_orders,
        },
        "decision_time_performance_total_return": _approx(
            replay.decision_time_performance.total_return
        ),
    }


def _digest(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def demonstrate(directory: Path) -> dict:
    scenario, replay = run_main(directory, filename="main.sqlite")
    symbols = {s: i.instrument_id for s, i in scenario.identity.items()}
    _, again = run_main(directory, filename="main-repeat.sqlite")
    main = describe(replay, symbols)
    if _digest(main) != _digest(describe(again, symbols)):
        raise AssertionError("Repeated execution produced a different account path")
    problems = compare(replay, oracle(), symbols)
    _, incomplete = run_main(directory, filename="incomplete.sqlite", drop_last_witness=True)
    problems += compare(incomplete, oracle(drop_last_witness=True), symbols)
    richer = {(12, "AAA"): ("112", "112.05", "500", "500")}
    _, feedback = run_main(directory, filename="feedback.sqlite", quote_overrides=richer)
    problems += compare(feedback, oracle(quote_overrides=richer), symbols)
    if problems:
        raise AssertionError("Independent oracle disagreement:\n" + "\n".join(problems))

    def quantity(run, hour, symbol):
        return next(
            x.admitted_target_quantity
            for x in run.sizing
            if x.target.symbol == symbol and x.target.decision_at == at(hours(hour))
        )

    if quantity(feedback, 41, "AAA") == quantity(replay, 41, "AAA") or any(
        quantity(feedback, h, s) != quantity(replay, h, s) for h, s in ((1, "AAA"), (12, "AAA"))
    ):
        raise AssertionError("Capital feedback did not change only the later sizing decision")
    return {
        "matched_independent_oracle": True,
        "oracle_precision_digits": _ORACLE_PREC,
        "oracle_tolerance": str(_TOL),
        "repeated_execution_digest": _digest(main),
        "repeated_execution_identical": True,
        "execution_policy_id": scenario.execution_policy.policy_id,
        "risk_policy_id": scenario.risk_policy.policy_id,
        "instruments": symbols,
        "main": main,
        "incomplete_variant": {
            "change": "AAA coverage witness for the terminal window (64h, 72h] is never received",
            "performance": describe(incomplete, symbols)["performance"],
            "terminal_reconciled": describe(incomplete, symbols)["reconciled"][-1],
        },
        "capital_feedback_variant": {
            "change": "AAA bid at the 12h reduction is 112 instead of 110 (larger realized gain)",
            "aaa_41h_target_main": quantity(replay, 41, "AAA"),
            "aaa_41h_target_variant": quantity(feedback, 41, "AAA"),
            "aaa_41h_target_from_initial_capital": str(D("0.25") * 10000 / 108),
            "earlier_targets_identical": True,
        },
    }


def main():
    with tempfile.TemporaryDirectory() as temp:
        result = demonstrate(Path(temp))
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
