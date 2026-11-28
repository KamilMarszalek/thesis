"""SP550 event-interval funding for one authenticated C13 perpetual book."""

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from math import fsum, isclose, isfinite

import pandas as pd

from crypto_quant.execution.book_replay import BookReplay, MarketAdmission, VerifiedBookReplay
from crypto_quant.execution.book_tracking import BookStep, PositionStep
from crypto_quant.portfolio.sleeves.persistence import HOUR, FoldSchedule
from crypto_quant.predictions.contracts import canonical_metadata_bytes
from crypto_quant.provenance.observations import require_identifier

_CLOSE_OFFSET = HOUR - pd.Timedelta(milliseconds=1)
_RECONCILIATION_ATOL = 1e-12
_HEX = frozenset("0123456789abcdef")


class FundingCoverage(Enum):
    COMPLETE = "COMPLETE"
    UNKNOWN_START = "UNKNOWN_START"
    INTERNAL_GAP = "INTERNAL_GAP"
    UNKNOWN_END = "UNKNOWN_END"
    NO_ARCHIVE = "NO_ARCHIVE"
    UNKNOWN = "UNKNOWN"


_ARCHIVE_ORDER = {
    FundingCoverage.UNKNOWN_START.value: 0,
    FundingCoverage.COMPLETE.value: 1,
    FundingCoverage.INTERNAL_GAP.value: 1,
    FundingCoverage.UNKNOWN_END.value: 2,
    FundingCoverage.NO_ARCHIVE.value: 3,
}


@dataclass(frozen=True, slots=True)
class FundingInstrument:
    symbol: str
    market_source_id: str
    funding_source_id: str
    epoch_id: str
    epoch_start: pd.Timestamp
    epoch_end_exclusive: pd.Timestamp


@dataclass(frozen=True, slots=True)
class FundingReceipt:
    """Upstream evidence identifier and actual receipt clock, independent of settlement time."""

    sha256: str
    received_at: pd.Timestamp


@dataclass(frozen=True, slots=True)
class FundingEvent:
    fold: int
    symbol: str
    source_id: str
    epoch_id: str
    timestamp: pd.Timestamp
    rate: float
    receipt: FundingReceipt


@dataclass(frozen=True, slots=True)
class InstrumentFundingEvent:
    """C14 event with a source-declared canonical instrument identity."""

    event: FundingEvent
    instrument_id: str

    def __post_init__(self) -> None:
        if type(self.event) is not FundingEvent:
            raise ValueError("Expected a typed C14 funding event")
        require_identifier(self.instrument_id)


def require_funding_event_instrument(
    funding: InstrumentFundingEvent, admission: MarketAdmission
) -> None:
    """Check C14 event identity against selected terms without settling or assuming coverage."""
    if type(funding) is not InstrumentFundingEvent or type(admission) is not MarketAdmission:
        raise ValueError("Expected a funding event with explicit identity and C13 admission")
    event = funding.event
    execution = admission.decision.execution.record
    execution.require_execution_terms()
    if (
        type(event.fold) is not int
        or not all(_identity(value) for value in (event.symbol, event.source_id, event.epoch_id))
        or (funding.instrument_id, event.fold, event.symbol, event.source_id, event.epoch_id)
        != (
            execution.identity.instrument_id,
            admission.fold,
            execution.identity.symbol,
            execution.funding_source_id,
            execution.identity.lifecycle_id,
        )
    ):
        raise ValueError(
            "Funding event does not match the admitted instrument, source, or lifecycle"
        )
    if not execution.valid_from <= _utc(event.timestamp) < execution.valid_to:
        raise ValueError("Funding event falls outside the selected instrument metadata interval")


@dataclass(frozen=True, slots=True)
class FundingInterval:
    fold: int
    timestamp: pd.Timestamp
    symbol: str
    source_id: str
    epoch_id: str
    coverage: FundingCoverage
    receipt: FundingReceipt | None
    events: tuple[FundingEvent, ...] = ()

    @property
    def settlement_end(self) -> pd.Timestamp:
        return self.timestamp + _CLOSE_OFFSET

    @property
    def settlement_start(self) -> pd.Timestamp:
        return self.settlement_end - HOUR


def _utc(stamp: pd.Timestamp) -> pd.Timestamp:
    if type(stamp) is not pd.Timestamp or str(stamp.tz) != "UTC":
        raise ValueError("Expected an explicit UTC pandas timestamp")
    try:
        return stamp.as_unit("ns")
    except (OverflowError, ValueError) as exc:
        raise ValueError("UTC timestamp is outside nanosecond range") from exc


def _identity(value: str) -> bool:
    return type(value) is str and bool(value) and value == value.strip()


def _digest(value: str) -> bool:
    return type(value) is str and len(value) == 64 and set(value) <= _HEX


def _finite(value: float) -> float:
    if type(value) not in (float, int):
        raise ValueError("Expected a finite binary64 number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite binary64 number") from exc
    if not isfinite(number):
        raise ValueError("Expected a finite binary64 number")
    return number


def _receipt(receipt: FundingReceipt, earliest: pd.Timestamp) -> tuple[str, str]:
    if type(receipt) is not FundingReceipt or not _digest(receipt.sha256):
        raise ValueError("Missing or malformed funding receipt")
    received = _utc(receipt.received_at)
    if received < earliest:
        raise ValueError("Funding receipt predates the observation it attests")
    return receipt.sha256, received.isoformat()


def _instrument_keys(
    instruments: tuple[FundingInstrument, ...], left: pd.Timestamp, right: pd.Timestamp
) -> dict[str, FundingInstrument]:
    if type(instruments) is not tuple or not instruments:
        raise ValueError("Expected immutable funding instrument mappings")
    result = {}
    for item in instruments:
        if type(item) is not FundingInstrument or not all(
            _identity(v)
            for v in (item.symbol, item.market_source_id, item.funding_source_id, item.epoch_id)
        ):
            raise ValueError("Invalid funding instrument identity")
        if item.symbol in result:
            raise ValueError("Duplicate funding instrument symbol")
        if not (
            _utc(item.epoch_start) <= left + pd.Timedelta(1, unit="ns")
            and right < _utc(item.epoch_end_exclusive)
        ):
            raise ValueError("Funding epoch must contain the full carried settlement scope")
        result[item.symbol] = item
    return result


def _validate_event(
    event: FundingEvent,
    row: FundingInterval,
    previous: pd.Timestamp,
    coverage_receipt: FundingReceipt,
) -> tuple[str, str, tuple[str, str]]:
    if type(event) is not FundingEvent:
        raise ValueError("Expected typed funding event")
    if type(event.fold) is not int or event.fold != row.fold:
        raise ValueError("Funding event fold mismatch")
    for kind, value, expected in (
        ("symbol", event.symbol, row.symbol),
        ("source", event.source_id, row.source_id),
        ("epoch", event.epoch_id, row.epoch_id),
    ):
        if not _identity(value) or value != expected:
            raise ValueError(f"Funding event {kind} mismatch")
    time = _utc(event.timestamp)
    if not row.settlement_start < time <= row.settlement_end:
        raise ValueError("Funding event is outside its declared settlement interval")
    if time <= previous:
        raise ValueError("Funding events have a duplicate timestamp or incorrect order")
    receipt = _receipt(event.receipt, time)
    if event.receipt.received_at > coverage_receipt.received_at:
        raise ValueError("Funding event receipt postdates the complete interval receipt")
    return time.isoformat(), float(_finite(event.rate)).hex(), receipt


def funding_tape_sha256(
    schedule: FoldSchedule,
    market_tape_sha256: str,
    instruments: tuple[FundingInstrument, ...],
    intervals: tuple[FundingInterval, ...],
) -> str:
    """Validate exact coverage and hash it. Expected pins must come from a trusted issuer."""
    if type(schedule) is not FoldSchedule or type(schedule.fold) is not int:
        raise ValueError("Expected one typed settlement fold")
    if not _digest(market_tape_sha256):
        raise ValueError("Missing or malformed C13 market tape digest")
    left = _utc(schedule.start) + _CLOSE_OFFSET - HOUR
    right = _utc(schedule.end_exclusive) + _CLOSE_OFFSET - HOUR
    bindings = _instrument_keys(instruments, left, right)
    if type(intervals) is not tuple:
        raise ValueError("Expected immutable funding interval rows")
    records = {}
    for row in intervals:
        if (
            type(row) is not FundingInterval
            or type(row.fold) is not int
            or row.fold != schedule.fold
        ):
            raise ValueError("Funding interval fold mismatch")
        timestamp = _utc(row.timestamp)
        if (
            timestamp != timestamp.floor("h")
            or not schedule.start <= timestamp < schedule.end_exclusive
        ):
            raise ValueError("Funding interval must use an exact in-fold UTC hour")
        if not _identity(row.symbol) or row.symbol not in bindings:
            raise ValueError("Unsupported funding interval symbol")
        binding = bindings[row.symbol]
        if not _identity(row.source_id) or row.source_id != binding.funding_source_id:
            raise ValueError("Funding interval source mismatch")
        if not _identity(row.epoch_id) or row.epoch_id != binding.epoch_id:
            raise ValueError("Funding interval epoch mismatch")
        key = (timestamp, row.symbol)
        if key in records:
            raise ValueError("duplicate funding interval key")
        if type(row.coverage) is not FundingCoverage or type(row.events) is not tuple:
            raise ValueError("Invalid coverage declaration or event sequence")
        receipt = row.receipt
        if row.coverage is not FundingCoverage.UNKNOWN and receipt is None:
            raise ValueError("Missing funding interval receipt")
        if row.events and (row.coverage is not FundingCoverage.COMPLETE or receipt is None):
            raise ValueError("Funding event sequence requires COMPLETE coverage")
        evidence = None if receipt is None else _receipt(receipt, row.settlement_end)
        event_records = []
        previous = row.settlement_start
        if receipt is not None:
            for event in row.events:
                event_records.append(_validate_event(event, row, previous, receipt))
                previous = event.timestamp
        records[key] = (
            timestamp.isoformat(),
            row.symbol,
            row.source_id,
            row.epoch_id,
            row.coverage.value,
            evidence,
            event_records,
        )
    if len(records) != len(schedule.grid) * len(bindings):
        raise ValueError("missing required funding interval key")
    rows = [records[key] for key in sorted(records)]
    last_rank: dict[str, int] = {}
    no_archive = _ARCHIVE_ORDER[FundingCoverage.NO_ARCHIVE.value]
    for _, symbol, _, _, status, _, _ in rows:
        rank = _ARCHIVE_ORDER.get(status)
        if rank is None:
            continue
        previous_rank = last_rank.get(symbol, rank)
        if rank != previous_rank and (
            rank < previous_rank or rank == no_archive or previous_rank == no_archive
        ):
            raise ValueError("Inconsistent coverage ordering for the authenticated archive")
        last_rank[symbol] = rank
    roster = [
        (
            symbol,
            item.market_source_id,
            item.funding_source_id,
            item.epoch_id,
            _utc(item.epoch_start).isoformat(),
            _utc(item.epoch_end_exclusive).isoformat(),
        )
        for symbol, item in sorted(bindings.items())
    ]
    payload = {
        "schema": "SP550_C14_FUNDING_TAPE_V1",
        "fold": schedule.fold,
        "start": _utc(schedule.start).isoformat(),
        "end_exclusive": _utc(schedule.end_exclusive).isoformat(),
        "market_tape_sha256": market_tape_sha256,
        "instruments": roster,
        "intervals": rows,
    }
    return sha256(canonical_metadata_bytes(payload)).hexdigest()


@dataclass(frozen=True, slots=True)
class FundingEvents:
    """Immutable validated funding tape, without a filesystem or market-data loader."""

    schedule: FoldSchedule
    market_tape_sha256: str
    instruments: tuple[FundingInstrument, ...]
    intervals: tuple[FundingInterval, ...]
    expected_sha256: str

    def __post_init__(self) -> None:
        digest = funding_tape_sha256(
            self.schedule, self.market_tape_sha256, self.instruments, self.intervals
        )
        if not _digest(self.expected_sha256) or digest != self.expected_sha256:
            raise ValueError("Funding tape digest does not match the trusted pin")
        object.__setattr__(
            self, "instruments", tuple(sorted(self.instruments, key=lambda v: v.symbol))
        )
        object.__setattr__(
            self,
            "intervals",
            tuple(sorted(self.intervals, key=lambda row: (row.timestamp, row.symbol))),
        )

    def events_between(
        self, symbol: str, start_exclusive: pd.Timestamp, end_inclusive: pd.Timestamp
    ) -> tuple[FundingEvent, ...]:
        """Return authenticated events in the supplied range. Coverage remains explicit."""
        start, end = _utc(start_exclusive), _utc(end_inclusive)
        if (
            not self.intervals[0].settlement_start
            <= start
            < end
            <= self.intervals[-1].settlement_end
        ):
            raise ValueError("Funding query is outside the authenticated settlement interval")
        if not _identity(symbol) or symbol not in {item.symbol for item in self.instruments}:
            raise ValueError("Unknown funding symbol")
        return tuple(
            event
            for row in self.intervals
            if row.symbol == symbol
            for event in row.events
            if start < event.timestamp <= end
        )


@dataclass(frozen=True, slots=True)
class Settlement:
    event: FundingEvent
    cashflow: float


@dataclass(frozen=True, slots=True)
class FundingPosition:
    interval: FundingInterval
    carried_notional: float
    settlements: tuple[Settlement, ...]
    observed_cashflow: float

    @property
    def complete_cashflow(self) -> float | None:
        if self.interval.coverage is FundingCoverage.COMPLETE:
            return self.observed_cashflow
        return None


@dataclass(frozen=True, slots=True)
class FundingTotals:
    observed_cashflow: float
    event_count: int
    covered_intervals: int
    unknown_intervals: int
    unknown_exposed_intervals: int
    unknown_gross_notional: float

    @property
    def funding_fully_known(self) -> bool:
        return self.unknown_exposed_intervals == 0

    @property
    def complete_cashflow(self) -> float | None:
        return self.observed_cashflow if self.funding_fully_known else None


@dataclass(frozen=True, slots=True)
class FundingStep:
    timestamp: pd.Timestamp
    settlement_end: pd.Timestamp
    positions: tuple[FundingPosition, ...]
    totals: FundingTotals
    interval_method_cashflow: float


@dataclass(frozen=True, slots=True)
class FundingReplay:
    schedule: FoldSchedule
    funding_tape_sha256: str
    market_tape_sha256: str
    desired_sha256: str
    steps: tuple[FundingStep, ...]
    totals: FundingTotals


def _carried(book: BookReplay, tape: FundingEvents) -> dict[tuple[pd.Timestamp, str], float]:
    """Check the C13 boundary and preserve the settled lot independently of its next trade."""
    if book.schedule != tape.schedule:
        raise ValueError("Funding and C13 fold mismatch")
    if not _digest(book.tape_sha256) or book.tape_sha256 != tape.market_tape_sha256:
        raise ValueError("Funding was bound to a different C13 market tape")
    if not _digest(book.desired_sha256):
        raise ValueError("Malformed C13 desired stream digest")
    symbols = tuple(item.symbol for item in tape.instruments)
    if book.symbols != symbols:
        raise ValueError("Funding and C13 symbol roster mismatch")
    if type(book.steps) is not tuple or len(book.steps) != len(book.schedule.grid):
        raise ValueError("Missing or extra C13 steps")
    previous_quantity = dict.fromkeys(symbols, 0.0)
    previous_mark: dict[str, float | None] = dict.fromkeys(symbols)
    carried = {}
    for u, step in zip(book.schedule.grid, book.steps, strict=True):
        if (
            type(step) is not BookStep
            or _utc(step.timestamp) != u
            or _utc(step.use_at) != u + HOUR
            or not book.schedule.start <= _utc(step.target_finalized_at) <= u
        ):
            raise ValueError("C13 clock does not match the settlement fold")
        if type(step.positions) is not tuple or len(step.positions) != len(symbols):
            raise ValueError("C13 position roster does not match funding")
        for p, binding in zip(step.positions, tape.instruments, strict=True):
            if type(p) is not PositionStep or (p.symbol, p.source_id) != (
                binding.symbol,
                binding.market_source_id,
            ):
                raise ValueError("C13 position symbol or market source mismatch")
            symbol = binding.symbol
            if p.previous_mark is not None and _finite(p.previous_mark) <= 0:
                raise ValueError("Invalid C13 preceding reference mark")
            if (
                _finite(p.pre_quantity) != previous_quantity[symbol]
                or p.previous_mark != previous_mark[symbol]
            ):
                raise ValueError("C13 carry does not match the prior settled position")
            carried[u, symbol] = _finite(p.carried_notional)
            previous_quantity[symbol] = _finite(p.post_quantity)
            if p.mark is not None and _finite(p.mark) <= 0:
                raise ValueError("Invalid C13 reference mark")
            if p.post_quantity != 0 and p.mark is None:
                raise ValueError("Missing reference mark for carried C13 inventory")
            previous_mark[symbol] = p.mark
    return carried


def _checked_sum(values: Iterable[float]) -> float:
    try:
        return _finite(fsum(values))
    except (OverflowError, ValueError) as exc:
        raise ValueError("Funding reduction must be finite") from exc


def _funding_cashflow(signed_notional: float, rate: float) -> float:
    """A positive fractional rate debits longs and credits shorts."""
    return _finite(-signed_notional * _finite(rate))


def _totals(positions: tuple[FundingPosition, ...], observed: float) -> FundingTotals:
    unknown = tuple(p for p in positions if p.interval.coverage is not FundingCoverage.COMPLETE)
    return FundingTotals(
        observed,
        sum(len(p.settlements) for p in positions),
        len(positions) - len(unknown),
        len(unknown),
        sum(p.carried_notional != 0 for p in unknown),
        _checked_sum(abs(p.carried_notional) for p in unknown),
    )


def _event_walk(
    tape: FundingEvents,
    edges: tuple[pd.Timestamp, ...],
    carried: dict[tuple[pd.Timestamp, str], float],
) -> tuple[dict[tuple[pd.Timestamp, str], list[Settlement]], list[float]]:
    by_cell: dict[tuple[pd.Timestamp, str], list[Settlement]] = {}
    cash = [0.0] * len(edges)
    grid = tape.schedule.grid
    events = (event for row in tape.intervals for event in row.events)
    for event in sorted(events, key=lambda value: (value.symbol, value.timestamp)):
        index = bisect_left(edges, event.timestamp)
        key = (grid[index], event.symbol)
        amount = _funding_cashflow(carried[key], event.rate)
        by_cell.setdefault(key, []).append(Settlement(event, amount))
        cash[index] = _finite(cash[index] + amount)
    return by_cell, cash


def canonical_funding(book: BookReplay, tape: FundingEvents) -> FundingReplay:
    """Apply actual settlements to a validated C13 replay without mutating its book state."""
    if type(book) is VerifiedBookReplay:
        raise ValueError("Verified C13 books require the W9.4B canonical_verified_funding route")
    if type(book) is not BookReplay or type(tape) is not FundingEvents:
        raise ValueError("Expected an authenticated C13 replay and C14 funding tape")
    carried = _carried(book, tape)
    grid = book.schedule.grid
    edges = tuple(u + _CLOSE_OFFSET for u in grid)
    by_cell, amounts = _event_walk(tape, edges, carried)
    width = len(tape.instruments)
    steps = []
    for i, (u, end) in enumerate(zip(grid, edges, strict=True)):
        positions = []
        interval_amounts = []
        for row in tape.intervals[i * width : (i + 1) * width]:
            key = (u, row.symbol)
            notional = carried[key]
            settlements = tuple(by_cell.get(key, ()))
            a = _checked_sum(entry.cashflow for entry in settlements)
            b = _finite(-notional * _checked_sum(_finite(event.rate) for event in row.events))
            if not isclose(a, b, rel_tol=0, abs_tol=_RECONCILIATION_ATOL):
                raise ValueError("Funding event and interval methods disagree at a position")
            positions.append(FundingPosition(row, notional, settlements, a))
            interval_amounts.append(b)
        interval_amount = _checked_sum(interval_amounts)
        if not isclose(amounts[i], interval_amount, rel_tol=0, abs_tol=_RECONCILIATION_ATOL):
            raise ValueError("Funding event and interval methods disagree at an hour")
        steps.append(
            FundingStep(
                u, end, tuple(positions), _totals(tuple(positions), amounts[i]), interval_amount
            )
        )
    totals = _totals(
        tuple(p for step in steps for p in step.positions),
        _checked_sum(amounts),
    )
    return FundingReplay(
        book.schedule,
        tape.expected_sha256,
        book.tape_sha256,
        book.desired_sha256,
        tuple(steps),
        totals,
    )
