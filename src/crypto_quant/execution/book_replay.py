"""Validate the C12-to-C13 handoff and replay one authenticated perpetual tape."""

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from types import MappingProxyType
from typing import cast

import pandas as pd

from crypto_quant.portfolio.sleeves.persistence import HOUR, FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256
from crypto_quant.portfolio.sleeves.xsec_weights import TargetWeights, desired_futures
from crypto_quant.predictions.contracts import canonical_metadata_bytes
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey, require_identifier

from .book_tracking import BookStep, _TrackedBook
from .instruments import InstrumentCatalog, InstrumentDecision, InstrumentRoute

_ARCHIVED_CLOSE_OFFSET = HOUR - pd.Timedelta(milliseconds=1)


class SourceAvailability(Enum):
    VERIFIED = "VERIFIED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class DesiredRow:
    fold: int
    timestamp: pd.Timestamp
    symbol: str
    source_id: str
    policy_id: str
    policy_sha256: str
    finalized_at: pd.Timestamp
    use_at: pd.Timestamp
    weight: float
    arm: str


@dataclass(frozen=True, slots=True)
class MarketRow:
    fold: int
    timestamp: pd.Timestamp
    symbol: str
    source_id: str
    price: float | None
    price_valid: bool
    available_at: pd.Timestamp
    availability: SourceAvailability


@dataclass(frozen=True, slots=True)
class VerifiedBookAdmission:
    """Pins the signal identity for each C12 roster label and the book's accounting currency."""

    catalog: InstrumentCatalog
    routes: Mapping[str, InstrumentRoute]
    settlement_asset: str

    def __post_init__(self) -> None:
        if type(self.catalog) is not InstrumentCatalog:
            raise ValueError("Expected an authenticated instrument catalog")
        require_identifier(self.settlement_asset)
        routes = dict(self.routes)
        for symbol, route in routes.items():
            require_identifier(symbol)
            if type(route) is not InstrumentRoute:
                raise ValueError("Expected a typed route for each C12 roster symbol")
        object.__setattr__(self, "routes", MappingProxyType(routes))


@dataclass(frozen=True, slots=True)
class MarketAdmission:
    fold: int
    timestamp: pd.Timestamp
    symbol: str
    decision: InstrumentDecision
    market_binding_id: str


@dataclass(frozen=True, slots=True)
class BookReplay:
    schedule: FoldSchedule
    symbols: tuple[str, ...]
    tape_sha256: str
    desired_sha256: str
    steps: tuple[BookStep, ...]

    @property
    def terminal(self) -> BookStep:
        return self.steps[-1]

    @property
    def forced_exits(self) -> int:
        return sum(step.forced_exits for step in self.steps)


@dataclass(frozen=True, slots=True)
class VerifiedBookReplay(BookReplay):
    instrument_admissions: tuple[MarketAdmission, ...]

    @property
    def instrument_sha256(self) -> str:
        return hashlib.sha256(
            canonical_metadata_bytes(
                {
                    "schema": "CRYPTO_QUANT_C13_INSTRUMENT_ADMISSION_V1",
                    "tape": self.tape_sha256,
                    "desired": self.desired_sha256,
                    "rows": [
                        [
                            row.fold,
                            row.timestamp.value,
                            row.symbol,
                            row.decision.decision_id,
                            row.market_binding_id,
                        ]
                        for row in self.instrument_admissions
                    ],
                }
            )
        ).hexdigest()


def _utc(value: pd.Timestamp, *, hourly: bool = False) -> pd.Timestamp:
    if type(value) is not pd.Timestamp or str(value.tz) != "UTC":
        raise ValueError("Expected a UTC pandas timestamp")
    if hourly and value != value.floor("h"):
        raise ValueError("Expected an exact UTC hour")
    return value


def _text(value: str) -> bool:
    return type(value) is str and bool(value) and value == value.strip()


def _number(value: float) -> float:
    if type(value) not in (int, float):
        raise ValueError("Expected a finite binary64 number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite binary64 number") from exc
    if not isfinite(number):
        raise ValueError("Expected a finite binary64 number")
    return number


def _sources(sources: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    pairs = tuple(sources.items())
    if not pairs or any(not _text(symbol) or not _text(source) for symbol, source in pairs):
        raise ValueError("Expected a nonempty archival symbol roster with source identities")
    return tuple(sorted(pairs))


def _market_price(row: MarketRow) -> float | None:
    if type(row.fold) is not int or row.fold < 0:
        raise ValueError("Invalid market fold")
    timestamp = _utc(row.timestamp, hourly=True)
    if not _text(row.symbol) or not _text(row.source_id):
        raise ValueError("Invalid market symbol or source")
    if row.availability is not SourceAvailability.VERIFIED:
        raise ValueError("Market source availability must be verified")
    available_at = _utc(row.available_at)
    if available_at > timestamp + HOUR:
        raise ValueError("Market observation or absence must be known by the modeled close")
    if row.price_valid is True and available_at < timestamp + _ARCHIVED_CLOSE_OFFSET:
        raise ValueError("Valid price was marked available before the archived candle close")
    if type(row.price_valid) is not bool or row.price_valid != (row.price is not None):
        raise ValueError("Price validity must match a sanitized positive price or explicit absence")
    if row.price is None:
        return None
    price = _number(row.price)
    if price <= 0:
        raise ValueError("Sanitized prices must be positive")
    return price


def market_tape_sha256(rows: Iterable[MarketRow]) -> str:
    """Canonical logical hash of validated tape records. Obtain the expected hash independently."""
    seen: set[tuple[int, pd.Timestamp, str]] = set()
    records = []
    for row in rows:
        if type(row) is not MarketRow:
            raise ValueError("Expected typed C13 market rows")
        price = _market_price(row)
        key = (row.fold, row.timestamp, row.symbol)
        if key in seen:
            raise ValueError("duplicate market key")
        seen.add(key)
        records.append(
            (
                row.fold,
                row.timestamp.isoformat(),
                row.symbol,
                row.source_id,
                row.available_at.isoformat(),
                row.availability.value,
                row.price_valid,
                None if price is None else float(price).hex(),
            )
        )
    return hashlib.sha256(
        canonical_metadata_bytes({"schema": "SP550_C13_PERPETUAL_TAPE_V1", "rows": sorted(records)})
    ).hexdigest()


def desired_stream_sha256(rows: Iterable[DesiredRow]) -> str:
    """Canonical logical hash of the exact joint causal input and its declared provenance."""
    seen: set[tuple[int, pd.Timestamp, str]] = set()
    records = []
    for row in rows:
        if type(row) is not DesiredRow:
            raise ValueError("Expected typed C13 desired rows")
        if type(row.fold) is not int or row.fold < 0:
            raise ValueError("Invalid desired fold")
        timestamp = _utc(row.timestamp, hourly=True)
        if not _text(row.symbol) or not _text(row.source_id):
            raise ValueError("Invalid desired symbol or source")
        key = (row.fold, timestamp, row.symbol)
        if key in seen:
            raise ValueError("duplicate desired key")
        seen.add(key)
        if not _text(row.arm) or row.arm != "XSEC+B3":
            raise ValueError("Expected the joint XSEC+B3 arm")
        if (
            not _text(row.policy_id)
            or not _text(row.policy_sha256)
            or (row.policy_id, row.policy_sha256)
            != (CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256)
        ):
            raise ValueError("Expected the approved causal C12 policy and digest")
        if _utc(row.use_at, hourly=True) != timestamp + HOUR:
            raise ValueError("C12 row-use timestamp must be the modeled close")
        if _utc(row.finalized_at) > timestamp:
            raise ValueError("C12 target finalization is outside its as-of row boundary")
        records.append(
            (
                row.fold,
                timestamp.isoformat(),
                row.symbol,
                row.source_id,
                row.arm,
                row.policy_id,
                row.policy_sha256,
                row.finalized_at.isoformat(),
                row.use_at.isoformat(),
                float(_number(row.weight)).hex(),
            )
        )
    return hashlib.sha256(
        canonical_metadata_bytes({"schema": "SP550_C13_JOINT_DESIRED_V1", "rows": sorted(records)})
    ).hexdigest()


def desired_from_c12(targets: TargetWeights, sources: Mapping[str, str]) -> tuple[DesiredRow, ...]:
    """Materialize a full fold from the existing joint causal C12 interface."""
    if not isinstance(targets, TargetWeights) or targets.arm != "XSEC+B3":
        raise ValueError("Expected joint causal C12 targets")
    roster = _sources(sources)
    schedule = targets.schedule
    panel = desired_futures(
        targets, schedule.end_exclusive, symbols=tuple(symbol for symbol, _ in roster)
    )
    return tuple(
        DesiredRow(
            schedule.fold,
            timestamp,
            symbol,
            source,
            CAUSAL_TIE_POLICY_ID,
            CAUSAL_TIE_POLICY_SHA256,
            timestamp,
            timestamp + HOUR,
            float(weight),
            targets.arm,
        )
        for timestamp, weights in zip(schedule.grid, panel.to_numpy(), strict=True)
        for (symbol, source), weight in zip(roster, weights, strict=True)
    )


def _index_rows[Row: (DesiredRow, MarketRow)](
    rows: Iterable[Row],
    row_type: type[Row],
    schedule: FoldSchedule,
    grid: frozenset[pd.Timestamp],
    sources: Mapping[str, str],
) -> dict[tuple[pd.Timestamp, str], Row]:
    result = {}
    for row in rows:
        if type(row) is not row_type:
            raise ValueError("Expected typed C13 input rows")
        timestamp = _utc(row.timestamp, hourly=True)
        if type(row.fold) is not int or row.fold != schedule.fold:
            raise ValueError("Incorrect or mixed fold identity")
        if timestamp not in grid or not _text(row.symbol) or row.symbol not in sources:
            raise ValueError("Input key is outside the declared fold grid or roster")
        if not _text(row.source_id) or row.source_id != sources[row.symbol]:
            raise ValueError("Incorrect source identity for archival symbol")
        key = timestamp, row.symbol
        if key in result:
            raise ValueError("duplicate C13 input key")
        result[key] = row
    if len(result) != len(grid) * len(sources):
        raise ValueError("missing required dense C13 input key")
    return result


def replay(
    schedule: FoldSchedule,
    desired: Iterable[DesiredRow],
    tape: Iterable[MarketRow],
    *,
    sources: Mapping[str, str],
    expected_tape_sha256: str,
    expected_desired_sha256: str,
) -> BookReplay:
    """Run the existing SP550 replay using the caller's historical tape and target pins."""
    return _replay(
        schedule, desired, tape, sources, expected_tape_sha256, expected_desired_sha256, None
    )


def replay_verified(
    schedule: FoldSchedule,
    desired: Iterable[DesiredRow],
    tape: Iterable[MarketRow],
    *,
    sources: Mapping[str, str],
    expected_tape_sha256: str,
    expected_desired_sha256: str,
    admission: VerifiedBookAdmission,
) -> VerifiedBookReplay:
    """Require as-of instrument and market receipts before the shared tracker runs."""
    if type(admission) is not VerifiedBookAdmission:
        raise ValueError("Verified replay requires explicit typed instrument admission")
    return cast(
        VerifiedBookReplay,
        _replay(
            schedule,
            desired,
            tape,
            sources,
            expected_tape_sha256,
            expected_desired_sha256,
            admission,
        ),
    )


def _admit_market(
    policy: VerifiedBookAdmission, desired: DesiredRow, market: MarketRow
) -> MarketAdmission:
    decision = policy.catalog.resolve(
        policy.routes[desired.symbol], desired.use_at, desired.finalized_at
    )
    execution = decision.execution.record
    if (execution.identity.symbol, execution.market_source_id) != (market.symbol, market.source_id):
        raise ValueError("Executable instrument does not match the C13 symbol and market source")
    if execution.settlement_asset != policy.settlement_asset:
        raise ValueError("Executable settlement asset does not match the C13 book currency")
    if execution.listed_at > market.timestamp:
        raise ValueError("Execution lifecycle starts after the market candle opens")
    key = ObservationKey(
        market.source_id,
        execution.identity.instrument_id,
        market.timestamp + _ARCHIVED_CLOSE_OFFSET,
    )
    snapshot = policy.catalog.snapshot
    observation = snapshot.require_observation(key, desired.use_at)
    snapshot.payload(observation)
    expected = ("ABSENT",) if market.price is None else float(market.price)
    if (
        observation.measurement_kind is not MeasurementKind.POINT
        or observation.value != expected
        or observation.strictly_available_at != market.available_at
    ):
        raise ValueError("C13 market row does not match its authenticated price or absence receipt")
    return MarketAdmission(
        market.fold, market.timestamp, market.symbol, decision, observation.binding_id
    )


def _replay(
    schedule: FoldSchedule,
    desired: Iterable[DesiredRow],
    tape: Iterable[MarketRow],
    sources: Mapping[str, str],
    expected_tape_sha256: str,
    expected_desired_sha256: str,
    admission: VerifiedBookAdmission | None,
) -> BookReplay:
    if type(schedule.fold) is not int:
        raise ValueError("Invalid fold identity")
    roster = _sources(sources)
    source_map = dict(roster)
    if admission is not None and set(admission.routes) != set(source_map):
        raise ValueError("Verified instrument routes must match the exact C13 roster")
    grid = schedule.grid
    hours = frozenset(grid)
    target_rows = _index_rows(desired, DesiredRow, schedule, hours, source_map)
    market_rows = _index_rows(tape, MarketRow, schedule, hours, source_map)
    observed_digest = market_tape_sha256(market_rows.values())
    if observed_digest != expected_tape_sha256:
        raise ValueError("Market tape digest does not match the trusted pin")
    desired_digest = desired_stream_sha256(target_rows.values())
    if desired_digest != expected_desired_sha256:
        raise ValueError("Desired stream digest does not match the trusted pin")

    symbols = tuple(symbol for symbol, _ in roster)
    admitted = []
    lifecycles: dict[str, tuple[str, ...]] = {}
    inputs = []
    for timestamp in grid:
        use_at = timestamp + HOUR
        target = []
        prices = []
        latest_finalization = schedule.start
        for symbol in symbols:
            row = target_rows[timestamp, symbol]
            if row.finalized_at < schedule.start:
                raise ValueError("C12 target finalization predates its fold")
            latest_finalization = max(latest_finalization, row.finalized_at)
            target.append(float(row.weight))
            market = market_rows[timestamp, symbol]
            if admission is not None:
                verified = _admit_market(admission, row, market)
                execution = verified.decision.execution.record
                identity = (
                    execution.identity.instrument_id,
                    execution.native_instrument_id,
                    execution.base_asset,
                    execution.quote_asset,
                    execution.funding_source_id or "",
                )
                if lifecycles.setdefault(symbol, identity) != identity:
                    raise ValueError(
                        "C13 cannot carry an inventory across instrument lifecycles or terms"
                    )
                admitted.append(verified)
            prices.append(
                (None if market.price is None else float(market.price), market.available_at)
            )
        inputs.append((timestamp, latest_finalization, use_at, tuple(target), tuple(prices)))

    book = _TrackedBook(roster)
    steps = tuple(book.step(*row) for row in inputs)
    if admission is not None:
        return VerifiedBookReplay(
            schedule, symbols, observed_digest, desired_digest, steps, tuple(admitted)
        )
    return BookReplay(schedule, symbols, observed_digest, desired_digest, steps)
