"""SP550 B1 economic reporting on validated C13/C14 results."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from math import fsum, isclose, isfinite, sqrt
from string import hexdigits

import numpy as np
import pandas as pd

from crypto_quant.accounting.funding.funding_events import (
    FundingCoverage,
    FundingPosition,
    FundingReplay,
    FundingStep,
    FundingTotals,
)
from crypto_quant.accounting.funding.verified_funding import VerifiedFundingReplay
from crypto_quant.execution.book_replay import BookReplay
from crypto_quant.execution.book_tracking import ONE_WAY_FEE, BookStep, PositionStep
from crypto_quant.portfolio.sleeves.persistence import HOUR, FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256
from crypto_quant.predictions.contracts import MODEL_ID, canonical_metadata_bytes

ACCOUNTING_ID = "SP550_B1_CONSTANT_CAPITAL_OBSERVED_LEDGER_V1"
METRICS_ID = "SP550_B1_ARITHMETIC_METRICS_V1"
TREND_SERIES_ID = "SP550_TREND_DAILY_NET_V1"
PRODUCT_ID = "SP550_B1_STATIC_DAILY_PRODUCT_V1"
FUTURES = "XSEC+B3"
TREND = "TREND"
PRODUCT = "XSEC+B3+TREND PRODUCT"
PARTIAL = "OBSERVED_FUNDING_PARTIAL"
COMPLETE = "COMPLETE_FUNDING"
CONVENTION = "ARITHMETIC_WITH_COMPOUNDED_DIAGNOSTIC"
_CLOSE_OFFSET = HOUR - pd.Timedelta(milliseconds=1)
_CELL_ATOL = 1e-12
_FUTURES_WEIGHT = 0.669608
_TREND_WEIGHT = 0.330392


@dataclass(frozen=True, slots=True)
class FoldBinding:
    """Independently supplied pins for the trusted replay producers."""

    schedule: FoldSchedule
    desired_sha256: str
    market_tape_sha256: str
    funding_tape_sha256: str


@dataclass(frozen=True, slots=True)
class FuturesInputs:
    book: BookReplay
    funding: FundingReplay


@dataclass(frozen=True, slots=True)
class TrendDay:
    day: pd.Timestamp
    net_return: float


@dataclass(frozen=True, slots=True)
class TrendDailySeries:
    """Native UTC spot net returns, including the spot producer's own cost."""

    source_id: str
    rows: tuple[TrendDay, ...]
    expected_sha256: str

    def __post_init__(self) -> None:
        if type(self.rows) is not tuple or (
            trend_daily_sha256(self.source_id, self.rows) != self.expected_sha256
        ):
            raise ValueError("TREND daily net logical digest mismatch")


@dataclass(frozen=True, slots=True)
class LedgerFrame:
    futures: tuple[FuturesInputs, ...]
    trend: TrendDailySeries | None = None


@dataclass(frozen=True, slots=True)
class MetricSpec:
    folds: tuple[FoldBinding, ...]
    expected_trend_sha256: str | None = None
    unit: str = "FRACTION"
    return_convention: str = CONVENTION


@dataclass(frozen=True, slots=True)
class InstrumentLedger:
    position: PositionStep
    funding: FundingPosition
    price_movement: float
    fee_cost: float
    observed_result: float

    @property
    def complete_result(self) -> float | None:
        if self.funding.interval.coverage is not FundingCoverage.COMPLETE:
            if self.funding.carried_notional != 0:
                return None
        return self.observed_result


@dataclass(frozen=True, slots=True)
class HourLedger:
    fold: int
    book: BookStep
    funding: FundingStep
    instruments: tuple[InstrumentLedger, ...]
    observed_result: float

    @property
    def complete_result(self) -> float | None:
        return self.observed_result if self.funding.totals.funding_fully_known else None


@dataclass(frozen=True, slots=True)
class Contributions:
    price_movement: float = 0.0
    fee_cost: float = 0.0
    observed_funding: float = 0.0
    discretionary_turnover: float = 0.0
    forced_turnover: float = 0.0
    event_count: int = 0
    covered_intervals: int = 0
    unknown_intervals: int = 0
    unknown_exposed_intervals: int = 0
    unknown_gross_notional: float = 0.0
    unknown_exposed_hours: int = 0
    trend_net: float | None = None

    @property
    def funding_fully_known(self) -> bool:
        return self.unknown_exposed_intervals == 0


@dataclass(frozen=True, slots=True)
class VerifiedFuturesAccounting:
    """C15 unit-capital economics for an authenticated C14 result."""

    funding_sha256: str
    contributions: Contributions

    @property
    def partial_observed_net(self) -> float:
        cells = self.contributions
        return _finite(cells.price_movement + cells.observed_funding + cells.fee_cost)

    @property
    def complete_net(self) -> float | None:
        return self.partial_observed_net if self.contributions.funding_fully_known else None


@dataclass(frozen=True, slots=True)
class DailyLedger:
    day: pd.Timestamp
    fold: int
    hours: int
    futures: Contributions
    observed_result: float
    trend_net: float | None

    @property
    def complete_result(self) -> float | None:
        return self.observed_result if self.futures.funding_fully_known else None

    @property
    def product_observed(self) -> float | None:
        if self.trend_net is None:
            return None
        return _finite(_FUTURES_WEIGHT * self.observed_result + _TREND_WEIGHT * self.trend_net)

    @property
    def product_complete(self) -> float | None:
        return self.product_observed if self.futures.funding_fully_known else None


@dataclass(frozen=True, slots=True)
class Performance:
    observations: int
    periods_per_year: int
    annualized_arithmetic_return: float
    annualized_volatility: float | None
    sharpe: float | None
    sortino: float | None
    additive_cumulative_pnl: float
    max_drawdown_additive: float
    compounded_wealth: float | None
    max_drawdown_compounded: float | None


@dataclass(frozen=True, slots=True)
class MetricKey:
    experiment: str
    model: str
    strategy: str
    portfolio_layer: str
    fold: int | None
    frequency: str
    fee: str
    funding: str
    unit: str = "FRACTION"
    return_convention: str = CONVENTION


@dataclass(frozen=True, slots=True)
class MetricSummary:
    key: MetricKey
    performance: Performance
    contributions: Contributions


@dataclass(frozen=True, slots=True)
class MetricRegistry:
    bindings: tuple[FoldBinding, ...]
    hourly: tuple[HourLedger, ...]
    daily: tuple[DailyLedger, ...]
    summaries: tuple[MetricSummary, ...]
    trend_source_id: str | None
    trend_sha256: str | None
    accounting_id: str = ACCOUNTING_ID
    metrics_id: str = METRICS_ID
    product_id: str | None = None
    policy_id: str = CAUSAL_TIE_POLICY_ID
    policy_sha256: str = CAUSAL_TIE_POLICY_SHA256


def _finite(value: float) -> float:
    if type(value) not in (float, int):
        raise ValueError("C15 requires a finite binary64 fraction")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("C15 requires a finite binary64 fraction") from exc
    if not isfinite(number):
        raise ValueError("C15 requires a finite binary64 fraction")
    return number


def _digest(value: str) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(c in hexdigits and c == c.lower() for c in value)
    )


def _utc(value: pd.Timestamp) -> bool:
    return type(value) is pd.Timestamp and str(value.tz) == "UTC"


def trend_daily_sha256(source_id: str, rows: Iterable[TrendDay]) -> str:
    """Bind source, convention and exact date/return pairs independently of order."""
    if type(source_id) is not str or not source_id.strip() or source_id.strip() != source_id:
        raise ValueError("Invalid TREND source identity")
    declared: dict[pd.Timestamp, float] = {}
    for row in rows:
        if (
            type(row) is not TrendDay
            or not _utc(row.day)
            or row.day != row.day.normalize()
            or row.day in declared
        ):
            raise ValueError("TREND requires unique exact UTC daily keys")
        declared[row.day] = _finite(row.net_return)
    if not declared:
        raise ValueError("Empty TREND daily net series")
    payload = {
        "schema": TREND_SERIES_ID,
        "unit": "FRACTION",
        "source_id": source_id,
        "rows": [(day.isoformat(), float(declared[day]).hex()) for day in sorted(declared)],
    }
    return sha256(canonical_metadata_bytes(payload)).hexdigest()


def _close(left: float, right: float) -> bool:
    return isclose(left, right, rel_tol=0, abs_tol=_CELL_ATOL)


def _sum(values: Iterable[float]) -> float:
    try:
        return _finite(fsum(values))
    except OverflowError as exc:
        raise ValueError("C15 nonfinite accounting reduction") from exc


def _check_totals(totals: FundingTotals, cells: Iterable[FundingPosition], amount: float) -> None:
    cells = tuple(cells)
    unknown = tuple(c for c in cells if c.interval.coverage is not FundingCoverage.COMPLETE)
    expected = FundingTotals(
        amount,
        sum(len(c.settlements) for c in cells),
        len(cells) - len(unknown),
        len(unknown),
        sum(c.carried_notional != 0 for c in unknown),
        _sum(abs(c.carried_notional) for c in unknown),
    )
    if totals != expected:
        raise ValueError("C14 coverage or cash-flow totals do not reconcile")


def _check_cell(
    fold: int,
    u: pd.Timestamp,
    position: PositionStep,
    cell: FundingPosition,
    source: dict[str, tuple[str, str, str]],
) -> None:
    interval = cell.interval
    key = (position.source_id, interval.source_id, interval.epoch_id)
    if source.setdefault(position.symbol, key) != key or any(not x for x in key):
        raise ValueError("Inconsistent C13/C14 source or epoch identity")
    if (
        interval.fold != fold
        or interval.timestamp != u
        or interval.symbol != position.symbol
        or cell.carried_notional != _finite(position.carried_notional)
        or type(interval.coverage) is not FundingCoverage
    ):
        raise ValueError("C13/C14 instrument key or carried position mismatch")
    if tuple(entry.event for entry in cell.settlements) != interval.events or (
        interval.coverage is not FundingCoverage.COMPLETE and cell.settlements
    ):
        raise ValueError("C14 settlement population does not match coverage")
    previous = u - pd.Timedelta(milliseconds=1)
    for entry in cell.settlements:
        event = entry.event
        if (
            not _utc(event.timestamp)
            or not previous < event.timestamp <= u + _CLOSE_OFFSET
            or (event.fold, event.symbol, event.source_id, event.epoch_id)
            != (fold, position.symbol, interval.source_id, interval.epoch_id)
            or entry.cashflow != _finite(-cell.carried_notional * _finite(event.rate))
        ):
            raise ValueError("C14 event key, ownership or amount mismatch")
        previous = event.timestamp
    if cell.observed_cashflow != _sum(entry.cashflow for entry in cell.settlements):
        raise ValueError("C14 instrument funding subtotal does not reconcile")


def _instrument(position: PositionStep, cell: FundingPosition) -> InstrumentLedger:
    movement = 0.0
    if position.previous_mark is not None and position.mark is not None:
        movement = _finite(position.pre_quantity * (position.mark - position.previous_mark))
    fee_cost = -ONE_WAY_FEE * (abs(position.discretionary_trade) + abs(position.forced_trade))
    result = _finite(movement + cell.observed_cashflow + fee_cost)
    return InstrumentLedger(position, cell, movement, fee_cost, result)


def _join_fold(inputs: FuturesInputs, binding: FoldBinding) -> tuple[HourLedger, ...]:
    book, funding = inputs.book, inputs.funding
    if (
        book.schedule != binding.schedule
        or funding.schedule != binding.schedule
        or book.desired_sha256 != binding.desired_sha256
        or funding.desired_sha256 != binding.desired_sha256
        or book.tape_sha256 != binding.market_tape_sha256
        or funding.market_tape_sha256 != binding.market_tape_sha256
        or funding.funding_tape_sha256 != binding.funding_tape_sha256
    ):
        raise ValueError("C13/C14 fold lineage does not match its independent binding")
    grid = tuple(binding.schedule.grid)
    if (
        tuple(s.timestamp for s in book.steps) != grid
        or tuple(s.timestamp for s in funding.steps) != grid
        or not book.symbols
        or tuple(sorted(set(book.symbols))) != book.symbols
    ):
        raise ValueError("C13/C14 hourly or roster keys do not match the scheduled scope")
    result = []
    source: dict[str, tuple[str, str, str]] = {}
    carry: dict[str, tuple[float, float | None]] = dict.fromkeys(book.symbols, (0.0, None))
    fold = binding.schedule.fold
    for u, trade, settle in zip(grid, book.steps, funding.steps, strict=True):
        if (
            not _utc(trade.timestamp)
            or not _utc(settle.timestamp)
            or not _utc(trade.target_finalized_at)
            or not _utc(trade.use_at)
            or not _utc(settle.settlement_end)
            or not binding.schedule.start <= trade.target_finalized_at <= u
            or trade.use_at != u + HOUR
            or settle.settlement_end != u + _CLOSE_OFFSET
        ):
            raise ValueError("C13/C14 clock mismatch")
        if (
            tuple(p.symbol for p in trade.positions) != book.symbols
            or tuple(p.interval.symbol for p in settle.positions) != book.symbols
        ):
            raise ValueError("C13/C14 instrument keys must exactly match the fold roster")
        rows = []
        observed_funding = 0.0
        for p, cell in zip(trade.positions, settle.positions, strict=True):
            if (p.pre_quantity, p.previous_mark) != carry[p.symbol]:
                raise ValueError("C13 carry does not match the preceding position")
            carry[p.symbol] = (_finite(p.post_quantity), p.mark)
            _check_cell(fold, u, p, cell, source)
            rows.append(_instrument(p, cell))
            for entry in cell.settlements:
                observed_funding = _finite(observed_funding + entry.cashflow)
        _check_totals(settle.totals, settle.positions, observed_funding)
        if not all(
            (
                _close(trade.price_pnl, _sum(row.price_movement for row in rows)),
                _close(trade.cost, _sum(row.fee_cost for row in rows)),
                _close(
                    trade.discretionary_turnover,
                    _sum(abs(p.discretionary_trade) for p in trade.positions),
                ),
                _close(trade.forced_turnover, _sum(abs(p.forced_trade) for p in trade.positions)),
                _close(settle.interval_method_cashflow, observed_funding),
            )
        ):
            raise ValueError("C13/C14 hourly components do not reconcile")
        observed = _finite(trade.price_pnl + observed_funding + trade.cost)
        result.append(HourLedger(fold, trade, settle, tuple(rows), observed))
    _check_totals(
        funding.totals,
        (cell for step in funding.steps for cell in step.positions),
        _sum(row.funding.totals.observed_cashflow for row in result),
    )
    return tuple(result)


def _scope(ledger: LedgerFrame, spec: MetricSpec) -> tuple[tuple[FoldBinding, FuturesInputs], ...]:
    if type(ledger) is not LedgerFrame or type(spec) is not MetricSpec:
        raise ValueError("Expected typed C15 ledger and metrics specification")
    if spec.unit != "FRACTION" or spec.return_convention != CONVENTION:
        raise ValueError("C15 requires fraction units and the frozen arithmetic convention")
    if type(ledger.futures) is not tuple or type(spec.folds) is not tuple or not spec.folds:
        raise ValueError("C15 requires an explicitly scoped tuple of folds")
    for pin in spec.folds:
        if (
            type(pin) is not FoldBinding
            or type(pin.schedule) is not FoldSchedule
            or type(pin.schedule.fold) is not int
            or not all(
                map(_digest, (pin.desired_sha256, pin.market_tape_sha256, pin.funding_tape_sha256))
            )
        ):
            raise ValueError("Invalid C15 fold binding")
    ordered = sorted(spec.folds, key=lambda pin: pin.schedule.start)
    fold_ids = {pin.schedule.fold for pin in ordered}
    if len(fold_ids) != len(ordered):
        raise ValueError("Duplicate C15 fold binding")
    for left, right in pairwise(ordered):
        if (left.schedule.end_exclusive - HOUR).normalize() >= right.schedule.start.normalize():
            raise ValueError("C15 fold windows overlap in UTC daily keys")
    found = {}
    for part in ledger.futures:
        if (
            type(part) is not FuturesInputs
            or type(part.book) is not BookReplay
            or type(part.funding) is not FundingReplay
        ):
            raise ValueError("C15 requires C13 and C14 replay results")
        fold = part.book.schedule.fold
        if fold in found:
            raise ValueError("Duplicate C15 futures fold")
        found[fold] = part
    if found.keys() != fold_ids:
        raise ValueError("C15 futures fold keys do not match the declared calendar")
    return tuple((pin, found[pin.schedule.fold]) for pin in ordered)


def _contributions(hours: tuple[HourLedger, ...]) -> Contributions:
    return _futures_contributions(
        tuple(hour.book for hour in hours), tuple(hour.funding.totals for hour in hours)
    )


def _futures_contributions(
    steps: tuple[BookStep, ...],
    funding: tuple[FundingTotals, ...],
    *,
    fold_funding: FundingTotals | None = None,
) -> Contributions:
    totals = funding if fold_funding is None else (fold_funding,)
    return Contributions(
        price_movement=_sum(step.price_pnl for step in steps),
        fee_cost=_sum(step.cost for step in steps),
        observed_funding=_sum(f.observed_cashflow for f in totals),
        discretionary_turnover=_sum(step.discretionary_turnover for step in steps),
        forced_turnover=_sum(step.forced_turnover for step in steps),
        event_count=sum(f.event_count for f in totals),
        covered_intervals=sum(f.covered_intervals for f in totals),
        unknown_intervals=sum(f.unknown_intervals for f in totals),
        unknown_exposed_intervals=sum(f.unknown_exposed_intervals for f in totals),
        unknown_gross_notional=_sum(f.unknown_gross_notional for f in totals),
        unknown_exposed_hours=sum(not f.funding_fully_known for f in funding),
    )


def summarize_verified_futures(
    funding: VerifiedFundingReplay, *, expected_settlement_sha256: str
) -> VerifiedFuturesAccounting:
    """Summarize verified futures funding without filling unresolved cash flows or risk metrics."""
    if type(funding) is not VerifiedFundingReplay:
        raise ValueError("Expected the verified C14 funding result")
    digest = funding.settlement_sha256
    if not _digest(expected_settlement_sha256) or digest != expected_settlement_sha256:
        raise ValueError("Verified C14 settlement digest does not match its trusted pin")
    if tuple(step.timestamp for step in funding.steps) != tuple(
        step.timestamp for step in funding.book.steps
    ):
        raise ValueError("Verified C14 and C13 accounting intervals disagree")
    return VerifiedFuturesAccounting(
        digest,
        _futures_contributions(
            funding.book.steps,
            tuple(step.totals for step in funding.steps),
            fold_funding=funding.totals,
        ),
    )


def _trend_by_day(
    trend: TrendDailySeries | None, spec: MetricSpec, calendar: tuple[pd.Timestamp, ...]
) -> dict[pd.Timestamp, float]:
    pin = spec.expected_trend_sha256
    if trend is None and pin is None:
        return {}
    if (
        type(trend) is not TrendDailySeries
        or not isinstance(pin, str)
        or trend.expected_sha256 != pin
    ):
        raise ValueError("TREND daily net identity does not match the declared input pin")
    by_day = {row.day: _finite(row.net_return) for row in trend.rows}
    if by_day.keys() != set(calendar):
        raise ValueError("TREND UTC daily keys must match every scheduled futures day exactly")
    if any(
        pin.schedule.start != pin.schedule.start.normalize()
        or pin.schedule.end_exclusive != pin.schedule.end_exclusive.normalize()
        for pin in spec.folds
    ):
        raise ValueError("Static product requires whole UTC days in every futures fold")
    return by_day


def _daily(
    hours: tuple[HourLedger, ...], trend: dict[pd.Timestamp, float]
) -> tuple[DailyLedger, ...]:
    series = pd.Series(
        [h.observed_result for h in hours],
        index=pd.DatetimeIndex([h.book.timestamp for h in hours]),
        dtype="float64",
    )
    groups = series.resample("D")
    records = []
    for day, value in groups.sum().items():
        day_hours = tuple(hours[i] for i in groups.indices[day])
        records.append(
            DailyLedger(
                day,
                hours[0].fold,
                len(day_hours),
                _contributions(day_hours),
                _finite(float(value)),
                trend.get(day),
            )
        )
    return tuple(records)


def _dispersion(values: np.ndarray) -> float | None:
    if len(values) < 2:
        return None
    if bool(np.all(values == values[0])):
        return 0.0
    return _finite(float(values.std(ddof=1)))


def _risk(values: Iterable[float], periods: int) -> Performance:
    data = np.asarray(tuple(values), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = _finite(float(data.mean()))
        total = _finite(float(data.sum()))
        sample = _dispersion(data)
        downside = _dispersion(data[data < 0])
        equity = np.r_[0.0, data.cumsum()]
        additive_dd = _finite(float((equity - np.maximum.accumulate(equity)).min()))
        compound_dd = wealth = None
        if (data > -1).all():
            compounded = np.r_[1.0, np.cumprod(1.0 + data)]
            if np.isfinite(compounded).all() and (compounded > 0).all():
                wealth = float(compounded[-1])
                compound_dd = float((compounded / np.maximum.accumulate(compounded) - 1).min())
    scale = sqrt(periods)
    return Performance(
        len(data),
        periods,
        _finite(mean * periods),
        _finite(sample * scale) if sample is not None else None,
        _finite(mean / sample * scale) if sample else None,
        _finite(mean / downside * scale) if downside else None,
        total,
        additive_dd,
        wealth,
        compound_dd,
    )


def _summary(
    layer: str, fold: int | None, frequency: str, values: Iterable[float], parts: Contributions
) -> MetricSummary:
    funding = COMPLETE if parts.funding_fully_known else PARTIAL
    fee = "FUTURES_15_BPS_ONE_WAY"
    strategy = ACCOUNTING_ID
    if layer == TREND:
        funding, fee, strategy = "NOT_APPLICABLE", "TREND_NATIVE_NET", TREND_SERIES_ID
    elif layer == PRODUCT:
        fee, strategy = "FUTURES_15_BPS_AND_TREND_NATIVE_NET", PRODUCT_ID
    key = MetricKey(
        "SP_550a19b500d4232b",
        MODEL_ID if layer != TREND else "NOT_APPLICABLE",
        strategy,
        layer,
        fold,
        frequency,
        fee,
        funding,
    )
    return MetricSummary(key, _risk(values, 8760 if frequency == "HOURLY" else 365), parts)


def _summaries(
    fold: int | None, hours: tuple[HourLedger, ...], daily: tuple[DailyLedger, ...]
) -> tuple[MetricSummary, ...]:
    parts = _contributions(hours)
    reports = [
        _summary(FUTURES, fold, "HOURLY", (h.observed_result for h in hours), parts),
        _summary(FUTURES, fold, "DAILY", (d.observed_result for d in daily), parts),
    ]
    if daily[0].trend_net is not None:
        trend, product = [], []
        for day in daily:
            spot_net, product_net = day.trend_net, day.product_observed
            if spot_net is None or product_net is None:
                raise ValueError("Static product scope is missing a scheduled TREND result")
            trend.append(spot_net)
            product.append(product_net)
        trend_total = _sum(trend)
        product_parts = Contributions(
            price_movement=parts.price_movement * _FUTURES_WEIGHT,
            fee_cost=parts.fee_cost * _FUTURES_WEIGHT,
            observed_funding=parts.observed_funding * _FUTURES_WEIGHT,
            discretionary_turnover=parts.discretionary_turnover,
            forced_turnover=parts.forced_turnover,
            event_count=parts.event_count,
            covered_intervals=parts.covered_intervals,
            unknown_intervals=parts.unknown_intervals,
            unknown_exposed_intervals=parts.unknown_exposed_intervals,
            unknown_gross_notional=parts.unknown_gross_notional,
            unknown_exposed_hours=parts.unknown_exposed_hours,
            trend_net=trend_total * _TREND_WEIGHT,
        )
        reports.extend(
            (
                _summary(TREND, fold, "DAILY", trend, Contributions(trend_net=trend_total)),
                _summary(PRODUCT, fold, "DAILY", product, product_parts),
            )
        )
    return tuple(reports)


def evaluate(ledger: LedgerFrame, spec: MetricSpec) -> MetricRegistry:
    """Reconcile trusted producer outputs once and report exactly the declared calendar.

    The C13/C14 stream pins identify original inputs. They do not attest mutated or
    fabricated producer result objects. This entry point uses the existing joint
    causal C13 contract, whose replay is scoped to one fold and one futures book.
    """
    schedule = _scope(ledger, spec)
    hours_by_fold = tuple(_join_fold(inputs, pin) for pin, inputs in schedule)
    calendar = tuple(
        dict.fromkeys(row.book.timestamp.normalize() for fold in hours_by_fold for row in fold)
    )
    trend = _trend_by_day(ledger.trend, spec, calendar)
    daily_by_fold = tuple(_daily(hours, trend) for hours in hours_by_fold)
    hourly = tuple(row for fold in hours_by_fold for row in fold)
    daily = tuple(row for fold in daily_by_fold for row in fold)
    reports = tuple(
        report
        for (pin, _), hours, days in zip(schedule, hours_by_fold, daily_by_fold, strict=True)
        for report in _summaries(pin.schedule.fold, hours, days)
    )
    return MetricRegistry(
        tuple(pin for pin, _ in schedule),
        hourly,
        daily,
        reports + _summaries(None, hourly, daily),
        ledger.trend.source_id if ledger.trend else None,
        spec.expected_trend_sha256,
        product_id=PRODUCT_ID if trend else None,
    )
