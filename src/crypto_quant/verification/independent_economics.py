"""Independent scalar reconstruction of C13–C15 synthetic evidence."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal, localcontext
from enum import Enum
from math import fsum, isfinite
from typing import TYPE_CHECKING

import pandas as pd

from .contracts import (
    CELL_ATOL,
    HOUR_NS,
    SUMMARY_ATOL,
    Audit,
    FoldScope,
    VerificationBinding,
    VerificationReport,
    is_sha256,
)

if TYPE_CHECKING:
    from crypto_quant.accounting.funding.funding_events import FundingStep, FundingTotals
    from crypto_quant.evaluation.xsec_metrics import (
        HourLedger,
        LedgerFrame,
        MetricRegistry,
        MetricSpec,
        MetricSummary,
    )
    from crypto_quant.execution.book_tracking import BookStep

VERIFIER_ID = "SP550_C16_INDEPENDENT_ECONOMICS_V1"
ECONOMIC_SOURCES = frozenset({"c12_policy", "c13_producer", "c14_producer", "c15_producer"})
CAUSAL_ID = "SP550_B1_CAUSAL_ASOF_TIES_V1"
CAUSAL_SHA = "3a1f586e47b9e62fa95d840e3f7522b2585bf8f6776c0a7154a50622c6a51db7"
METRICS_ID = "SP550_B1_ARITHMETIC_METRICS_V1"
ACCOUNTING_ID = "SP550_B1_CONSTANT_CAPITAL_OBSERVED_LEDGER_V1"
TREND_ID = "SP550_TREND_DAILY_NET_V1"
PRODUCT_ID = "SP550_B1_STATIC_DAILY_PRODUCT_V1"
FUTURES = "XSEC+B3"
PRODUCT = "XSEC+B3+TREND PRODUCT"
MODEL = "TCN_L24_REPAIRED"
CONVENTION = "ARITHMETIC_WITH_COMPOUNDED_DIAGNOSTIC"
FEE = 0.0015
CAP = 24 / 8760
FUTURES_WEIGHT, TREND_WEIGHT = 0.669608, 0.330392
DAY_NS = 24 * HOUR_NS
MS_NS = 1_000_000
_COVERAGE = frozenset(
    {"COMPLETE", "UNKNOWN", "UNKNOWN_START", "UNKNOWN_END", "INTERNAL_GAP", "NO_ARCHIVE"}
)
_MONEY = ("price_movement", "fee_cost", "observed_funding")
_DIAGNOSTICS = ("discretionary_turnover", "forced_turnover", "unknown_gross_notional")
_COUNTS = (
    "event_count",
    "covered_intervals",
    "unknown_intervals",
    "unknown_exposed_intervals",
    "unknown_exposed_hours",
)


@dataclass(frozen=True, slots=True)
class SuperiorityClaim:
    lower: float
    upper: float
    asserted: bool


@dataclass(frozen=True, slots=True)
class EconomicEvidence:
    """C13/C14 result inputs and independently supplied pins, plus the C15 output."""

    ledger: LedgerFrame
    spec: MetricSpec
    registry: MetricRegistry
    superiority: SuperiorityClaim | None = None


def _ns(value: pd.Timestamp) -> int:
    if not isinstance(value, pd.Timestamp) or str(value.tz) != "UTC":
        raise ValueError("Expected exact UTC timestamp")
    return value.value


def _encode(value: object) -> object:
    if isinstance(value, pd.Timestamp):
        return {"utc_ns": _ns(value)}
    if isinstance(value, Enum):
        return value.value
    if type(value) is float:
        if not isfinite(value):
            raise ValueError("Nonfinite value in C16 economic input")
        return {"binary64": value.hex()}
    if type(value) in {int, bool, str, type(None)}:
        return value
    if isinstance(value, tuple):
        return tuple(_encode(element) for element in value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _encode(getattr(value, field.name)) for field in fields(value)}
    raise ValueError("Unsupported C16 economic input value")


def economic_input_sha256(ledger: LedgerFrame, spec: MetricSpec) -> str:
    """Pin admitted rows and their independent source bindings, excluding C15 outputs."""
    trend = ledger.trend
    payload = (
        tuple(sorted(ledger.futures, key=lambda item: _ns(item.book.schedule.start))),
        tuple(sorted(spec.folds, key=lambda pin: _ns(pin.schedule.start))),
        spec.expected_trend_sha256,
        spec.unit,
        spec.return_convention,
        (
            trend.source_id,
            trend.expected_sha256,
            tuple(sorted(trend.rows, key=lambda row: _ns(row.day))),
        )
        if trend is not None
        else None,
    )
    rendered = json.dumps(
        _encode(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(b"SP550_C16_ECONOMIC_INPUT_V1\0" + rendered.encode()).hexdigest()


@dataclass(slots=True)
class _Difference:
    compared: int = 0
    error: float = 0.0
    failures: int = 0
    first: str = ""


class _Compare:
    """Retain per-field error maxima, check population, and first failing key."""

    def __init__(self, audit: Audit) -> None:
        self.audit = audit
        self.groups: dict[tuple[str, float | None], _Difference] = {}

    def value(
        self,
        name: str,
        key: object,
        actual: object,
        expected: object,
        tol: float | None = None,
        *,
        preserve_zero: bool = False,
    ) -> None:
        group = self.groups.setdefault((name, tol), _Difference())
        group.compared += 1
        if tol is None or expected is None:
            ok = type(actual) is type(expected) and actual == expected
        elif (
            (type(actual) is float or type(actual) is int)
            and (type(expected) is float or type(expected) is int)
            and isfinite(actual)
            and isfinite(expected)
        ):
            error = abs(actual - expected)
            if isfinite(error):
                group.error = max(group.error, error)
            ok = error <= tol and (not preserve_zero or (actual == 0) == (expected == 0))
            if preserve_zero and actual != 0 and expected != 0:
                ok = ok and (actual > 0) == (expected > 0)
        else:
            ok = False
        if not ok:
            group.failures += 1
            if not group.first:
                group.first = f"{key!r}: actual={actual!r}, expected={expected!r}"

    def finish(self) -> None:
        for (name, tol), group in self.groups.items():
            self.audit.require(
                name,
                group.failures == 0,
                f"{group.failures} mismatches; first {group.first}" if group.failures else "",
                compared=group.compared,
                max_absolute_error=group.error if tol is not None else None,
                tolerance=tol,
            )


def _check_parts(
    cmp: _Compare,
    name: str,
    key: object,
    actual: object,
    expected: dict[str, float | int | None],
    tol: float = SUMMARY_ATOL,
) -> None:
    for field, value in expected.items():
        cmp.value(
            f"{name}.{field}", key, getattr(actual, field), value, None if field in _COUNTS else tol
        )


def _totals(
    cmp: _Compare,
    name: str,
    key: object,
    actual: FundingTotals,
    parts: dict[str, float | int | None],
    tol: float = CELL_ATOL,
) -> None:
    for field in _COUNTS[:-1]:
        cmp.value(f"{name}.{field}", key, getattr(actual, field), parts[field])
    cmp.value(
        f"{name}.unknown_gross_notional",
        key,
        actual.unknown_gross_notional,
        parts["unknown_gross_notional"],
        tol,
    )
    cmp.value(
        f"{name}.observed_cashflow", key, actual.observed_cashflow, parts["observed_funding"], tol
    )
    cmp.value(
        f"{name}.funding_fully_known",
        key,
        actual.funding_fully_known,
        parts["unknown_exposed_intervals"] == 0,
    )


def _number(parts: dict[str, float | int | None], name: str) -> float | int:
    value = parts[name]
    if value is None:
        raise ValueError(f"Missing accounting component {name}")
    return value


def _parts(rows: Iterable[dict[str, float | int | None]]) -> dict[str, float | int | None]:
    rows = tuple(rows)
    monetary = {
        field: fsum(float(_number(row, field)) for row in rows) for field in _MONEY + _DIAGNOSTICS
    }
    counts = {field: sum(int(_number(row, field)) for row in rows) for field in _COUNTS}
    return {**monetary, **counts, "trend_net": None}


def _trade_targets(
    step: BookStep, carry: dict[str, tuple[float, float | None]], edge: int, use: int
) -> tuple[dict[str, tuple], float, float]:
    positions: dict[str, tuple] = {}
    for position in step.positions:
        symbol = position.symbol
        quantity, previous = carry[symbol]
        if not edge <= _ns(position.market_available_at) <= use:
            raise ValueError(f"Market receipt outside close/use clocks: {symbol}")
        if type(position.price_valid) is not bool or not position.source_id:
            raise ValueError(f"Invalid market row identity: {symbol}")
        mark = position.mark if position.price_valid else previous
        if position.price_valid and (mark is None or not isfinite(mark) or mark <= 0):
            raise ValueError(f"Invalid tradable mark: {symbol}")
        held = quantity * (mark if mark is not None else 0.0)
        forced = -held if not position.price_valid else 0.0
        surviving = held if position.price_valid else 0.0
        gap = position.desired_weight - surviving if position.price_valid else 0.0
        pnl = quantity * (mark - previous) if mark is not None and previous is not None else 0.0
        previous_notional = quantity * (previous if previous is not None else 0.0)
        positions[symbol] = (
            quantity,
            previous,
            mark,
            surviving,
            forced,
            gap,
            pnl,
            previous_notional,
        )
    requested = fsum(abs(row[5]) for row in positions.values())
    return positions, requested, CAP / requested if requested > CAP else 1.0


def _hour(
    cmp: _Compare,
    fold: FoldScope,
    stamp: int,
    trade: BookStep,
    settlement: FundingStep,
    reported: HourLedger,
    symbols: tuple[str, ...],
    carry: dict[str, tuple[float, float | None]],
    sources: dict[str, tuple[str, str, str]],
) -> tuple[float, dict[str, float | int | None]]:
    key = (fold.fold, stamp)
    use = stamp + HOUR_NS
    edge, left = use - MS_NS, stamp - MS_NS
    if not (
        fold.start_ns <= _ns(trade.target_finalized_at) <= stamp
        and _ns(trade.use_at) == use
        and _ns(settlement.settlement_end) == edge
    ):
        raise ValueError(f"Incorrect target, trade or settlement clock at {key}")
    if (
        tuple(p.symbol for p in trade.positions) != symbols
        or tuple(p.interval.symbol for p in settlement.positions) != symbols
        or tuple(p.position.symbol for p in reported.instruments) != symbols
    ):
        raise ValueError(f"Incorrect, duplicated or missing instrument-hour keys at {key}")
    cmp.value("ledger.retained_book", key, _encode(reported.book), _encode(trade))
    cmp.value("ledger.retained_funding", key, _encode(reported.funding), _encode(settlement))
    want, desired_turnover, alpha = _trade_targets(trade, carry, edge, use)
    cashflows: list[float] = []
    rows = []
    post_values = []
    for pos, settled, cell in zip(
        trade.positions, settlement.positions, reported.instruments, strict=True
    ):
        symbol = pos.symbol
        ikey = (*key, symbol)
        pre_qty, previous, mark, surviving, forced, gap, price_movement, notional = want[symbol]
        discretionary = gap * alpha
        post_qty = pre_qty if pos.price_valid else 0.0
        if pos.price_valid and mark is not None:
            post_qty += discretionary / mark
        post_values.append(post_qty * (mark if mark is not None else 0.0))
        # Compare against independent expected carry, and use the verified binary64
        # producer state as the next opening lot and event notional input.
        carry[symbol] = (pos.post_quantity, mark)
        for name, value in (
            ("pre_quantity", pre_qty),
            ("previous_mark", previous),
            ("mark", mark),
            ("forced_trade", forced),
            ("discretionary_trade", discretionary),
            ("post_quantity", post_qty),
        ):
            cmp.value(
                f"positions.{name}",
                ikey,
                getattr(pos, name),
                value,
                CELL_ATOL,
                preserve_zero=name
                in {"pre_quantity", "mark", "previous_mark", "forced_trade", "discretionary_trade"},
            )
        cmp.value(
            "positions.marked_notional",
            ikey,
            pos.pre_notional,
            pre_qty * (mark if mark is not None else 0.0),
            CELL_ATOL,
            preserve_zero=True,
        )
        cmp.value("positions.post_notional", ikey, pos.post_notional, post_values[-1], CELL_ATOL)
        cmp.value(
            "positions.carried_notional",
            ikey,
            settled.carried_notional,
            notional,
            CELL_ATOL,
            preserve_zero=True,
        )
        interval = settled.interval
        coverage = interval.coverage.value
        ids = (pos.source_id, interval.source_id, interval.epoch_id)
        if (
            (interval.fold, _ns(interval.timestamp)) != key
            or not all(ids)
            or (sources.setdefault(symbol, ids) != ids or coverage not in _COVERAGE)
        ):
            raise ValueError(f"Funding interval fold, source, epoch or coverage mismatch at {ikey}")
        events = interval.events
        if tuple(item.event for item in settled.settlements) != events:
            raise ValueError(f"Mismatch or duplicated settlement at {ikey}")
        complete = coverage == "COMPLETE"
        receipt = interval.receipt
        if receipt is None and coverage != "UNKNOWN":
            raise ValueError(f"Missing funding coverage receipt at {ikey}")
        if receipt is not None and (
            not is_sha256(receipt.sha256) or _ns(receipt.received_at) < edge
        ):
            raise ValueError(f"Invalid funding coverage receipt at {ikey}")
        if not complete and events:
            raise ValueError(f"Observed funding recorded in an unknown interval at {ikey}")
        amounts = []
        previous_event = left
        for event, item in zip(events, settled.settlements, strict=True):
            e = _ns(event.timestamp)
            received = _ns(event.receipt.received_at)
            if not (
                previous_event < e <= edge
                and is_sha256(event.receipt.sha256)
                and receipt is not None
                and e <= received <= _ns(receipt.received_at)
                and (event.fold, event.symbol, event.source_id, event.epoch_id)
                == (fold.fold, symbol, interval.source_id, interval.epoch_id)
            ):
                raise ValueError(
                    f"Funding event identity, duplicate or interval mismatch at {ikey}"
                )
            previous_event = e
            amount = -notional * event.rate
            amounts.append(amount)
            cmp.value(
                "funding.event_amount",
                (*ikey, e),
                item.cashflow,
                amount,
                CELL_ATOL,
                preserve_zero=True,
            )
        observed = fsum(amounts)
        cashflows.extend(amounts)
        fee = -(abs(discretionary) + abs(forced)) * FEE
        exposed = not complete and notional != 0
        rows.append(
            dict(
                price_movement=price_movement,
                fee_cost=fee,
                observed_funding=observed,
                discretionary_turnover=abs(discretionary),
                forced_turnover=abs(forced),
                event_count=len(events),
                covered_intervals=int(complete),
                unknown_intervals=int(not complete),
                unknown_exposed_intervals=int(exposed),
                unknown_gross_notional=abs(notional) if exposed else 0.0,
                unknown_exposed_hours=int(exposed),
            )
        )
        cmp.value("ledger.retained_position", ikey, _encode(cell.position), _encode(pos))
        cmp.value("ledger.retained_funding_cell", ikey, _encode(cell.funding), _encode(settled))
        cmp.value("funding.cell_amount", ikey, settled.observed_cashflow, observed, CELL_ATOL)
        cmp.value(
            "funding.cell_complete",
            ikey,
            settled.complete_cashflow,
            observed if complete else None,
            CELL_ATOL,
        )
        for field, value in (
            ("price_movement", price_movement),
            ("fee_cost", fee),
            ("observed_result", price_movement + observed + fee),
        ):
            cmp.value(f"instrument.{field}", ikey, getattr(cell, field), value, CELL_ATOL)
        # The C15 cell net uses the independently checked funding subtotal.
        cmp.value(
            "instrument.complete_result",
            ikey,
            cell.complete_result,
            None if exposed else price_movement + observed + fee,
            CELL_ATOL,
        )
    parts = _parts(rows)
    parts["observed_funding"] = fsum(cashflows)
    parts["unknown_exposed_hours"] = int(bool(parts["unknown_exposed_intervals"]))
    _totals(cmp, "funding.hour", key, settlement.totals, parts)
    cmp.value(
        "funding.interval_method",
        key,
        settlement.interval_method_cashflow,
        parts["observed_funding"],
        CELL_ATOL,
    )
    for name, expected in (
        ("price_pnl", parts["price_movement"]),
        ("cost", parts["fee_cost"]),
        ("discretionary_turnover", parts["discretionary_turnover"]),
        ("forced_turnover", parts["forced_turnover"]),
        ("desired_turnover", desired_turnover),
        ("alpha", alpha),
        ("pre_gross", fsum(abs(row[3]) for row in want.values())),
        ("gross", fsum(map(abs, post_values))),
        ("net", fsum(post_values)),
        ("largest", max(map(abs, post_values))),
        (
            "tracking_error",
            fsum(
                abs(p.desired_weight - value)
                for p, value in zip(trade.positions, post_values, strict=True)
            ),
        ),
    ):
        cmp.value(f"book.{name}", key, getattr(trade, name), expected, CELL_ATOL)
    cmp.value(
        "book.forced_exits", key, trade.forced_exits, sum(row[4] != 0 for row in want.values())
    )
    for name, count in (
        ("longs", sum(v > 0 for v in post_values)),
        ("shorts", sum(v < 0 for v in post_values)),
    ):
        cmp.value(f"book.{name}", key, getattr(trade, name), count)
    # The archived binary64 association fixes the signed observation supplied to risk.
    net = trade.price_pnl + settlement.totals.observed_cashflow + trade.cost
    cmp.value(
        "hour.observed_result", key, reported.observed_result, net, CELL_ATOL, preserve_zero=True
    )
    cmp.value(
        "hour.complete_result",
        key,
        reported.complete_result,
        None if parts["unknown_exposed_intervals"] else net,
        CELL_ATOL,
        preserve_zero=True,
    )
    return net, parts


def _risk(values: list[float], periods: int) -> dict[str, float | int | None]:
    """Use independent Decimal moments and running peaks on binary64 observations."""
    with localcontext() as context:
        context.prec = 80
        samples = [Decimal.from_float(x) for x in values]

        def dispersion(items: list[Decimal]) -> Decimal | None:
            if len(items) < 2:
                return None
            mean = sum(items, Decimal(0)) / len(items)
            return (sum(((x - mean) ** 2 for x in items), Decimal(0)) / (len(items) - 1)).sqrt()

        total = sum(samples, Decimal(0))
        mean = total / len(samples)
        volatility = dispersion(samples)
        conditional_downside = dispersion([x for x in samples if x < 0])
        annual_scale = Decimal(periods).sqrt()
        cumulative = peak = drawdown = Decimal(0)
        wealth = compound_peak = Decimal(1)
        compound_drawdown = Decimal(0)
        binary_wealth = 1.0
        compound_defined = True
        for actual, value in zip(values, samples, strict=True):
            cumulative += value
            peak = max(peak, cumulative)
            drawdown = min(drawdown, cumulative - peak)
            if compound_defined:
                binary_wealth *= 1.0 + actual
                compound_defined = actual > -1 and 0 < binary_wealth < float("inf")
                if compound_defined:
                    wealth *= 1 + value
                    compound_peak = max(compound_peak, wealth)
                    compound_drawdown = min(compound_drawdown, wealth / compound_peak - 1)
        return {
            "observations": len(values),
            "periods_per_year": periods,
            "annualized_arithmetic_return": float(mean * periods),
            "annualized_volatility": float(volatility * annual_scale)
            if volatility is not None
            else None,
            "sharpe": float(mean / volatility * annual_scale) if volatility else None,
            "sortino": float(mean / conditional_downside * annual_scale)
            if conditional_downside
            else None,
            "additive_cumulative_pnl": float(total),
            "max_drawdown_additive": float(drawdown),
            "compounded_wealth": float(wealth) if compound_defined else None,
            "max_drawdown_compounded": float(compound_drawdown) if compound_defined else None,
        }


def _trend(evidence: EconomicEvidence, days: tuple[int, ...]) -> dict[int, float]:
    trend, pin = evidence.ledger.trend, evidence.spec.expected_trend_sha256
    if trend is None and pin is None:
        return {}
    if trend is None or trend.expected_sha256 != pin or not trend.source_id:
        raise ValueError("Missing or substituted TREND source pin")
    if any(
        _ns(f.schedule.start) % DAY_NS or _ns(f.schedule.end_exclusive) % DAY_NS
        for f in evidence.spec.folds
    ):
        raise ValueError("TREND product requires whole UTC days")
    result = {_ns(row.day): row.net_return for row in trend.rows}
    if len(result) != len(trend.rows) or result.keys() != set(days):
        raise ValueError("TREND daily support differs from the scheduled UTC days")
    # Reconstruct the established TREND byte contract without a C15 helper.
    encoded = json.dumps(
        {
            "schema": TREND_ID,
            "unit": "FRACTION",
            "source_id": trend.source_id,
            "rows": [
                (pd.Timestamp(ns, unit="ns", tz="UTC").isoformat(), float(result[ns]).hex())
                for ns in sorted(result)
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    if hashlib.sha256(encoded).hexdigest() != pin:
        raise ValueError("TREND logical digest mismatch")
    return result


def _summary(
    cmp: _Compare,
    row: MetricSummary,
    fold: int | None,
    frequency: str,
    layer: str,
    values: list[float],
    contributions: dict[str, float | int | None],
) -> None:
    key = (fold, frequency, layer)
    model = MODEL
    fee, strategy = "FUTURES_15_BPS_ONE_WAY", ACCOUNTING_ID
    funding = (
        "OBSERVED_FUNDING_PARTIAL"
        if contributions["unknown_exposed_intervals"]
        else "COMPLETE_FUNDING"
    )
    if layer == "TREND":
        model, strategy, fee, funding = (
            "NOT_APPLICABLE",
            TREND_ID,
            "TREND_NATIVE_NET",
            "NOT_APPLICABLE",
        )
    elif layer == PRODUCT:
        strategy, fee = PRODUCT_ID, "FUTURES_15_BPS_AND_TREND_NATIVE_NET"
    expected = {
        "experiment": "SP_550a19b500d4232b",
        "model": model,
        "strategy": strategy,
        "portfolio_layer": layer,
        "fold": fold,
        "frequency": frequency,
        "fee": fee,
        "funding": funding,
        "unit": "FRACTION",
        "return_convention": CONVENTION,
    }
    for field, value in expected.items():
        cmp.value(f"metrics.identity.{field}", key, getattr(row.key, field), value)
    for field, value in _risk(values, 8760 if frequency == "HOURLY" else 365).items():
        cmp.value(
            f"metrics.{field}",
            key,
            getattr(row.performance, field),
            value,
            None if field in {"observations", "periods_per_year"} else SUMMARY_ATOL,
        )
    _check_parts(cmp, "metrics.contributions", key, row.contributions, contributions)


type Parts = dict[str, float | int | None]
type Observation = tuple[int, int, float, Parts]


def _day_sign(values: list[float]) -> int:
    # The native day reducer compensates in UTC row order. Reproduce the
    # binary64 sign classification separately from the fsum magnitude oracle.
    total = correction = 0.0
    for value in values:
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    return _sign(total)


def _sign(value: float) -> int:
    if not isfinite(value):
        raise ValueError("Nonfinite signed daily observation")
    return int(value > 0) - int(value < 0)


def _daily_reports(
    cmp: _Compare, evidence: EconomicEvidence, hours: list[Observation]
) -> tuple[list[Observation], dict[int, float], dict[int, float]]:
    grouped: dict[tuple[int, int], list[Observation]] = defaultdict(list)
    for row in hours:
        fold, stamp, _, _ = row
        grouped[fold, stamp - stamp % DAY_NS].append(row)
    daily = evidence.registry.daily
    keys = tuple((row.fold, _ns(row.day)) for row in daily)
    if keys != tuple(grouped) or len({day for _, day in keys}) != len(keys):
        raise ValueError("Daily fold/calendar rows are missing, duplicate or out of order")
    trend = _trend(evidence, tuple(day for _, day in grouped))
    result: list[Observation] = []
    product: dict[int, float] = {}
    for key, row in zip(grouped, daily, strict=True):
        fold, day = key
        group = grouped[key]
        parts = _parts(hour[3] for hour in group)
        hourly_net = [hour[2] for hour in group]
        expected = fsum(hourly_net)
        cmp.value(
            "daily.observed_result_sign", key, _sign(row.observed_result), _day_sign(hourly_net)
        )
        spot = trend.get(day)
        blended = None if spot is None else FUTURES_WEIGHT * expected + TREND_WEIGHT * spot
        known = not parts["unknown_exposed_intervals"]
        cmp.value("daily.hours", key, row.hours, len(group))
        cmp.value(
            "daily.observed_result",
            key,
            row.observed_result,
            expected,
            CELL_ATOL,
        )
        cmp.value(
            "daily.complete_result",
            key,
            row.complete_result,
            expected if known else None,
            CELL_ATOL,
        )
        cmp.value("daily.trend_net", key, row.trend_net, spot, CELL_ATOL, preserve_zero=True)
        cmp.value("daily.product_observed", key, row.product_observed, blended, CELL_ATOL)
        cmp.value(
            "daily.product_complete",
            key,
            row.product_complete,
            blended if known else None,
            CELL_ATOL,
        )
        _check_parts(cmp, "daily.futures", key, row.futures, parts, CELL_ATOL)
        # Use the independently reconciled actual binary64 daily returns for the
        # negative subset; resampling may round a near-zero subtotal differently.
        result.append((fold, day, row.observed_result, parts))
        if blended is not None:
            actual_blended = row.product_observed
            if actual_blended is None:
                raise ValueError("Missing C15 product observation")
            product[day] = actual_blended
    return result, trend, product


def _metric_reports(
    cmp: _Compare,
    evidence: EconomicEvidence,
    hours: list[Observation],
    daily: list[Observation],
    trend: dict[int, float],
    product: dict[int, float],
    folds: tuple[FoldScope, ...],
) -> None:
    hourly_by_fold: dict[int, list[Observation]] = defaultdict(list)
    daily_by_fold: dict[int, list[Observation]] = defaultdict(list)
    for observation in hours:
        hourly_by_fold[observation[0]].append(observation)
    for observation in daily:
        daily_by_fold[observation[0]].append(observation)
    reports = evidence.registry.summaries
    width = 4 if trend else 2
    if len(reports) != width * (len(folds) + 1):
        raise ValueError("Metric scopes are missing or duplicated")
    for i, fold in enumerate((*[scope.fold for scope in folds], None)):
        hourly_scope = hours if fold is None else hourly_by_fold[fold]
        daily_scope = daily if fold is None else daily_by_fold[fold]
        parts = _parts(row[3] for row in hourly_scope)
        offset = i * width
        _summary(
            cmp, reports[offset], fold, "HOURLY", FUTURES, [row[2] for row in hourly_scope], parts
        )
        _summary(
            cmp, reports[offset + 1], fold, "DAILY", FUTURES, [row[2] for row in daily_scope], parts
        )
        if trend:
            spots = [trend[row[1]] for row in daily_scope]
            trend_parts = _parts(())
            trend_parts["trend_net"] = fsum(spots)
            product_parts = parts | {
                name: float(_number(parts, name)) * FUTURES_WEIGHT for name in _MONEY
            }
            product_parts["trend_net"] = fsum(spots) * TREND_WEIGHT
            _summary(cmp, reports[offset + 2], fold, "DAILY", "TREND", spots, trend_parts)
            _summary(
                cmp,
                reports[offset + 3],
                fold,
                "DAILY",
                PRODUCT,
                [product[row[1]] for row in daily_scope],
                product_parts,
            )


def _reconcile(
    cmp: _Compare, evidence: EconomicEvidence, folds: tuple[FoldScope, ...]
) -> tuple[dict[str, int], str]:
    registry, spec, ledger = evidence.registry, evidence.spec, evidence.ledger
    pins = tuple(sorted(spec.folds, key=lambda pin: _ns(pin.schedule.start)))
    declared = tuple(
        FoldScope(pin.schedule.fold, _ns(pin.schedule.start), _ns(pin.schedule.end_exclusive))
        for pin in pins
    )
    if declared != folds or spec.unit != "FRACTION" or spec.return_convention != CONVENTION:
        raise ValueError("C15 authorized fold/calendar, unit or convention mismatch")
    cmp.value("ledger.fold_bindings", "registry", _encode(registry.bindings), _encode(pins))
    for name, value in (
        ("accounting_id", ACCOUNTING_ID),
        ("metrics_id", METRICS_ID),
        ("product_id", PRODUCT_ID if ledger.trend is not None else None),
        ("trend_source_id", ledger.trend.source_id if ledger.trend is not None else None),
        ("trend_sha256", spec.expected_trend_sha256),
        ("policy_id", CAUSAL_ID),
        ("policy_sha256", CAUSAL_SHA),
    ):
        cmp.value(f"ledger.identity.{name}", "registry", getattr(registry, name), value)
    parts_by_fold = {part.book.schedule.fold: part for part in ledger.futures}
    if len(parts_by_fold) != len(ledger.futures) or parts_by_fold.keys() != {f.fold for f in folds}:
        raise ValueError("Duplicate or missing C13/C14 fold")
    expected_keys = tuple(
        (f.fold, ns) for f in folds for ns in range(f.start_ns, f.end_ns, HOUR_NS)
    )
    if tuple((row.fold, _ns(row.book.timestamp)) for row in registry.hourly) != expected_keys:
        raise ValueError("Registry hourly keys do not equal the declared UTC calendar")
    cursor = instrument_hours = 0
    hours: list[Observation] = []
    for fold, pin in zip(folds, pins, strict=True):
        book, funding = parts_by_fold[fold.fold].book, parts_by_fold[fold.fold].funding
        lineage = (pin.desired_sha256, pin.market_tape_sha256, pin.funding_tape_sha256)
        if (
            book.schedule != pin.schedule
            or funding.schedule != pin.schedule
            or (book.desired_sha256, book.tape_sha256) != lineage[:2]
            or (funding.desired_sha256, funding.market_tape_sha256, funding.funding_tape_sha256)
            != lineage
            or not all(map(is_sha256, lineage))
        ):
            raise ValueError(
                f"C13/C14 source, desired or funding tape mismatch in fold {fold.fold}"
            )
        stamps = tuple(range(fold.start_ns, fold.end_ns, HOUR_NS))
        if (
            tuple(_ns(step.timestamp) for step in book.steps) != stamps
            or tuple(_ns(step.timestamp) for step in funding.steps) != stamps
        ):
            raise ValueError(f"C13/C14 hourly support mismatch in fold {fold.fold}")
        symbols = book.symbols
        if not symbols or tuple(sorted(set(symbols))) != symbols or any(not s for s in symbols):
            raise ValueError(f"Invalid C13 roster in fold {fold.fold}")
        carry: dict[str, tuple[float, float | None]] = dict.fromkeys(symbols, (0.0, None))
        sources: dict[str, tuple[str, str, str]] = {}
        fold_hours = []
        for stamp, trade, settlement in zip(stamps, book.steps, funding.steps, strict=True):
            result, parts = _hour(
                cmp,
                fold,
                stamp,
                trade,
                settlement,
                registry.hourly[cursor],
                symbols,
                carry,
                sources,
            )
            fold_hours.append((fold.fold, stamp, result, parts))
            cursor += 1
            instrument_hours += len(symbols)
        hours.extend(fold_hours)
        _totals(
            cmp,
            "funding.fold",
            fold.fold,
            funding.totals,
            _parts(row[3] for row in fold_hours),
            SUMMARY_ATOL,
        )
    daily, trend, product = _daily_reports(cmp, evidence, hours)
    _metric_reports(cmp, evidence, hours, daily, trend, product, folds)
    total = _parts(row[3] for row in hours)
    unknown = int(_number(total, "unknown_intervals"))
    exposed = int(_number(total, "unknown_exposed_intervals"))
    return {
        "hourly_rows": len(hours),
        "instrument_hours": instrument_hours,
        "daily_rows": len(daily),
        "metric_scopes": len(registry.summaries),
        "events": int(_number(total, "event_count")),
        "unknown_intervals": unknown,
        "unknown_exposed_intervals": exposed,
    }, "OBSERVED_FUNDING_PARTIAL" if exposed else "COMPLETE_FUNDING"


def verify_economics(binding: VerificationBinding[EconomicEvidence]) -> VerificationReport:
    """Check pinned synthetic custody, ledger, metrics and funding independently."""
    audit = Audit(binding, VERIFIER_ID, ECONOMIC_SOURCES)
    if not audit.ready or binding.evidence is None:
        return audit.report()
    scope = binding.scope
    if not audit.require(
        "economics.producer_scope",
        (scope.producer_id, scope.model_id, scope.arm_id, scope.target_policy_id)
        == (METRICS_ID, MODEL, "B1_XSEC_B3", CAUSAL_ID),
    ):
        return audit.report()
    if not audit.require("economics.policy_custody", audit.source("c12_policy") == CAUSAL_SHA):
        return audit.report()
    evidence = binding.evidence
    if not audit.require("economics.evidence_type", type(evidence) is EconomicEvidence):
        return audit.report()
    cmp = _Compare(audit)
    try:
        if not audit.payload(economic_input_sha256(evidence.ledger, evidence.spec)):
            return audit.report()
        counts, funding = _reconcile(cmp, evidence, scope.folds)
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, ArithmeticError) as error:
        cmp.finish()
        audit.require("economics.structure", False, str(error))
        return audit.report()
    cmp.finish()
    audit.require(
        "economics.funding_coverage",
        counts["unknown_intervals"] == 0,
        f"{counts['unknown_intervals']} unknown intervals, "
        f"{counts['unknown_exposed_intervals']} with exposure",
        status="INCOMPLETE",
    )
    claim = evidence.superiority
    if claim is not None:
        valid = (
            type(claim) is SuperiorityClaim
            and type(claim.asserted) is bool
            and type(claim.lower) in {int, float}
            and type(claim.upper) in {int, float}
            and isfinite(claim.lower)
            and isfinite(claim.upper)
            and claim.lower <= claim.upper
        )
        if audit.require("economics.confidence_interval", valid):
            if audit.require(
                "economics.superiority_excludes_zero",
                not claim.asserted or claim.lower > 0,
                "A superiority assertion requires a strictly positive interval",
            ):
                audit.require(
                    "economics.superiority_evidence",
                    not claim.asserted,
                    "Synthetic C16 scope supplies no authenticated superiority evidence",
                    status="INCOMPLETE",
                )
    return audit.report(counts, funding)
