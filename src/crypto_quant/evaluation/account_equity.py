"""C15 performance from marked account equity and the actual IOC execution population."""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Context, Decimal, DecimalException, localcontext
from fractions import Fraction
from math import expm1, isfinite, log, log1p
from statistics import mean, variance

import pandas as pd

from crypto_quant.execution.fill_replay import OrderResult, OrderStatus, SimulatedFill
from crypto_quant.provenance.observations import utc_timestamp

_ZERO = Fraction(0)
_YEAR_NS = 365 * 24 * 60 * 60 * 10**9


@dataclass(frozen=True, slots=True)
class EquitySample:
    """Marked end-of-period values at one UTC instant, with explicit unknowns."""

    timestamp: pd.Timestamp
    equity: Fraction | None
    gross: Fraction | None
    leverage: Fraction | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", utc_timestamp(self.timestamp))
        for value in (self.equity, self.gross, self.leverage):
            if value is not None and type(value) is not Fraction:
                raise ValueError("Expected exact Fraction equity, gross and leverage values")
        for value in (self.gross, self.leverage):
            if value is not None and value < 0:
                raise ValueError("Gross exposure and leverage must be nonnegative")


@dataclass(frozen=True, slots=True)
class AccountPerformance:
    """Exact account reductions, with approximate annualized ratios."""

    initial_equity: Fraction | None
    final_equity: Fraction | None
    periodic_returns: tuple[Fraction, ...] | None
    total_return: Fraction | None
    cagr: float | None
    max_drawdown: Fraction | None
    annualized_volatility: float | None
    sharpe: float | None
    turnover_notional: Fraction
    fees: Fraction
    observed_funding: Fraction
    complete_funding: Fraction | None
    terminal_gross: Fraction | None
    max_gross: Fraction | None
    terminal_leverage: Fraction | None
    max_leverage: Fraction | None
    fill_ratio: Fraction | None
    unresolved_orders: int
    terminal_cash: Fraction


def _execution_totals(
    fills: Iterable[SimulatedFill], orders: Iterable[OrderResult]
) -> tuple[Fraction, Fraction, Fraction | None, int]:
    turnover = fees = executed = requested = _ZERO
    unresolved = 0
    fill_ids: set[str] = set()
    order_ids: set[str] = set()
    fills_by_order: dict[str, SimulatedFill] = {}

    for fill in fills:
        if type(fill) is not SimulatedFill:
            raise ValueError("Expected a W9.5A simulated fill")
        order_id = fill.admission.order.order_id
        if fill.fill_id in fill_ids or order_id in fills_by_order:
            raise ValueError("Duplicate fill identity or multiple fills for one IOC order")
        fill_ids.add(fill.fill_id)
        fills_by_order[order_id] = fill
        quantity, price = Fraction(fill.quantity), Fraction(fill.price)
        notional, fee = Fraction(fill.notional), Fraction(fill.fee)
        if quantity <= 0 or price <= 0 or notional != quantity * price or fee < 0:
            raise ValueError("Invalid fill quantity, notional or fee")
        executed += quantity
        turnover += notional
        fees += fee

    for result in orders:
        if type(result) is not OrderResult:
            raise ValueError("Expected a W9.5A order result")
        order = result.order
        if order.order_id in order_ids:
            raise ValueError("Duplicate order identity")
        order_ids.add(order.order_id)
        fill = fills_by_order.pop(order.order_id, None)
        if fill != result.fill:
            raise ValueError("Fill population differs from its matching order result")

        submission = order.target.submitted_at
        earliest = utc_timestamp(order.earliest_execution_at)
        attempt = utc_timestamp(order.attempt_at)
        completed = utc_timestamp(result.completed_at)
        if not (submission <= earliest <= attempt and submission <= completed <= attempt):
            raise ValueError("Invalid order chronology")
        if fill is not None and utc_timestamp(fill.executed_at) != completed:
            raise ValueError("Fill chronology differs from order completion")
        if fill is not None and completed != attempt:
            raise ValueError("Fill chronology differs from the scheduled IOC attempt")

        quantity = Fraction(order.requested_quantity)
        filled = _ZERO if fill is None else Fraction(fill.quantity)
        residual = quantity - filled
        if residual < 0 or residual != Fraction(result.residual_quantity):
            raise ValueError("Order requested quantity and actual fill do not reconcile")
        if (fill is not None) != (result.status in (OrderStatus.FILLED, OrderStatus.PARTIAL)) or (
            fill is not None and (residual == 0) != (result.status is OrderStatus.FILLED)
        ):
            raise ValueError("Order status differs from its actual fill or residual")
        requested += quantity
        unresolved += int(residual > 0)

    if fills_by_order:
        raise ValueError("Actual fill has no matching order result")
    return turnover, fees, executed / requested if requested > 0 else None, unresolved


def _cagr(total_return: Fraction, elapsed_ns: int) -> float | None:
    scale = Fraction(_YEAR_NS, elapsed_ns)
    try:
        # Near zero, scaling the exact fraction first preserves subnormal annual returns.
        if abs(total_return) < Fraction(1, 10**16):
            scaled_log = float(total_return * scale)
        elif abs(total_return) <= Fraction(1, 2):
            scaled_log = log1p(float(total_return)) * float(scale)
        else:
            ratio = total_return + 1
            scaled_log = (log(ratio.numerator) - log(ratio.denominator)) * float(scale)
        annual = expm1(scaled_log)
    except OverflowError, ValueError:
        return None
    return annual if isfinite(annual) and annual > -1.0 else None


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _annualized_dispersion(
    returns: tuple[Fraction, ...], spacing_ns: int
) -> tuple[float | None, float | None]:
    sample_variance = variance(returns)
    if sample_variance == 0:
        return 0.0, None
    try:
        with localcontext(Context(prec=50)):
            scale = _decimal(Fraction(_YEAR_NS, spacing_ns)).sqrt()
            sd = _decimal(sample_variance).sqrt()
            annual_vol = float(sd * scale)
            sharpe = float(_decimal(mean(returns)) / sd * scale)
    except DecimalException, OverflowError:
        return None, None
    return (
        annual_vol if isfinite(annual_vol) and annual_vol > 0.0 else None,
        sharpe if isfinite(sharpe) else None,
    )


def summarize_account_equity(
    samples: Iterable[EquitySample],
    *,
    fills: Iterable[SimulatedFill],
    orders: Iterable[OrderResult],
    observed_funding: Fraction,
    funding_complete: bool,
    terminal_cash: Fraction,
    extra_unresolved_orders: int = 0,
    admissible: bool = True,
) -> AccountPerformance:
    """Report matched order costs and financial performance on a strictly increasing grid.

    Fill ratio is executed base quantity over requested base quantity. Positive order
    residuals and sizing failures count as unresolved. Drawdown is the signed loss from
    the marked peak. CAGR uses exact elapsed time and a 365-day year. Volatility and
    zero-risk-free Sharpe use sample variance and require at least two equally spaced returns.
    """
    if type(observed_funding) is not Fraction or type(terminal_cash) is not Fraction:
        raise ValueError("Expected exact Fraction funding and cash")
    if type(funding_complete) is not bool or type(admissible) is not bool:
        raise ValueError("Expected explicit accounting completeness and admissibility")
    if type(extra_unresolved_orders) is not int or extra_unresolved_orders < 0:
        raise ValueError("Expected a nonnegative count of unresolved sizing orders")
    turnover, fees, fill_ratio, unresolved = _execution_totals(fills, orders)

    marks = tuple(samples)
    if any(type(sample) is not EquitySample for sample in marks):
        raise ValueError("Expected marked EquitySample values")
    gaps = tuple(
        right.timestamp.value - left.timestamp.value
        for left, right in zip(marks, marks[1:], strict=False)
    )
    if any(gap <= 0 for gap in gaps):
        raise ValueError("Equity sample timestamps must be strictly increasing")

    first = marks[0] if marks else None
    last = marks[-1] if marks else None
    equities = tuple(sample.equity for sample in marks if sample.equity is not None)
    grosses = tuple(sample.gross for sample in marks if sample.gross is not None)
    leverages = tuple(sample.leverage for sample in marks if sample.leverage is not None)
    returns = total_return = cagr = drawdown = annual_vol = sharpe = None
    if (
        admissible
        and funding_complete
        and equities
        and len(equities) == len(marks)
        and all(equity > 0 for equity in equities)
    ):
        returns = tuple(
            right / left - 1 for left, right in zip(equities, equities[1:], strict=False)
        )
        if gaps:
            total_return = equities[-1] / equities[0] - 1
            cagr = _cagr(total_return, sum(gaps))
            peak, drawdown = equities[0], _ZERO
            for equity in equities[1:]:
                peak = max(peak, equity)
                drawdown = min(drawdown, equity / peak - 1)
            if len(gaps) >= 2 and all(gap == gaps[0] for gap in gaps):
                annual_vol, sharpe = _annualized_dispersion(returns, gaps[0])

    return AccountPerformance(
        initial_equity=first.equity if first is not None else None,
        final_equity=last.equity if last is not None else None,
        periodic_returns=returns,
        total_return=total_return,
        cagr=cagr,
        max_drawdown=drawdown,
        annualized_volatility=annual_vol,
        sharpe=sharpe,
        turnover_notional=turnover,
        fees=fees,
        observed_funding=observed_funding,
        complete_funding=observed_funding if funding_complete else None,
        terminal_gross=last.gross if last is not None else None,
        max_gross=max(grosses) if grosses and len(grosses) == len(marks) else None,
        terminal_leverage=last.leverage if last is not None else None,
        max_leverage=max(leverages) if leverages and len(leverages) == len(marks) else None,
        fill_ratio=fill_ratio,
        unresolved_orders=unresolved + extra_unresolved_orders,
        terminal_cash=terminal_cash,
    )
