"""One-fold SP550 inventory arithmetic on unit reference capital."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOURLY_TURNOVER_CAP = 24 / 8760
ONE_WAY_FEE = 0.0015


@dataclass(frozen=True, slots=True)
class PositionStep:
    symbol: str
    source_id: str
    desired_weight: float
    price_valid: bool
    market_available_at: pd.Timestamp
    previous_mark: float | None
    mark: float | None
    pre_quantity: float
    forced_trade: float
    discretionary_trade: float
    post_quantity: float

    @property
    def carried_notional(self) -> float:
        """Opening lot valued at the preceding row's last mark."""
        return self.pre_quantity * (self.previous_mark or 0.0)

    @property
    def pre_notional(self) -> float:
        """Carried lot valued at the current row's mark, before any trades."""
        return self.pre_quantity * (self.mark or 0.0)

    @property
    def post_notional(self) -> float:
        return self.post_quantity * (self.mark or 0.0)


@dataclass(frozen=True, slots=True)
class BookStep:
    """State at a modeled bar-close transition, with price movement from the prior close."""

    timestamp: pd.Timestamp
    target_finalized_at: pd.Timestamp
    use_at: pd.Timestamp
    positions: tuple[PositionStep, ...]
    price_pnl: float
    discretionary_turnover: float
    forced_turnover: float
    forced_exits: int
    desired_turnover: float
    alpha: float
    pre_gross: float
    gross: float
    net: float
    longs: int
    shorts: int
    largest: float
    tracking_error: float

    @property
    def turnover(self) -> float:
        return self.discretionary_turnover + self.forced_turnover

    @property
    def fee(self) -> float:
        return ONE_WAY_FEE * self.turnover

    @property
    def cost(self) -> float:
        return -self.fee

    @property
    def price_less_fees(self) -> float:
        return self.price_pnl + self.cost

    @property
    def cash_proxy(self) -> float:
        """Frozen 1 - gross statistic, without a collateral or cash-account interpretation."""
        return 1.0 - self.gross


@dataclass(frozen=True, slots=True)
class TrackedHour:
    """Arrays and totals of one tracked bar close, aligned to the caller's roster."""

    previous_mark: np.ndarray
    last: np.ndarray
    tradable: np.ndarray
    stranded: np.ndarray
    forced: np.ndarray
    trade: np.ndarray
    quantity: np.ndarray
    post: np.ndarray
    price_pnl: float
    forced_turnover: float
    discretionary_turnover: float
    desired_turnover: float
    alpha: float
    pre_gross: float
    gross: float
    net: float
    largest: float
    tracking_error: float

    @property
    def turnover(self) -> float:
        return self.discretionary_turnover + self.forced_turnover


def track_hour(
    quantity: np.ndarray, last: np.ndarray, desired: np.ndarray, current: np.ndarray
) -> TrackedHour:
    """One SP550 bar-close transition of the tracked book on unit reference capital.

    `quantity` and `last` are the inventory and last valid marks carried in (NaN where a symbol
    was never marked), `desired` the target weights and `current` this close (NaN or <= 0 where
    unobservable). A held position without a valid price is exited at its last mark, outside the
    turnover cap and with the fee; the remaining gap trades at most `HOURLY_TURNOVER_CAP`.
    """
    current = np.asarray(current, dtype=np.float64)
    target = np.asarray(desired, dtype=np.float64)
    previous_quantity = np.asarray(quantity, dtype=np.float64)
    previous_mark = np.asarray(last, dtype=np.float64)
    if not current.shape == target.shape == previous_quantity.shape == previous_mark.shape:
        raise ValueError("C13 roster arrays must share one shape")
    tradable = np.isfinite(current) & (current > 0)
    last = np.where(tradable, current, previous_mark)
    mark = np.where(np.isfinite(last), last, 0.0)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            moved = np.zeros_like(mark)
            np.subtract(mark, previous_mark, out=moved, where=np.isfinite(previous_mark))
            price_pnl = float(previous_quantity @ moved)

            notional = previous_quantity * mark
            stranded = (~tradable) & (previous_quantity != 0)
            forced = np.where(stranded, -notional, 0.0)
            forced_turnover = float(np.abs(notional[stranded]).sum())
            quantity = np.where(stranded, 0.0, previous_quantity)
            notional = quantity * mark
            pre_gross = float(np.abs(notional).sum())

            gap = np.where(tradable, target - notional, 0.0)
            wanted = float(np.abs(gap).sum())
            alpha = 1.0 if wanted <= HOURLY_TURNOVER_CAP else HOURLY_TURNOVER_CAP / wanted
            trade = alpha * gap
            traded = float(np.abs(trade).sum())
            change = np.zeros_like(trade)
            np.divide(trade, mark, out=change, where=tradable)
            quantity = quantity + change
            post = quantity * mark
            gross = float(np.abs(post).sum())
            net = float(post.sum())
            largest = float(np.abs(post).max(initial=0.0))
            tracking_error = float(np.abs(target - post).sum())
    except FloatingPointError as exc:
        raise ValueError("C13 nonfinite accounting state") from exc

    if (
        np.any(stranded & (forced == 0))
        or np.any((trade != 0) & (change == 0))
        or np.any((quantity != 0) & (post == 0))
    ):
        raise ValueError("C13 underflow erased a nonzero quantity or notional")
    return TrackedHour(
        previous_mark=previous_mark,
        last=last,
        tradable=tradable,
        stranded=stranded,
        forced=forced,
        trade=trade,
        quantity=quantity,
        post=post,
        price_pnl=price_pnl,
        forced_turnover=forced_turnover,
        discretionary_turnover=traded,
        desired_turnover=wanted,
        alpha=alpha,
        pre_gross=pre_gross,
        gross=gross,
        net=net,
        largest=largest,
        tracking_error=tracking_error,
    )


class _TrackedBook:
    """Mutable inventory local to one validated replay. The public result is immutable."""

    def __init__(self, sources: tuple[tuple[str, str], ...]) -> None:
        self._sources = sources
        self._quantity = np.zeros(len(sources), dtype=np.float64)
        self._last = np.full(len(sources), np.nan, dtype=np.float64)

    def step(
        self,
        timestamp: pd.Timestamp,
        finalized_at: pd.Timestamp,
        use_at: pd.Timestamp,
        desired: tuple[float, ...],
        observations: tuple[tuple[float | None, pd.Timestamp], ...],
    ) -> BookStep:
        current = np.asarray([price for price, _ in observations], dtype=np.float64)
        hour = track_hour(
            self._quantity, self._last, np.asarray(desired, dtype=np.float64), current
        )
        step = BookStep(
            timestamp=timestamp,
            target_finalized_at=finalized_at,
            use_at=use_at,
            positions=tuple(
                PositionStep(
                    symbol=symbol,
                    source_id=source,
                    desired_weight=float(desired[i]),
                    price_valid=bool(hour.tradable[i]),
                    market_available_at=observations[i][1],
                    previous_mark=(
                        float(hour.previous_mark[i]) if np.isfinite(hour.previous_mark[i]) else None
                    ),
                    mark=float(hour.last[i]) if np.isfinite(hour.last[i]) else None,
                    pre_quantity=float(self._quantity[i]),
                    forced_trade=float(hour.forced[i]),
                    discretionary_trade=float(hour.trade[i]),
                    post_quantity=float(hour.quantity[i]),
                )
                for i, (symbol, source) in enumerate(self._sources)
            ),
            price_pnl=hour.price_pnl,
            discretionary_turnover=hour.discretionary_turnover,
            forced_turnover=hour.forced_turnover,
            forced_exits=int(hour.stranded.sum()),
            desired_turnover=hour.desired_turnover,
            alpha=hour.alpha,
            pre_gross=hour.pre_gross,
            gross=hour.gross,
            net=hour.net,
            longs=int((hour.post > 0).sum()),
            shorts=int((hour.post < 0).sum()),
            largest=hour.largest,
            tracking_error=hour.tracking_error,
        )
        if not np.isfinite((step.price_pnl, step.turnover, step.fee, step.price_less_fees)).all():
            raise ValueError("C13 nonfinite accounting state")
        self._quantity, self._last = hour.quantity, hour.last
        return step
