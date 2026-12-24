"""Pure builders turning a `PaperBook` step into ledger, position, order, trade, and funding rows.

No SQLite, clock, or I/O dependencies: every order status transition (`FORCED_EXIT`, `BLOCKED`,
`MISSED`, `FILLED`, `PARTIAL`, `PENDING`) is derived deterministically from the step arrays.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from paper_trading.states import OrderStatus
from paper_trading.storage.db import iso
from paper_trading.strategy.book import EPSILON, StepResult
from quant.nat import not_nat
from quant.no_trade_band import NO_TRADE_BAND_K, band_gap

HOUR = not_nat(pd.Timedelta(hours=1))


def num_or_none(value: float | None) -> float | None:
    """Return finite float, or None for None / NaN / inf."""
    if value is None:
        return None
    try:
        value = float(value)
    except TypeError, ValueError:
        return None
    return value if np.isfinite(value) else None


@dataclass(frozen=True)
class BookRecords:
    """All persistence rows derived from one hourly `PaperBook.step`."""

    ledger: dict[str, Any]
    positions: list[dict[str, Any]]
    orders: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    funding: list[dict[str, Any]]


def classify_order_status(
    tradable: bool | np.bool_, gap: float, fill: float, blocked: float
) -> OrderStatus:
    """Derive discretionary order execution status for one symbol."""
    if not tradable:
        return "BLOCKED"
    if abs(blocked) > EPSILON:
        return "MISSED"
    if abs(fill - gap) <= 1e-12 * max(1.0, abs(gap)):
        return "FILLED"
    return "PARTIAL"


def build_book_records(
    session_id: str,
    stamp: pd.Timestamp,
    step: StepResult,
    capital: float,
    cost_rate: float,
    started_at: pd.Timestamp,
    now: pd.Timestamp,
) -> BookRecords:
    """Build ledger, position, order, trade, and funding rows for a completed book step."""
    stamp_iso = iso(stamp)
    started_iso = iso(started_at)
    now_iso = iso(now)
    executed_iso = iso(stamp + HOUR - pd.Timedelta(milliseconds=1))

    ledger = dict(
        session_id=session_id,
        stamp=stamp_iso,
        **{
            k: (
                None
                if isinstance(v, float) and not np.isfinite(v)
                else (int(v) if isinstance(v, (bool, np.bool_)) else v)
            )
            for k, v in step.row.items()
            if k != "timestamp"
        },
    )
    ledger["prices_missing"] = int((~step.tradable).sum())

    positions = []
    orders = []
    trades = []
    funding = []

    for j, symbol in enumerate(step.symbols):
        if abs(step.post[j]) > EPSILON or abs(step.desired[j]) > EPSILON:
            positions.append(
                dict(
                    session_id=session_id,
                    stamp=stamp_iso,
                    symbol=symbol,
                    quantity=float(step.quantity[j]),
                    mark=num_or_none(step.mark[j]),
                    notional=float(step.post[j]),
                    desired=float(step.desired[j]),
                    tradable=int(step.tradable[j]),
                )
            )

        forced = step.forced[j]
        if abs(forced) > EPSILON:
            # Held symbol without a valid price is force-exited at its last mark.
            order_id = f"{session_id}:{stamp_iso}:{symbol}:FORCED_EXIT"
            side = "BUY" if forced > 0 else "SELL"
            notional_usdt = float(forced * capital)
            cost_usdt = float(-cost_rate * abs(forced) * capital)
            orders.append(
                dict(
                    order_id=order_id,
                    session_id=session_id,
                    created_at=started_iso,
                    row_stamp=stamp_iso,
                    symbol=symbol,
                    side=side,
                    target_weight=0.0,
                    requested_notional=notional_usdt,
                    filled_notional=notional_usdt,
                    fill_price=num_or_none(step.mark[j]),
                    alpha=None,
                    cost=cost_usdt,
                    status="FORCED_EXIT",
                    updated_at=now_iso,
                )
            )
            trades.append(
                dict(
                    trade_id=f"T:{order_id}",
                    session_id=session_id,
                    stamp=stamp_iso,
                    executed_at=executed_iso,
                    symbol=symbol,
                    side=side,
                    notional=notional_usdt,
                    quantity=float(notional_usdt / step.mark[j]),
                    price=float(step.mark[j]),
                    cost=cost_usdt,
                    order_id=order_id,
                )
            )

        gap = step.gap[j] if step.tradable[j] else step.desired[j]
        fill = step.fills[j]
        if abs(gap) > EPSILON or abs(step.blocked[j]) > EPSILON:
            status = classify_order_status(step.tradable[j], gap, fill, step.blocked[j])
            order_id = f"{session_id}:{stamp_iso}:{symbol}"
            orders.append(
                dict(
                    order_id=order_id,
                    session_id=session_id,
                    created_at=started_iso,
                    row_stamp=stamp_iso,
                    symbol=symbol,
                    side="BUY" if gap > 0 else "SELL",
                    target_weight=float(step.desired[j]),
                    requested_notional=float(gap * capital),
                    filled_notional=float(fill * capital),
                    fill_price=num_or_none(step.mark[j]) if step.tradable[j] else None,
                    alpha=float(step.row["alpha"]),
                    cost=float(-cost_rate * abs(fill) * capital),
                    status=status,
                    updated_at=now_iso,
                )
            )
            if abs(fill) > EPSILON and step.tradable[j]:
                trades.append(
                    dict(
                        trade_id=f"T:{order_id}",
                        session_id=session_id,
                        stamp=stamp_iso,
                        executed_at=executed_iso,
                        symbol=symbol,
                        side="BUY" if fill > 0 else "SELL",
                        notional=float(fill * capital),
                        quantity=float(fill * capital / step.mark[j]),
                        price=float(step.mark[j]),
                        cost=float(-cost_rate * abs(fill) * capital),
                        order_id=order_id,
                    )
                )

        if abs(step.carried[j]) > EPSILON:
            funding.append(
                dict(
                    session_id=session_id,
                    stamp=stamp_iso,
                    symbol=symbol,
                    carried=float(step.carried[j]),
                    amount=float(step.funding_by_symbol[j]),
                    known=int(step.funding_known[j]),
                )
            )

    return BookRecords(
        ledger=ledger, positions=positions, orders=orders, trades=trades, funding=funding
    )


def build_pending_records(
    session_id: str,
    row_stamp: pd.Timestamp,
    desired: pd.Series,
    step: StepResult,
    capital: float,
    now: pd.Timestamp,
    *,
    vol_multipliers: pd.Series | None = None,
    band_k: float = NO_TRADE_BAND_K,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build next-hour `PENDING` order rows (band-adjusted) and target weight rows at current marks."""
    row_iso = iso(row_stamp)
    now_iso = iso(now)
    symbols = list(dict.fromkeys(list(step.symbols) + list(desired.index)))
    post = dict(zip(step.symbols, step.post, strict=True))
    pre_arr = np.array([float(post.get(s, 0.0)) for s in symbols], dtype=float)
    target_arr = np.array([float(desired.get(s, 0.0)) for s in symbols], dtype=float)
    rel_vol = (
        None
        if vol_multipliers is None
        else np.array([float(vol_multipliers.get(s, 1.0)) for s in symbols], dtype=float)
    )
    _, gaps = band_gap(
        pre_arr, target_arr, np.ones(len(symbols), dtype=bool), rel_vol, band_k=band_k
    )
    orders = []
    for symbol, target, gap in zip(symbols, target_arr, gaps, strict=True):
        if abs(gap) <= EPSILON:
            continue
        orders.append(
            dict(
                order_id=f"{session_id}:{row_iso}:{symbol}",
                session_id=session_id,
                created_at=now_iso,
                row_stamp=row_iso,
                symbol=symbol,
                side="BUY" if gap > 0 else "SELL",
                target_weight=float(target),
                requested_notional=float(gap * capital),
                filled_notional=None,
                fill_price=None,
                alpha=None,
                cost=None,
                status="PENDING",
                updated_at=now_iso,
            )
        )
    targets = [
        dict(session_id=session_id, stamp=row_iso, symbol=s, weight=float(w))
        for s, w in desired.items()
        if abs(w) > EPSILON
    ]
    return orders, targets
