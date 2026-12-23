"""Capital allocation between the TCN sleeve (A) and the TREND sleeve (B).

The product weights of the model package (w_A, w_B) are the default allocation of every session.
A different split can be set while a session runs; it takes effect at the next UTC day boundary,
so a day is always accounted with one allocation:

    product(d) = w_A(d) * A(d) + w_B(d) * B(d)      w_A(d) + w_B(d) = 1, both in [0, 1]

Sleeve decisions are fractions of sleeve capital, so the allocation does not change what a sleeve
trades; it scales the sleeve's USDT amounts (sleeve capital = K0 * w) and its contribution to the
product, and through the product the drawdown and the risk halt. A sleeve at 0 % keeps running
(its returns stay visible) but contributes nothing.
"""

import math
import sqlite3
from dataclasses import dataclass

import pandas as pd

from paper_trading.states import AllocationSource
from paper_trading.storage.db import iso
from quant.nat import not_nat

DIGITS = 6  # the package weights have six decimals (0.669608 / 0.330392)
DAY = not_nat(pd.Timedelta(days=1))


@dataclass(frozen=True)
class Allocation:
    effective_day: str
    w_a: float
    w_b: float
    set_at: str
    source: AllocationSource  # "package" is the default split


def split(tcn_share: float) -> tuple[float, float]:
    """Validated (w_A, w_B) for a TCN share in [0, 1]; the two always sum to one."""
    share = float(tcn_share)
    if not math.isfinite(share) or share < 0.0 or share > 1.0:
        raise ValueError("the TCN share must be between 0 and 1")
    w_a = round(share, DIGITS)
    return w_a, round(1.0 - w_a, DIGITS)


def next_day(now: pd.Timestamp) -> pd.Timestamp:
    """First UTC day a change made at `now` applies to."""
    return not_nat(pd.Timestamp(now)).tz_convert("UTC").floor("D") + DAY


def history(conn: sqlite3.Connection, session_id: str) -> list[Allocation]:
    """All allocations of a session, oldest first (empty for a database without the table)."""
    try:
        rows = conn.execute(
            "SELECT effective_day, w_a, w_b, set_at, source FROM allocations WHERE session_id = ? ORDER BY effective_day",
            (session_id,),
        ).fetchall()
    except sqlite3.OperationalError:  # schema older than the allocation table (read-only archive)
        return []
    return [Allocation(*tuple(r)) for r in rows]


def in_force(
    rows: list[Allocation], day: pd.Timestamp | str, default: tuple[float, float]
) -> tuple[float, float]:
    """(w_A, w_B) for UTC `day`: the latest allocation effective on or before it, else `default`."""
    key = iso(pd.Timestamp(day).floor("D"))
    current = default
    for row in rows:
        if row.effective_day <= key:
            current = (row.w_a, row.w_b)
        else:
            break
    return current


def ensure_default(
    conn: sqlite3.Connection,
    session_id: str,
    first_day: pd.Timestamp,
    weights: tuple[float, float],
    now: pd.Timestamp,
) -> bool:
    """Record the package allocation for a session that has none yet (new or migrated database)."""
    if conn.execute(
        "SELECT 1 FROM allocations WHERE session_id = ? LIMIT 1", (session_id,)
    ).fetchone():
        return False
    conn.execute(
        "INSERT INTO allocations VALUES (?,?,?,?,?,?)",
        (
            session_id,
            iso(pd.Timestamp(first_day).floor("D")),
            weights[0],
            weights[1],
            iso(now),
            "package",
        ),
    )
    return True


def schedule(
    conn: sqlite3.Connection,
    session_id: str,
    tcn_share: float,
    now: pd.Timestamp,
    default: tuple[float, float],
) -> tuple[str, float, float, bool]:
    """Set the allocation from the next UTC day. Returns (effective_day, w_A, w_B, changed).

    Setting the split that is already in force for that day removes a pending change instead of
    recording a duplicate. Allocations already in force are never rewritten.
    """
    w_a, w_b = split(tcn_share)
    day = iso(next_day(now))
    conn.execute(
        "DELETE FROM allocations WHERE session_id = ? AND effective_day >= ? AND source = 'user'",
        (session_id, day),
    )
    before = in_force(history(conn, session_id), day, default)
    if (round(before[0], DIGITS), round(before[1], DIGITS)) == (w_a, w_b):
        return day, w_a, w_b, False
    # OR REPLACE: a session that starts tomorrow has its package row on that day
    conn.execute(
        "INSERT OR REPLACE INTO allocations VALUES (?,?,?,?,?,?)",
        (session_id, day, w_a, w_b, iso(now), "user"),
    )
    return day, w_a, w_b, True
