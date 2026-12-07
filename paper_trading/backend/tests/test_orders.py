"""Fast unit tests for pure order/trade/funding/pending row builders (no SQLite or disk I/O)."""

import numpy as np
import pandas as pd
import pytest
from paper_trading.engine.orders import (
    build_book_records,
    build_pending_records,
    classify_order_status,
)
from paper_trading.strategy.book import StepResult

STAMP = pd.Timestamp("2026-03-01 10:00", tz="UTC")
NOW = pd.Timestamp("2026-03-01 11:01:30", tz="UTC")


def test_classify_order_status_covers_all_discretionary_outcomes():
    assert classify_order_status(False, 0.1, 0.0, 0.1) == "BLOCKED"
    assert classify_order_status(True, 0.1, 0.0, 0.1) == "MISSED"
    assert classify_order_status(True, 0.1, 0.1, 0.0) == "FILLED"
    assert classify_order_status(True, 0.1, 0.04, 0.0) == "PARTIAL"


def test_build_book_records_handles_filled_partial_blocked_missed_and_forced_exit():
    # Symbols represent:
    # A: FILLED buy, B: PARTIAL sell, C: BLOCKED + FORCED_EXIT (unpriced held long), D: MISSED (catch-up)
    step = StepResult(
        stamp=STAMP,
        row={
            "timestamp": STAMP,
            "price": 0.001,
            "funding": -0.0002,
            "cost": -0.0003,
            "traded": 0.2,
            "forced_traded": 0.05,
            "forced_exits": 1,
            "alpha": 0.5,
            "gross": 0.3,
            "net": 0.0,
            "funding_complete": True,
            "net_return_complete": np.nan,
        },
        symbols=["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"],
        desired=np.array([0.10, -0.10, 0.05, 0.08]),
        pre=np.array([0.00, 0.00, 0.05, 0.00]),
        forced=np.array([0.00, 0.00, -0.05, 0.00]),
        fills=np.array([0.10, -0.04, 0.00, 0.00]),
        blocked=np.array([0.00, 0.00, 0.05, 0.08]),
        post=np.array([0.10, -0.04, 0.00, 0.00]),
        quantity=np.array([0.01, -0.002, 0.0, 0.0]),
        mark=np.array([10.0, 20.0, 50.0, 5.0]),
        tradable=np.array([True, True, False, True]),
        carried=np.array([0.0, 0.0, 0.05, 0.0]),
        funding_by_symbol=np.array([0.0, 0.0, -0.0002, 0.0]),
        funding_known=np.array([True, True, True, True]),
    )
    records = build_book_records(
        "S1", STAMP, step, capital=10_000.0, cost_rate=0.0015, started_at=NOW, now=NOW
    )

    assert records.ledger["prices_missing"] == 1
    assert records.ledger["funding_complete"] == 1
    assert records.ledger["net_return_complete"] is None

    by_id = {o["order_id"]: o for o in records.orders}
    assert by_id["S1:2026-03-01T10:00:00Z:AAAUSDT"]["status"] == "FILLED"
    assert by_id["S1:2026-03-01T10:00:00Z:BBBUSDT"]["status"] == "PARTIAL"
    assert by_id["S1:2026-03-01T10:00:00Z:CCCUSDT:FORCED_EXIT"]["status"] == "FORCED_EXIT"
    assert by_id["S1:2026-03-01T10:00:00Z:CCCUSDT"]["status"] == "BLOCKED"
    assert by_id["S1:2026-03-01T10:00:00Z:DDDUSDT"]["status"] == "MISSED"

    trade_orders = {t["order_id"]: t for t in records.trades}
    assert set(trade_orders) == {
        "S1:2026-03-01T10:00:00Z:AAAUSDT",
        "S1:2026-03-01T10:00:00Z:BBBUSDT",
        "S1:2026-03-01T10:00:00Z:CCCUSDT:FORCED_EXIT",
    }
    forced_trade = trade_orders["S1:2026-03-01T10:00:00Z:CCCUSDT:FORCED_EXIT"]
    assert forced_trade["side"] == "SELL"
    assert forced_trade["notional"] == pytest.approx(-500.0)
    assert forced_trade["quantity"] == pytest.approx(-10.0)
    assert forced_trade["cost"] == pytest.approx(-0.75)

    assert len(records.funding) == 1 and records.funding[0]["symbol"] == "CCCUSDT"


def test_build_pending_records_emits_nonzero_gaps_and_targets():
    step = StepResult(
        stamp=STAMP,
        row={},
        symbols=["AAAUSDT", "BBBUSDT"],
        desired=np.zeros(2),
        pre=np.zeros(2),
        forced=np.zeros(2),
        fills=np.zeros(2),
        blocked=np.zeros(2),
        post=np.array([0.10, -0.05]),
        quantity=np.zeros(2),
        mark=np.ones(2),
        tradable=np.ones(2, dtype=bool),
        carried=np.zeros(2),
        funding_by_symbol=np.zeros(2),
        funding_known=np.ones(2, dtype=bool),
    )
    desired = pd.Series(
        {"AAAUSDT": 0.10, "CCCUSDT": 0.08}
    )  # AAA unchanged, BBB exits to 0, CCC new
    orders, targets = build_pending_records(
        "S1", STAMP + pd.Timedelta(hours=1), desired, step, 10_000.0, NOW
    )
    by_symbol = {o["symbol"]: o for o in orders}
    assert set(by_symbol) == {"BBBUSDT", "CCCUSDT"}
    assert by_symbol["BBBUSDT"]["side"] == "BUY" and by_symbol["BBBUSDT"][
        "requested_notional"
    ] == pytest.approx(500.0)
    assert by_symbol["CCCUSDT"]["side"] == "BUY" and by_symbol["CCCUSDT"][
        "requested_notional"
    ] == pytest.approx(800.0)
    assert all(o["status"] == "PENDING" for o in orders)
    assert {t["symbol"]: t["weight"] for t in targets} == {"AAAUSDT": 0.10, "CCCUSDT": 0.08}
