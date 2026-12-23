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

from quant.nat import not_nat

STAMP = not_nat(pd.Timestamp("2026-03-01 10:00", tz="UTC"))
NOW = not_nat(pd.Timestamp("2026-03-01 11:01:30", tz="UTC"))


def test_classify_order_status_covers_all_discretionary_outcomes():
    assert classify_order_status(False, 0.1, 0.0, 0.1) == "BLOCKED"
    assert classify_order_status(True, 0.1, 0.0, 0.1) == "MISSED"
    assert classify_order_status(True, 0.1, 0.1, 0.0) == "FILLED"
    assert classify_order_status(True, 0.1, 0.04, 0.0) == "PARTIAL"


def test_build_book_records_handles_filled_partial_blocked_missed_forced_and_in_band_hold():
    # Symbols represent:
    # A: FILLED buy (band-adjusted gap == fill), B: PARTIAL sell,
    # C: BLOCKED + FORCED_EXIT (unpriced held long), D: MISSED (catch-up),
    # E: held inside no-trade band (desired != pre, but gap == 0 -> NO order emitted!)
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
            "gross": 0.35,
            "net": 0.05,
            "funding_complete": True,
            "net_return_complete": np.nan,
        },
        symbols=["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT"],
        desired=np.array([0.10, -0.10, 0.05, 0.08, 0.052]),
        pre=np.array([0.00, 0.00, 0.05, 0.00, 0.050]),
        forced=np.array([0.00, 0.00, -0.05, 0.00, 0.00]),
        gap=np.array([0.06, -0.06, 0.00, 0.04, 0.00]),
        fills=np.array([0.06, -0.04, 0.00, 0.00, 0.00]),
        blocked=np.array([0.00, 0.00, 0.05, 0.04, 0.00]),
        post=np.array([0.06, -0.04, 0.00, 0.00, 0.050]),
        quantity=np.array([0.006, -0.002, 0.0, 0.0, 0.01]),
        mark=np.array([10.0, 20.0, 50.0, 5.0, 5.0]),
        tradable=np.array([True, True, False, True, True]),
        carried=np.array([0.0, 0.0, 0.05, 0.0, 0.05]),
        funding_by_symbol=np.array([0.0, 0.0, -0.0002, 0.0, 0.0001]),
        funding_known=np.array([True, True, True, True, True]),
    )
    records = build_book_records(
        "S1", STAMP, step, capital=10_000.0, cost_rate=0.0015, started_at=NOW, now=NOW
    )

    assert records.ledger["prices_missing"] == 1
    assert records.ledger["funding_complete"] == 1
    assert records.ledger["net_return_complete"] is None

    by_id = {o["order_id"]: o for o in records.orders}
    assert by_id["S1:2026-03-01T10:00:00Z:AAAUSDT"]["status"] == "FILLED"
    assert by_id["S1:2026-03-01T10:00:00Z:AAAUSDT"]["requested_notional"] == pytest.approx(600.0)
    assert by_id["S1:2026-03-01T10:00:00Z:BBBUSDT"]["status"] == "PARTIAL"
    assert by_id["S1:2026-03-01T10:00:00Z:CCCUSDT:FORCED_EXIT"]["status"] == "FORCED_EXIT"
    assert by_id["S1:2026-03-01T10:00:00Z:CCCUSDT"]["status"] == "BLOCKED"
    assert by_id["S1:2026-03-01T10:00:00Z:DDDUSDT"]["status"] == "MISSED"
    # In-band hold on EEEUSDT must NOT emit any spurious order or trade!
    assert "S1:2026-03-01T10:00:00Z:EEEUSDT" not in by_id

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

    assert {f["symbol"] for f in records.funding} == {"CCCUSDT", "EEEUSDT"}


def test_build_pending_records_respects_no_trade_band_and_unbanded_exits():
    step = StepResult(
        stamp=STAMP,
        row={},
        symbols=["AAAUSDT", "BBBUSDT", "DDDUSDT"],
        desired=np.zeros(3),
        pre=np.zeros(3),
        forced=np.zeros(3),
        gap=np.zeros(3),
        fills=np.zeros(3),
        blocked=np.zeros(3),
        post=np.array([0.10, -0.05, 0.08]),
        quantity=np.zeros(3),
        mark=np.ones(3),
        tradable=np.ones(3, dtype=bool),
        carried=np.zeros(3),
        funding_by_symbol=np.zeros(3),
        funding_known=np.ones(3, dtype=bool),
    )
    # Non-zero targets: AAA=0.10, DDD=0.10, CCC=0.10 -> mean_abs = 0.10, base band = 0.05.
    # AAA: post=0.10 -> gap=0.
    # DDD: post=0.08, |0.08 - 0.10| = 0.02 <= 0.05 -> held inside band -> NO pending order!
    # BBB: post=-0.05, target=0.0 -> full exit (band=0.0!) -> BUY +500 USDT.
    # CCC: post=0.00, target=0.10, rel_vol=1.0 -> edge=0.05 -> BUY +500 USDT.
    desired = pd.Series({"AAAUSDT": 0.10, "DDDUSDT": 0.10, "CCCUSDT": 0.10})
    vol_mult = pd.Series({"AAAUSDT": 1.0, "BBBUSDT": 5.0, "DDDUSDT": 1.0, "CCCUSDT": 1.0})
    orders, targets = build_pending_records(
        "S1",
        not_nat(STAMP + pd.Timedelta(hours=1)),
        desired,
        step,
        10_000.0,
        NOW,
        vol_multipliers=vol_mult,
    )
    by_symbol = {o["symbol"]: o for o in orders}
    assert set(by_symbol) == {"BBBUSDT", "CCCUSDT"}
    assert by_symbol["BBBUSDT"]["side"] == "BUY" and by_symbol["BBBUSDT"][
        "requested_notional"
    ] == pytest.approx(500.0)
    assert by_symbol["CCCUSDT"]["side"] == "BUY" and by_symbol["CCCUSDT"][
        "requested_notional"
    ] == pytest.approx(500.0)
    assert all(o["status"] == "PENDING" for o in orders)
    assert {t["symbol"]: t["weight"] for t in targets} == {
        "AAAUSDT": 0.10,
        "DDDUSDT": 0.10,
        "CCCUSDT": 0.10,
    }
