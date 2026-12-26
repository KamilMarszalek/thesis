"""Shared SQLite read helpers and row formatters used across API routers."""

import json
import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from paper_trading.api import schemas as S
from paper_trading.runtime import Runtime
from paper_trading.storage.db import iso
from paper_trading.strategy import allocation


def finite(value: float | None) -> float | None:
    """Convert to float if finite, otherwise return None."""
    if value is None:
        return None
    try:
        value = float(value)
    except TypeError, ValueError:
        return None
    return value if math.isfinite(value) else None


def cycle_info(row: dict[str, Any] | None) -> S.CycleInfo | None:
    """Convert a SQLite `cycles` row into `CycleInfo`."""
    if not row:
        return None
    duration = None
    timings = (json.loads(row["details_json"]) if row.get("details_json") else {}).get("timings")
    if timings:  # measured compute time (a replay clock does not move during a cycle)
        duration = round(float(sum(timings.values())), 3)
    elif row.get("started_at") and row.get("finished_at"):
        duration = (
            pd.Timestamp(row["finished_at"]) - pd.Timestamp(row["started_at"])
        ).total_seconds()
    fields = {k: row.get(k) for k in S.CycleInfo.model_fields}
    return S.CycleInfo.model_validate({**fields, "duration_seconds": duration})


class Reader:
    """Read-only query facade over the paper-trading SQLite database."""

    def __init__(self, runtime: Runtime) -> None:
        self.rt = runtime
        self.db = runtime.read_db

    def now(self) -> pd.Timestamp:
        return self.rt.clock.now()

    def session(self) -> dict[str, Any] | None:
        sid = self.rt.session_id()
        if sid is None:
            return None
        return self.db.one("SELECT * FROM sessions WHERE session_id = ?", (sid,))

    def app_state(self, sid: str | None) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM app_state WHERE session_id = ?", (sid,)) if sid else None

    def last_cycle(self, sid: str | None) -> dict[str, Any] | None:
        return (
            self.db.one(
                "SELECT * FROM cycles WHERE session_id = ? AND kind != 'WARMUP' AND status = 'COMPLETED'"
                " ORDER BY stamp DESC LIMIT 1",
                (sid,),
            )
            if sid
            else None
        )

    def latest_decision(self, sid: str | None) -> dict[str, Any] | None:
        """Last completed cycle with `stamp` replaced by the origin it finalized (`cycle stamp - 1h`)."""
        cycle = self.last_cycle(sid)
        if cycle is None:
            return None
        details = json.loads(cycle["details_json"]) if cycle.get("details_json") else {}
        return {**cycle, "stamp": details.get("decision_stamp") or cycle["stamp"]}

    def meta(self, decision: dict[str, Any] | None = None) -> S.Meta:
        session = self.session()
        sid = session["session_id"] if session else None
        cycle = self.last_cycle(sid)
        state = self.app_state(sid)
        now = self.now()
        data_as_of = None
        freshness = None
        if cycle:
            close = pd.Timestamp(cycle["stamp"]) + pd.Timedelta(hours=1)
            data_as_of = iso(close)
            freshness = (now - close).total_seconds()
        return S.Meta(
            generated_at=iso(now),
            session_id=sid,
            snapshot_id=cycle["cycle_id"] if cycle else None,
            decision_id=(decision or {}).get("cycle_id")
            if decision
            else (cycle["cycle_id"] if cycle else None),
            decision_stamp=(decision or {}).get("stamp")
            if decision
            else (cycle["stamp"] if cycle else None),
            data_as_of=data_as_of,
            freshness_seconds=freshness,
            model_id=session["model_id"] if session else None,
            model_version=session["model_version"] if session else None,
            state=self.rt.state() if state is None else state["state"],
        )

    def capital(self, session: dict[str, Any] | None) -> tuple[float, float, float]:
        """Return `(initial_capital, sleeve_a_capital, sleeve_b_capital)` using today's allocation."""
        k0 = (
            float(session["initial_capital"])
            if session
            else float(self.rt.settings.initial_capital)
        )
        w_a, w_b = self.rt.weights()
        return k0, k0 * w_a, k0 * w_b

    def daily_capital(
        self, session: dict[str, Any] | None, days: Iterable[pd.Timestamp | str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(cap_a_array, cap_b_array)` for each UTC day using historical allocations."""
        k0 = (
            float(session["initial_capital"])
            if session
            else float(self.rt.settings.initial_capital)
        )
        rows, default = self.rt.allocations(), self.rt.default_weights()
        weights = [allocation.in_force(rows, d, default) for d in days]
        return (
            np.array([k0 * w for w, _ in weights], dtype=float),
            np.array([k0 * w for _, w in weights], dtype=float),
        )

    def positions_rows(
        self, sid: str | None, session: dict[str, Any] | None
    ) -> tuple[str | None, list[S.PositionRow]]:
        """Latest open positions across sleeve A (TCN perpetuals) and sleeve B (spot trend)."""
        _, cap_a, cap_b = self.capital(session)
        last = self.db.one("SELECT MAX(stamp) AS s FROM ledger WHERE session_id = ?", (sid,))
        stamp = last["s"] if last else None
        out = []
        if stamp:
            prev = self.db.one(
                "SELECT MAX(stamp) AS s FROM ledger WHERE session_id = ? AND stamp < ?",
                (sid, stamp),
            )
            prev_marks = (
                {
                    r["symbol"]: r
                    for r in self.db.query(
                        "SELECT symbol, mark, quantity FROM positions WHERE session_id = ? AND stamp = ?",
                        (sid, prev["s"]),
                    )
                }
                if prev and prev["s"]
                else {}
            )
            for r in self.db.query(
                "SELECT * FROM positions WHERE session_id = ? AND stamp = ? ORDER BY ABS(notional) DESC",
                (sid, stamp),
            ):
                if abs(r["notional"] or 0.0) <= 1e-12:
                    continue
                p = prev_marks.get(r["symbol"])
                upnl = None
                if p and p["mark"] and r["mark"]:
                    upnl = (r["mark"] - p["mark"]) * p["quantity"] * cap_a
                out.append(
                    S.PositionRow(
                        sleeve="A",
                        symbol=r["symbol"],
                        weight=r["notional"],
                        notional_usdt=r["notional"] * cap_a,
                        quantity=r["quantity"] * cap_a,
                        mark=finite(r["mark"]),
                        target_weight=finite(r["desired"]),
                        tradable=bool(r["tradable"]),
                        unrealized_pnl_usdt=finite(upnl),
                    )
                )
        for r in self.trend_positions(sid)[1]:
            out.append(
                S.PositionRow(
                    sleeve="B",
                    symbol=r["symbol"],
                    weight=r["weight"],
                    notional_usdt=r["weight"] * cap_b,
                )
            )
        return stamp, out

    def trend_positions(self, sid: str | None) -> tuple[str | None, list[dict[str, Any]]]:
        """Last closed trend day and its open positions (none after the basket was emptied)."""
        last = self.db.one("SELECT MAX(day) AS d FROM trend_days WHERE session_id = ?", (sid,))
        day = last["d"] if last else None
        return day, self.db.query(
            "SELECT * FROM trend_positions WHERE session_id = ? AND day = ? AND weight != 0"
            " ORDER BY weight DESC",
            (sid, day),
        )

    def equity_rows(self, sid: str | None) -> list[dict[str, Any]]:
        return (
            self.db.query("SELECT * FROM equity_daily WHERE session_id = ? ORDER BY day", (sid,))
            if sid
            else []
        )

    def datasets(self, history: int = 0) -> list[S.DatasetStatus]:
        rows = self.db.query(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY dataset ORDER BY check_id DESC) AS rn"
            " FROM data_quality WHERE session_id = ?) WHERE rn <= ? ORDER BY dataset, check_id DESC",
            (self.rt.session_id(), max(history, 1)),
        )
        out = []
        for r in rows:
            d = json.loads(r["details_json"] or "{}")
            out.append(
                S.DatasetStatus(
                    dataset=r["dataset"],
                    status=r["status"],
                    checked_at=r["checked_at"],
                    symbols=r["symbols"],
                    complete=d.get("complete"),
                    missing=r["missing"],
                    last_timestamp=r["last_timestamp"],
                    expected_timestamp=r["expected_timestamp"],
                    lag_seconds=finite(r["lag_seconds"]),
                    added_rows=d.get("added_rows"),
                    conflicts=d.get("conflicts"),
                    errors=d.get("errors", []),
                    missing_symbols=d.get("missing", []),
                )
            )
        return out
