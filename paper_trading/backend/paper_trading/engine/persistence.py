"""SQLite persistence helpers for `Orchestrator`.

All write methods take an explicit SQLite `conn` so transaction boundaries remain owned and
visible inside `Orchestrator` (one hourly cycle = one atomic transaction).
"""

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from paper_trading.engine.orders import BookRecords, num_or_none
from paper_trading.market.acquisition import DatasetReport
from paper_trading.states import AppState, CycleKind, EventKind, EventLevel, SessionMode
from paper_trading.storage.db import Database, dumps, insert_many, iso
from paper_trading.strategy.prediction import SCORE
from paper_trading.strategy.signals import StampDecision
from paper_trading.strategy.trend import TrendResult
from quant.nat import not_nat

DAY = not_nat(pd.Timedelta(days=1))
SESSION_MODEL_FIELDS = ("model_id", "model_version", "checkpoint_sha256", "manifest_sha256")


class SessionStore:
    """Encapsulates session-scoped SQLite reads and transactional writes."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------ session & state
    def find_session(self, session_id: str | None = None) -> dict[str, Any] | None:
        if session_id:
            return self.db.one("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        return self.db.one("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 1")

    def insert_session(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        created_at: pd.Timestamp,
        mode: SessionMode,
        start: pd.Timestamp,
        anchor: pd.Timestamp,
        trend_start: pd.Timestamp,
        initial_capital: float,
        identity: dict[str, Any],
        strategy_id: str,
        config: dict[str, Any],
    ) -> None:
        conn.execute(
            "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                session_id,
                iso(created_at),
                mode,
                iso(start),
                iso(anchor),
                iso(trend_start),
                float(initial_capital),
                identity["model_id"],
                identity["model_version"],
                identity["checkpoint_sha256"],
                identity["manifest_sha256"],
                strategy_id,
                dumps(config),
            ),
        )
        conn.execute(
            "INSERT INTO app_state (session_id, state, reason, updated_at) VALUES (?,?,?,?)",
            (session_id, "INITIALIZING", "session created", iso(created_at)),
        )

    def load_restoration(
        self, session_id: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any] | None, dict[str, Any] | None]:
        """Load persisted scores, applied signals, book state, and app state to rebuild engines."""
        scores = self.db.frame(
            "SELECT stamp, symbol, score, return_168h_rank FROM predictions"
            " WHERE session_id = ? ORDER BY stamp, symbol",
            (session_id,),
        )
        blended = self.db.frame(
            "SELECT stamp, symbol, weight FROM signals"
            " WHERE session_id = ? AND weight IS NOT NULL AND weight != 0"
            " AND COALESCE(applied, 1) = 1 ORDER BY stamp, symbol",
            (session_id,),
        )
        book_row = self.db.one(
            "SELECT state_json FROM book_state WHERE session_id = ?", (session_id,)
        )
        book_state = json.loads(book_row["state_json"]) if book_row else None
        app_state = self.db.one("SELECT * FROM app_state WHERE session_id = ?", (session_id,))
        return scores, blended, book_state, app_state

    def update_state(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        state: AppState,
        reason: str | None,
        now: pd.Timestamp,
    ) -> None:
        now_iso = iso(now)
        conn.execute(
            "UPDATE app_state SET state = ?, reason = ?, updated_at = ?, heartbeat_at = ? WHERE session_id = ?",
            (state, reason, now_iso, now_iso, session_id),
        )

    def update_heartbeat(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        now: pd.Timestamp,
        next_cycle_at: pd.Timestamp | None = None,
    ) -> None:
        conn.execute(
            "UPDATE app_state SET heartbeat_at = ?, next_cycle_at = COALESCE(?, next_cycle_at)"
            " WHERE session_id = ?",
            (iso(now), iso(next_cycle_at), session_id),
        )

    def insert_event(
        self,
        conn: sqlite3.Connection,
        session_id: str | None,
        at: pd.Timestamp,
        level: EventLevel,
        kind: EventKind,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO events (session_id, at, level, kind, message, data_json) VALUES (?,?,?,?,?,?)",
            (session_id, iso(at), level, kind, message, None if data is None else dumps(data)),
        )

    def save_data_quality(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        checked_at: pd.Timestamp,
        reports: list[DatasetReport],
    ) -> None:
        now_iso = iso(checked_at)
        rows = [
            dict(
                session_id=session_id,
                checked_at=now_iso,
                dataset=r.dataset,
                status=r.status,
                symbols=r.symbols,
                last_timestamp=r.last_timestamp,
                expected_timestamp=r.expected_last,
                lag_seconds=r.lag_seconds,
                missing=len(r.missing),
                details_json=dumps(
                    {
                        "missing": r.missing[:50],
                        "errors": r.errors[:20],
                        "added_rows": r.added_rows,
                        "conflicts": r.conflicts,
                        "complete": r.complete,
                        "seconds": r.seconds,
                    }
                ),
            )
            for r in reports
        ]
        insert_many(conn, "data_quality", rows)

    # ------------------------------------------------------------------ warm-up & cycle records
    def count_warmup_hours(self, session_id: str, start: pd.Timestamp) -> int:
        return self.db.count(
            "SELECT COUNT(DISTINCT stamp) FROM predictions WHERE session_id = ? AND stamp < ?",
            (session_id, iso(start)),
        )

    def cycle_status(self, cycle_id: str) -> str | None:
        row = self.db.one("SELECT status FROM cycles WHERE cycle_id = ?", (cycle_id,))
        return row["status"] if row else None

    def save_warmup_cycle(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        day: pd.Timestamp,
        first_stamp: pd.Timestamp,
        now: pd.Timestamp,
        n_ready: int | None,
        n_scored: int,
        details: dict[str, Any],
    ) -> None:
        now_iso = iso(now)
        conn.execute(
            "INSERT OR IGNORE INTO cycles"
            " (cycle_id, session_id, stamp, kind, status, started_at, finished_at, n_ready, n_scored, details_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                f"{session_id}:{iso(day)}:WARMUP",
                session_id,
                iso(first_stamp),
                "WARMUP",
                "COMPLETED",
                now_iso,
                now_iso,
                n_ready,
                n_scored,
                dumps(details),
            ),
        )

    def save_scores(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        stamp: pd.Timestamp,
        origins_df: pd.DataFrame | None,
        scored_df: pd.DataFrame | None,
        rank_pct: np.ndarray | None,
        origin: str,
    ) -> None:
        stamp_iso = iso(stamp)
        if origins_df is not None:
            insert_many(
                conn,
                "origins",
                [
                    dict(
                        session_id=session_id,
                        stamp=stamp_iso,
                        symbol=symbol,
                        reason=reason,
                        ready=int(ready),
                    )
                    for symbol, reason, ready in zip(
                        origins_df.symbol, origins_df.reason, origins_df.ready, strict=True
                    )
                ],
                replace=True,
            )
        if scored_df is not None and len(scored_df):
            if rank_pct is None:
                raise ValueError("Scores need their percentile ranks")
            insert_many(
                conn,
                "predictions",
                [
                    dict(
                        session_id=session_id,
                        stamp=stamp_iso,
                        symbol=symbol,
                        score=float(score),
                        return_168h_rank=float(momentum),
                        rank_pct=float(pct),
                        origin=origin,
                    )
                    for symbol, score, momentum, pct in zip(
                        scored_df.symbol,
                        scored_df[SCORE],
                        scored_df.return_168h_rank,
                        rank_pct,
                        strict=True,
                    )
                ],
                replace=True,
            )

    def save_decision(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        origin: pd.Timestamp,
        decision: StampDecision,
        applied: bool,
    ) -> None:
        if decision.rows is None or not len(decision.rows):
            return
        origin_iso = iso(origin)
        rows = [
            dict(
                session_id=session_id,
                stamp=origin_iso,
                symbol=symbol,
                persistent_rank=num_or_none(r.persistent_rank),
                strength=num_or_none(r.strength),
                eligible=int(bool(r.eligible)),
                selection=num_or_none(r.selection),
                tcn_weight=num_or_none(r.tcn_weight),
                momentum_weight=num_or_none(r.momentum_weight),
                weight=num_or_none(r.weight),
                applied=int(applied),
            )
            for symbol, r in decision.rows.iterrows()
        ]
        insert_many(conn, "signals", rows, replace=True)

    def save_book(
        self, conn: sqlite3.Connection, session_id: str, stamp: pd.Timestamp, records: BookRecords
    ) -> None:
        # Clear previous cycle's PENDING orders for this row before writing executed outcomes.
        conn.execute(
            "DELETE FROM orders WHERE session_id = ? AND row_stamp = ? AND status = 'PENDING'",
            (session_id, iso(stamp)),
        )
        insert_many(conn, "ledger", [records.ledger], replace=True)
        insert_many(conn, "positions", records.positions, replace=True)
        insert_many(conn, "orders", records.orders, replace=True)
        insert_many(conn, "trades", records.trades, replace=True)
        insert_many(conn, "funding_payments", records.funding, replace=True)

    def save_pending(
        self, conn: sqlite3.Connection, orders: list[dict[str, Any]], targets: list[dict[str, Any]]
    ) -> None:
        insert_many(conn, "orders", orders, replace=True)
        insert_many(conn, "targets", targets, replace=True)

    def save_cycle_complete(
        self,
        conn: sqlite3.Connection,
        *,
        cycle_id: str,
        session_id: str,
        stamp: pd.Timestamp,
        kind: CycleKind,
        due_at: pd.Timestamp,
        started_at: pd.Timestamp,
        finished_at: pd.Timestamp,
        data_as_of: pd.Timestamp,
        n_universe: int | None,
        n_ready: int | None,
        n_scored: int,
        n_signals: int,
        n_orders: int,
        reason: str,
        details: dict[str, Any],
        book_state: dict[str, Any],
        next_cycle_at: pd.Timestamp,
    ) -> None:
        stamp_iso = iso(stamp)
        finished_iso = iso(finished_at)
        conn.execute(
            "INSERT OR REPLACE INTO cycles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                cycle_id,
                session_id,
                stamp_iso,
                kind,
                "COMPLETED",
                iso(due_at),
                iso(started_at),
                finished_iso,
                iso(data_as_of),
                n_universe,
                n_ready,
                n_scored,
                n_signals,
                n_orders,
                reason,
                None,
                dumps(details),
            ),
        )
        conn.execute(
            "INSERT OR REPLACE INTO book_state VALUES (?,?,?)",
            (session_id, stamp_iso, dumps(book_state)),
        )
        conn.execute(
            "UPDATE app_state SET last_cycle_id = ?, last_stamp = ?, heartbeat_at = ?, next_cycle_at = ?"
            " WHERE session_id = ?",
            (cycle_id, stamp_iso, finished_iso, iso(next_cycle_at), session_id),
        )

    # ------------------------------------------------------------------ daily close & halt
    def save_trend_day(
        self, conn: sqlite3.Connection, session_id: str, day: pd.Timestamp, result: TrendResult
    ) -> None:
        daily = result.daily
        insert_many(
            conn,
            "trend_days",
            [
                dict(
                    session_id=session_id,
                    day=iso(d),
                    net=float(net),
                    gross=float(gross),
                    turnover=float(turnover),
                )
                for d, net, gross, turnover in zip(
                    pd.DatetimeIndex(daily.index),
                    daily.net,
                    daily.gross,
                    daily.turnover,
                    strict=True,
                )
            ],
            replace=True,
        )
        symbols = set(result.weights) | set(result.members)
        insert_many(
            conn,
            "trend_positions",
            [
                dict(
                    session_id=session_id,
                    day=iso(day),
                    symbol=s,
                    weight=float(result.weights.get(s, 0.0)),
                    member=int(bool(result.members.get(s))),
                )
                for s in sorted(symbols)
            ],
            replace=True,
        )

    def trend_holdings(self, session_id: str, day: pd.Timestamp) -> set[str]:
        """Symbols the trend sleeve holds after the close of `day`."""
        rows = self.db.query(
            "SELECT symbol FROM trend_positions WHERE session_id = ? AND day = ? AND weight != 0",
            (session_id, iso(day)),
        )
        return {row["symbol"] for row in rows}

    def day_ledger(
        self, conn: sqlite3.Connection, session_id: str, day: pd.Timestamp
    ) -> pd.DataFrame:
        rows = conn.execute(
            "SELECT stamp, net_return, funding_complete FROM ledger"
            " WHERE session_id = ? AND stamp >= ? AND stamp < ?",
            (session_id, iso(day), iso(day + DAY)),
        ).fetchall()
        return pd.DataFrame(rows, columns=["stamp", "net_return", "funding_complete"])

    def previous_equity(
        self, conn: sqlite3.Connection, session_id: str, day: pd.Timestamp
    ) -> tuple[float, float]:
        row = conn.execute(
            "SELECT cumulative, peak FROM equity_daily WHERE session_id = ? AND day < ?"
            " ORDER BY day DESC LIMIT 1",
            (session_id, iso(day)),
        ).fetchone()
        return (float(row[0]), float(row[1])) if row else (0.0, 0.0)

    def save_day_equity(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        day: pd.Timestamp,
        sleeve_a: float,
        sleeve_b: float,
        product: float,
        cumulative: float,
        peak: float,
        drawdown: float,
        equity: float,
        a_hours: int,
        a_funding_complete_hours: int,
        b_available: bool,
    ) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO equity_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                session_id,
                iso(day),
                sleeve_a,
                sleeve_b,
                product,
                cumulative,
                peak,
                drawdown,
                equity,
                a_hours,
                a_funding_complete_hours,
                int(b_available),
                1,
            ),
        )

    def min_drawdown(self, conn: sqlite3.Connection, session_id: str) -> float | None:
        row = conn.execute(
            "SELECT MIN(drawdown) FROM equity_daily WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row[0] if row else None

    def is_halted(self, conn: sqlite3.Connection, session_id: str) -> bool:
        row = conn.execute(
            "SELECT halted FROM app_state WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise RuntimeError(f"Missing app state for session {session_id}")
        return bool(row["halted"])

    def mark_halted(self, conn: sqlite3.Connection, session_id: str) -> None:
        conn.execute("UPDATE app_state SET halted = 1 WHERE session_id = ?", (session_id,))
