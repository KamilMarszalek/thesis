"""SQLite persistence helpers for `Orchestrator`.

All write methods take an explicit SQLite `conn` so transaction boundaries remain owned and
visible inside `Orchestrator` (one hourly cycle = one atomic transaction).
"""

import json

import pandas as pd

from paper_trading.engine.orders import num_or_none
from paper_trading.storage.db import dumps, insert_many, iso
from paper_trading.strategy.prediction import SCORE
from quant.nat import not_nat

DAY = not_nat(pd.Timedelta(days=1))
SESSION_MODEL_FIELDS = ("model_id", "model_version", "checkpoint_sha256", "manifest_sha256")


class SessionStore:
    """Encapsulates session-scoped SQLite reads and transactional writes."""

    def __init__(self, db):
        self.db = db

    # ------------------------------------------------------------------ session & state
    def find_session(self, session_id=None):
        if session_id:
            return self.db.one("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        return self.db.one("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 1")

    def insert_session(
        self,
        conn,
        *,
        session_id,
        created_at,
        mode,
        start,
        anchor,
        trend_start,
        initial_capital,
        identity,
        strategy_id,
        config,
    ):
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

    def load_restoration(self, session_id):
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

    def update_state(self, conn, session_id, state, reason, now):
        now_iso = iso(now)
        conn.execute(
            "UPDATE app_state SET state = ?, reason = ?, updated_at = ?, heartbeat_at = ? WHERE session_id = ?",
            (state, reason, now_iso, now_iso, session_id),
        )

    def update_heartbeat(self, conn, session_id, now, next_cycle_at=None):
        conn.execute(
            "UPDATE app_state SET heartbeat_at = ?, next_cycle_at = COALESCE(?, next_cycle_at)"
            " WHERE session_id = ?",
            (iso(now), iso(next_cycle_at), session_id),
        )

    def insert_event(self, conn, session_id, at, level, kind, message, data=None):
        conn.execute(
            "INSERT INTO events (session_id, at, level, kind, message, data_json) VALUES (?,?,?,?,?,?)",
            (session_id, iso(at), level, kind, message, None if data is None else dumps(data)),
        )

    def save_data_quality(self, conn, session_id, checked_at, reports):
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
    def count_warmup_hours(self, session_id, start):
        return self.db.one(
            "SELECT COUNT(DISTINCT stamp) AS n FROM predictions WHERE session_id = ? AND stamp < ?",
            (session_id, iso(start)),
        )["n"]

    def cycle_status(self, cycle_id):
        row = self.db.one("SELECT status FROM cycles WHERE cycle_id = ?", (cycle_id,))
        return row["status"] if row else None

    def save_warmup_cycle(
        self, conn, session_id, day, first_stamp, now, n_ready, n_scored, details
    ):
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

    def save_scores(self, conn, session_id, stamp, origins_df, scored_df, rank_pct, origin):
        stamp_iso = iso(stamp)
        if origins_df is not None:
            insert_many(
                conn,
                "origins",
                [
                    dict(
                        session_id=session_id,
                        stamp=stamp_iso,
                        symbol=r.symbol,
                        reason=r.reason,
                        ready=int(r.ready),
                    )
                    for r in origins_df.itertuples()
                ],
                replace=True,
            )
        if scored_df is not None and len(scored_df):
            insert_many(
                conn,
                "predictions",
                [
                    dict(
                        session_id=session_id,
                        stamp=stamp_iso,
                        symbol=r.symbol,
                        score=float(getattr(r, SCORE)),
                        return_168h_rank=float(r.return_168h_rank),
                        rank_pct=float(pct),
                        origin=origin,
                    )
                    for r, pct in zip(scored_df.itertuples(), rank_pct, strict=True)
                ],
                replace=True,
            )

    def save_decision(self, conn, session_id, origin, decision, applied):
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

    def save_book(self, conn, session_id, stamp, records):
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

    def save_pending(self, conn, orders, targets):
        insert_many(conn, "orders", orders, replace=True)
        insert_many(conn, "targets", targets, replace=True)

    def save_cycle_complete(
        self,
        conn,
        *,
        cycle_id,
        session_id,
        stamp,
        kind,
        due_at,
        started_at,
        finished_at,
        data_as_of,
        n_universe,
        n_ready,
        n_scored,
        n_signals,
        n_orders,
        reason,
        details,
        book_state,
        next_cycle_at,
    ):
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
    def save_trend_day(self, conn, session_id, day, result):
        insert_many(
            conn,
            "trend_days",
            [
                dict(
                    session_id=session_id,
                    day=iso(d),
                    net=float(r.net),
                    gross=float(r.gross),
                    turnover=float(r.turnover),
                )
                for d, r in result.daily.iterrows()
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

    def day_ledger(self, conn, session_id, day):
        rows = conn.execute(
            "SELECT stamp, net_return, funding_complete FROM ledger"
            " WHERE session_id = ? AND stamp >= ? AND stamp < ?",
            (session_id, iso(day), iso(day + DAY)),
        ).fetchall()
        return pd.DataFrame(rows, columns=["stamp", "net_return", "funding_complete"])

    def previous_equity(self, conn, session_id, day):
        row = conn.execute(
            "SELECT cumulative, peak FROM equity_daily WHERE session_id = ? AND day < ?"
            " ORDER BY day DESC LIMIT 1",
            (session_id, iso(day)),
        ).fetchone()
        return (float(row[0]), float(row[1])) if row else (0.0, 0.0)

    def save_day_equity(
        self,
        conn,
        *,
        session_id,
        day,
        sleeve_a,
        sleeve_b,
        product,
        cumulative,
        peak,
        drawdown,
        equity,
        a_hours,
        a_funding_complete_hours,
        b_available,
    ):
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

    def min_drawdown(self, conn, session_id):
        row = conn.execute(
            "SELECT MIN(drawdown) FROM equity_daily WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row[0] if row else None

    def is_halted(self, conn, session_id):
        row = conn.execute(
            "SELECT halted FROM app_state WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise RuntimeError(f"Missing app state for session {session_id}")
        return bool(row["halted"])

    def mark_halted(self, conn, session_id):
        conn.execute("UPDATE app_state SET halted = 1 WHERE session_id = ?", (session_id,))
