"""SQLite persistence: schema migrations, one writer, many readers.

Every hourly cycle is written in one transaction, so a crash leaves either the whole cycle or
none of it. Identifiers are deterministic (`<session>:<ISO stamp>`), and the cycle row is unique
per (session, stamp), which makes a repeated cycle a no-op instead of a duplicate.
"""

import json
import sqlite3
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, overload

import pandas as pd
from pandas.api.typing import NaTType

MIGRATIONS = [
    (
        1,
        "initial schema",
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            mode TEXT NOT NULL,
            start_hour TEXT NOT NULL,
            chain_anchor TEXT NOT NULL,
            trend_start TEXT NOT NULL,
            initial_capital REAL NOT NULL,
            model_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            strategy_id TEXT NOT NULL,
            config_json TEXT NOT NULL
        );
        CREATE TABLE app_state (
            session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
            state TEXT NOT NULL,
            reason TEXT,
            updated_at TEXT NOT NULL,
            last_cycle_id TEXT,
            last_stamp TEXT,
            next_cycle_at TEXT,
            heartbeat_at TEXT,
            halted INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE cycles (
            cycle_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(session_id),
            stamp TEXT NOT NULL,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            scheduled_at TEXT,
            started_at TEXT,
            finished_at TEXT,
            data_as_of TEXT,
            n_universe INTEGER,
            n_ready INTEGER,
            n_scored INTEGER,
            n_signals INTEGER,
            n_orders INTEGER,
            reason TEXT,
            error TEXT,
            details_json TEXT
        );
        CREATE INDEX cycles_session_stamp ON cycles(session_id, stamp);
        CREATE TABLE origins (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, symbol TEXT NOT NULL,
            reason TEXT NOT NULL, ready INTEGER NOT NULL,
            PRIMARY KEY (session_id, stamp, symbol)
        );
        CREATE TABLE predictions (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, symbol TEXT NOT NULL,
            score REAL NOT NULL, return_168h_rank REAL, rank_pct REAL, origin TEXT NOT NULL,
            PRIMARY KEY (session_id, stamp, symbol)
        );
        CREATE TABLE universe (
            session_id TEXT NOT NULL, day TEXT NOT NULL, symbol TEXT NOT NULL,
            median_quote_volume_30d REAL,
            PRIMARY KEY (session_id, day, symbol)
        );
        CREATE TABLE signals (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, symbol TEXT NOT NULL,
            persistent_rank REAL, strength REAL, eligible INTEGER, selection REAL,
            tcn_weight REAL, momentum_weight REAL, weight REAL, applied INTEGER,
            PRIMARY KEY (session_id, stamp, symbol)
        );
        CREATE TABLE targets (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, symbol TEXT NOT NULL, weight REAL NOT NULL,
            PRIMARY KEY (session_id, stamp, symbol)
        );
        CREATE TABLE ledger (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL,
            price REAL, funding REAL, cost REAL, traded REAL, forced_traded REAL, forced_exits INTEGER,
            alpha REAL, pre_gross REAL, desired_turnover REAL, gross REAL, net REAL,
            longs INTEGER, shorts INTEGER, largest REAL,
            tracking_error REAL, stale_gross REAL, filled_orders INTEGER, blocked_orders INTEGER,
            funding_unknown_gross REAL, funding_complete INTEGER, net_return REAL,
            net_return_complete REAL, cash REAL, prices_missing INTEGER,
            PRIMARY KEY (session_id, stamp)
        );
        CREATE TABLE positions (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, symbol TEXT NOT NULL,
            quantity REAL, mark REAL, notional REAL, desired REAL, tradable INTEGER,
            PRIMARY KEY (session_id, stamp, symbol)
        );
        CREATE TABLE book_state (
            session_id TEXT PRIMARY KEY, stamp TEXT, state_json TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL, created_at TEXT NOT NULL, row_stamp TEXT NOT NULL,
            symbol TEXT NOT NULL, side TEXT NOT NULL, target_weight REAL, requested_notional REAL,
            filled_notional REAL, fill_price REAL, alpha REAL, cost REAL, status TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX orders_session_row ON orders(session_id, row_stamp);
        CREATE TABLE trades (
            trade_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, executed_at TEXT NOT NULL,
            symbol TEXT NOT NULL, side TEXT NOT NULL, notional REAL NOT NULL, quantity REAL NOT NULL,
            price REAL NOT NULL, cost REAL NOT NULL, order_id TEXT
        );
        CREATE INDEX trades_session_stamp ON trades(session_id, stamp);
        CREATE TABLE funding_payments (
            session_id TEXT NOT NULL, stamp TEXT NOT NULL, symbol TEXT NOT NULL,
            carried REAL, amount REAL, known INTEGER,
            PRIMARY KEY (session_id, stamp, symbol)
        );
        CREATE TABLE trend_days (
            session_id TEXT NOT NULL, day TEXT NOT NULL, net REAL, gross REAL, turnover REAL,
            PRIMARY KEY (session_id, day)
        );
        CREATE TABLE trend_positions (
            session_id TEXT NOT NULL, day TEXT NOT NULL, symbol TEXT NOT NULL, weight REAL,
            member INTEGER,
            PRIMARY KEY (session_id, day, symbol)
        );
        CREATE TABLE equity_daily (
            session_id TEXT NOT NULL, day TEXT NOT NULL,
            sleeve_a REAL, sleeve_b REAL, product REAL, cumulative REAL, peak REAL, drawdown REAL,
            equity REAL, a_hours INTEGER, a_funding_complete_hours INTEGER, b_available INTEGER,
            final INTEGER NOT NULL,
            PRIMARY KEY (session_id, day)
        );
        CREATE TABLE events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, at TEXT NOT NULL, level TEXT NOT NULL, kind TEXT NOT NULL,
            message TEXT NOT NULL, data_json TEXT
        );
        CREATE INDEX events_session_at ON events(session_id, at);
        CREATE TABLE data_quality (
            check_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, checked_at TEXT NOT NULL, dataset TEXT NOT NULL, status TEXT NOT NULL,
            symbols INTEGER, last_timestamp TEXT, expected_timestamp TEXT, lag_seconds REAL,
            missing INTEGER, details_json TEXT
        );
        CREATE INDEX dq_dataset_at ON data_quality(dataset, checked_at);
        CREATE TABLE allocations (
            session_id TEXT NOT NULL,
            effective_day TEXT NOT NULL,
            w_a REAL NOT NULL,
            w_b REAL NOT NULL,
            set_at TEXT NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (session_id, effective_day)
        );
        """,
    ),
]

SCHEMA_VERSION = MIGRATIONS[-1][0]


@overload
def iso(value: None) -> None: ...
@overload
def iso(value: pd.Timestamp | NaTType | str) -> str: ...
def iso(value: pd.Timestamp | NaTType | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    stamp = value if isinstance(value, NaTType) else pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").isoformat().replace("+00:00", "Z")


def dumps(value: object) -> str:
    return json.dumps(value, default=str, allow_nan=False, separators=(",", ":"))


class Database:
    def __init__(self, path: Path | str, readonly: bool = False) -> None:
        self.path = Path(path)
        self.readonly = readonly
        self._local = threading.local()
        self.write_lock = threading.RLock()
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self.readonly:
                uri = f"{self.path.resolve().as_uri()}?mode=ro"  # escapes # and % in the path
                conn = sqlite3.connect(uri, uri=True, timeout=30, check_same_thread=False)
            else:
                conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def migrate(self) -> list[int]:
        conn = self.connect()
        with self.write_lock:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT, applied_at TEXT)"
            )
            done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
            applied = []
            for version, name, sql in MIGRATIONS:
                if version in done:
                    continue
                with conn:
                    for statement in [s.strip() for s in sql.split(";") if s.strip()]:
                        conn.execute(statement)
                    conn.execute(
                        "INSERT INTO schema_migrations VALUES (?, ?, ?)",
                        (version, name, iso(pd.Timestamp.now(tz="UTC"))),
                    )
                applied.append(version)
            unknown = done - {v for v, _, _ in MIGRATIONS}
            if unknown:
                raise RuntimeError(
                    f"Database schema {sorted(unknown)} is newer than this application"
                )
            return applied

    def version(self) -> int:
        try:
            row = self.connect().execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        except sqlite3.OperationalError:
            return 0
        return row[0] or 0

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection]:
        conn = self.connect()
        with self.write_lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def query(self, sql: str, params: Sequence[object] = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.connect().execute(sql, params).fetchall()]

    def one(self, sql: str, params: Sequence[object] = ()) -> dict[str, Any] | None:
        row = self.connect().execute(sql, params).fetchone()
        return dict(row) if row else None

    def count(self, sql: str, params: Sequence[object] = ()) -> int:
        """Value of a `SELECT COUNT(...)` query, which always returns exactly one row."""
        return int(self.connect().execute(sql, params).fetchone()[0])

    def frame(self, sql: str, params: Sequence[object] = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.connect(), params=list(params))


def insert_many(
    conn: sqlite3.Connection, table: str, rows: list[dict[str, Any]], replace: bool = False
) -> int:
    if not rows:
        return 0
    columns = list(rows[0])
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    sql = f"{verb} INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
    conn.executemany(sql, [tuple(r[c] for c in columns) for r in rows])
    return len(rows)
