"""Decision Orchestrator: session lifecycle and the hourly decision cycle.

Clock and stamps (all UTC):

  row / stamp u      open time of hourly candle u; the candle closes at u + 1h - 1 ms
  cycle for u        runs at u + 1h + grace, once the candle has closed and the data is fetched
    1. book row u    fills at close[u] towards target(u) = mean of origins u-13 .. u-2 (all
                     finalized before close[u]); funding for settlements in (C_{u-1}, C_u]
    2. scores u      features from data with open_time <= u, TCN scores of origin u
    3. decision u-1  origin u-1 is finalized now that the perp closes of u-1 and u are known:
                     72 h persistence, magnitude-sized TCN quintiles, weekly momentum, 50/50 blend
                     (first used by book row u + 1)
    4. pending u+1   orders for row u + 1 at the last mark (filled at the next cycle)
    5. day close     at u = 23:00: TREND through day floor(u), product equity, risk halt

Identifiers are deterministic: decision/cycle id = "<session>:<stamp>", order id =
"<session>:<row>:<symbol>". A cycle already completed is skipped (idempotent), and one cycle is
one SQLite transaction.

States: INITIALIZING -> WARMING_UP -> READY -> RUNNING (<-> DEGRADED) ; PAUSED (risk halt or
operator) ; ERROR (incompatible package, integrity failure, repeated cycle failure).
"""

import json
import logging
import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from paper_trading import shared_code
from paper_trading.market.reader import MarketReader
from paper_trading.model.package import build_model, load_package
from paper_trading.storage.db import Database, dumps, insert_many, iso
from paper_trading.strategy import allocation
from paper_trading.strategy.book import EPSILON, PaperBook
from paper_trading.strategy.config import verify_strategy
from paper_trading.strategy.features import FeaturePipeline
from paper_trading.strategy.prediction import SCORE, PredictionEngine
from paper_trading.strategy.signals import PortfolioEngine, SignalEngine, StampDecision
from paper_trading.strategy.trend import TrendEngine
from quant.features import feature_span
from quant.signals.persistence import WINDOW_HOURS

log = logging.getLogger(__name__)
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
CHAIN_WARMUP_HOURS = WINDOW_HOURS + 1  # anchor = start - 73 h: origin `start` has 72 h of scores

STATES = ("INITIALIZING", "WARMING_UP", "READY", "RUNNING", "DEGRADED", "PAUSED", "ERROR")


class DataNotReady(RuntimeError):
    """Required data for a cycle is not available yet (retry until the deadline)."""


@dataclass
class SessionInfo:
    session_id: str
    start: pd.Timestamp
    anchor: pd.Timestamp
    trend_start: pd.Timestamp
    initial_capital: float


def floor_hour(ts):
    return pd.Timestamp(ts).tz_convert("UTC").floor("h")


class Orchestrator:
    def __init__(self, settings, clock, market, acquisition=None, db=None, score_override=None,
                 block_features=False):
        self.settings = settings
        self.clock = clock
        self.market = market
        self.acquisition = acquisition
        self.db = db or Database(settings.db_path)
        self.score_override = score_override  # replay/parity only: archived scores instead of the model
        self.block_features = block_features  # replay only: precompute features per UTC day
        self.lock = threading.RLock()
        self.state = "INITIALIZING"
        self.reason = None
        self.session = None
        self._feature_block = {}
        self._consecutive_failures = 0

    # ================================================================== start-up
    def initialise(self):
        """Verify the code and the model package, open the database, resume or create a session."""
        self.db.migrate()
        self.code_report = shared_code.report()
        self.package = load_package(self.settings.model_package)
        self.strategy = verify_strategy(self.package.strategy)
        self.model = build_model(self.package, self.settings.device, self.settings.torch_threads)
        self.pipeline = FeaturePipeline(self.market, self.package.manifest)
        self.prediction = PredictionEngine(self.model, self.package.manifest)
        self.reader = MarketReader(self.market)
        self.trend = TrendEngine(self.strategy.trend_history_start)
        existing = self.db.one("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 1") if not self.settings.session_id else \
            self.db.one("SELECT * FROM sessions WHERE session_id = ?", (self.settings.session_id,))
        if existing:
            self._check_identity(existing)
            self.session = self._session_info(existing)
            self._restore()
        else:
            self.session = self._create_session()
            self.signals = SignalEngine(self.session.anchor, self.session.start)
            self.portfolio = PortfolioEngine(self.session.anchor)
            self.book = PaperBook()
        with self.db.transaction() as conn:  # sessions created before the allocation table get the package split
            allocation.ensure_default(conn, self.session.session_id, self.session.start, (self.strategy.w_a, self.strategy.w_b),
                                      self.clock.now())
        return self.session

    def _check_identity(self, row):
        identity = self.package.identity
        mismatch = {
            k: (row[k], identity[k]) for k in ("model_id", "model_version", "checkpoint_sha256", "manifest_sha256")
            if row[k] != identity[k]
        }
        if mismatch:
            raise RuntimeError(
                f"Session {row['session_id']} was started with a different model package: {mismatch}. "
                "Start a new session (new var dir or PT_SESSION_ID) to use another model."
            )

    def _session_info(self, row):
        return SessionInfo(row["session_id"], pd.Timestamp(row["start_hour"]), pd.Timestamp(row["chain_anchor"]),
                           pd.Timestamp(row["trend_start"]), float(row["initial_capital"]))

    def _create_session(self):
        now = self.clock.now()
        if self.settings.session_start == "next_hour":
            start = floor_hour(now) + HOUR
        else:
            start = pd.Timestamp(self.settings.session_start)
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            if start != start.floor("h"):
                raise ValueError("session_start must be on the hour")
        anchor = start - CHAIN_WARMUP_HOURS * HOUR
        trend_start = start.ceil("D")
        session_id = self.settings.session_id or f"S{start:%Y%m%dT%H}Z-{self.package.manifest.model_id[:24]}"
        identity = self.package.identity
        config = {
            "settings": json.loads(self.settings.model_dump_json()),
            "strategy": self.package.strategy,
            "shared_code": self.code_report,
            "score_override": self.score_override is not None,
            "block_features": self.block_features,
        }
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (session_id, iso(now), self.settings.mode, iso(start), iso(anchor), iso(trend_start),
                 float(self.settings.initial_capital), identity["model_id"], identity["model_version"],
                 identity["checkpoint_sha256"], identity["manifest_sha256"], self.package.strategy["strategy_id"],
                 dumps(config)),
            )
            conn.execute(
                "INSERT INTO app_state (session_id, state, reason, updated_at) VALUES (?,?,?,?)",
                (session_id, "INITIALIZING", "session created", iso(now)),
            )
        self._event("INFO", "SESSION_CREATED", f"Session {session_id} starts at {start}", session_id=session_id,
                    data={"start": iso(start), "chain_anchor": iso(anchor), "trend_start": iso(trend_start)})
        return SessionInfo(session_id, start, anchor, trend_start, float(self.settings.initial_capital))

    def _restore(self):
        """Rebuild the in-memory engines from persisted rows (same arithmetic, same order)."""
        sid = self.session.session_id
        self.signals = SignalEngine(self.session.anchor, self.session.start)
        scores = self.db.frame(
            "SELECT stamp, symbol, score, return_168h_rank FROM predictions WHERE session_id = ? ORDER BY stamp, symbol",
            (sid,),
        )
        for stamp, part in scores.groupby("stamp", sort=True):
            self.signals.add_scores(pd.Timestamp(stamp), part[["symbol", SCORE, "return_168h_rank"]])
        self.portfolio = PortfolioEngine(self.session.anchor)
        blended = self.db.frame(
            "SELECT stamp, symbol, weight FROM signals WHERE session_id = ? AND weight IS NOT NULL AND weight != 0"
            " AND COALESCE(applied, 1) = 1 ORDER BY stamp, symbol",
            (sid,),
        )
        for stamp, part in blended.groupby("stamp", sort=True):
            self.portfolio.add(pd.Timestamp(stamp), pd.Series(part.weight.to_numpy(dtype=float), index=part.symbol.to_numpy()))
        state = self.db.one("SELECT state_json FROM book_state WHERE session_id = ?", (sid,))
        self.book = PaperBook.from_state(json.loads(state["state_json"])) if state else PaperBook()
        app = self.db.one("SELECT * FROM app_state WHERE session_id = ?", (sid,))
        if app and app["halted"]:
            self.set_state("PAUSED", "risk halt active (restored)")
        self._event("INFO", "SESSION_RESTORED", f"Restored {len(scores)} predictions, book at {self.book.last_stamp}")

    # ================================================================== state + events
    def set_state(self, state, reason=None):
        assert state in STATES
        with self.lock:
            changed = state != self.state
            self.state, self.reason = state, reason
        if self.session is None:
            return
        now = iso(self.clock.now())
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE app_state SET state = ?, reason = ?, updated_at = ?, heartbeat_at = ? WHERE session_id = ?",
                (state, reason, now, now, self.session.session_id),
            )
        if changed:
            self._event("WARNING" if state in ("DEGRADED", "PAUSED") else ("ERROR" if state == "ERROR" else "INFO"),
                        "STATE", f"{state}: {reason or ''}")

    def _event(self, level, kind, message, data=None, session_id=None, conn=None):
        sid = session_id or (self.session.session_id if self.session else None)
        row = (sid, iso(self.clock.now()), level, kind, message, None if data is None else dumps(data))
        sql = "INSERT INTO events (session_id, at, level, kind, message, data_json) VALUES (?,?,?,?,?,?)"
        if conn is not None:
            conn.execute(sql, row)
        else:
            with self.db.transaction() as c:
                c.execute(sql, row)
        getattr(log, level.lower() if level != "WARNING" else "warning", log.info)("%s %s", kind, message)

    def heartbeat(self, next_cycle_at=None):
        if self.session is None:
            return
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE app_state SET heartbeat_at = ?, next_cycle_at = COALESCE(?, next_cycle_at) WHERE session_id = ?",
                (iso(self.clock.now()), iso(next_cycle_at), self.session.session_id),
            )

    # ================================================================== data
    def ensure_data(self, stamp, require=True):
        """Fetch what cycle `stamp` needs (live mode). Returns data-quality reports."""
        if self.acquisition is None:
            return []
        end = stamp + HOUR
        reports = []
        acq = self.acquisition
        day = end.floor("D")
        reports.append(acq.sync_klines("spot_1d", sorted(self._daily_symbols()), day))
        members = self.pipeline.membership(stamp.floor("D"))
        span = feature_span((stamp,))
        spot_symbols = sorted(members.loc[members.date >= span.start.floor("D"), "symbol"].unique())
        floor = span.start
        reports.append(acq.sync_klines("spot_1h", spot_symbols, end, floor=floor))
        perp_listed = acq.exchange_symbols("perp")
        today = set(members.loc[members.date == stamp.floor("D"), "symbol"])
        perp_symbols = sorted((today & perp_listed) | set(self._held_symbols()))
        reports.append(acq.sync_klines("perp_1h", perp_symbols, end, floor=self.session.start - 3 * DAY))
        reports.append(acq.sync_funding(sorted(set(self._held_symbols()) | set(self._target_symbols())), self.clock.now(),
                                        floor=self.session.start - 30 * DAY))
        reports.append(acq.sync_metrics(pd.Timestamp(self.settings.archives.complete_until).floor("D"),
                                        (stamp - DAY).floor("D")))
        self._store_quality(reports)
        if require:
            spot = reports[1]
            if spot.complete < self.package.manifest.preprocessing.min_cross_section:
                raise DataNotReady(f"spot 1h complete for {spot.complete}/{spot.symbols} symbols")
            perp = reports[2]
            if perp.symbols and perp.complete < perp.symbols * 0.8:
                raise DataNotReady(f"perp 1h complete for {perp.complete}/{perp.symbols} symbols")
        return reports

    def _daily_symbols(self):
        names = set()
        for d in self.settings.archives.spot_1d:
            names |= {p.stem for p in __import__("pathlib").Path(d).glob("*USDT.parquet")}
        listed = self.acquisition.exchange_symbols("spot")
        # Only pairs still trading can return bars; delisted ones simply stop, as in the archive.
        return (names | listed) & listed

    def _held_symbols(self):
        return [s for s, q in zip(self.book.symbols, self.book.quantity) if abs(q) > 0]

    def _target_symbols(self):
        return list(self.portfolio.columns)

    def _store_quality(self, reports):
        now = iso(self.clock.now())
        rows = [
            dict(session_id=self.session.session_id, checked_at=now, dataset=r.dataset, status=r.status,
                 symbols=r.symbols, last_timestamp=r.last_timestamp, expected_timestamp=r.expected_last,
                 lag_seconds=r.lag_seconds, missing=len(r.missing),
                 details_json=dumps({"missing": r.missing[:50], "errors": r.errors[:20], "added_rows": r.added_rows,
                                     "conflicts": r.conflicts, "complete": r.complete, "seconds": r.seconds}))
            for r in reports
        ]
        with self.db.transaction() as conn:
            insert_many(conn, "data_quality", rows)

    # ================================================================== features + scores
    def scores_for(self, hours):
        """Scored origins per hour for decision hours `hours` (model, or archived scores in parity mode)."""
        hours = pd.DatetimeIndex(hours)
        if self.score_override is not None:
            frame = self.score_override
            part = frame.loc[frame.index.isin(hours)].reset_index()
            part = part.rename(columns={"index": "timestamp"})
            return part, None
        batch = self._features(hours)
        scored = self.prediction.score(batch)
        return scored, batch

    def _features(self, hours):
        if not self.block_features or len(hours) != 1:
            return self.pipeline.build(hours)
        day = hours[0].floor("D")
        if day not in self._feature_block:
            block = pd.date_range(day, day + DAY, freq="h", inclusive="left", tz="UTC")
            block = block[block >= self.session.anchor]
            self._feature_block = {day: self.pipeline.build(block)}
        batch = self._feature_block[day]
        keep = batch.origins.timestamp.isin(hours).to_numpy()
        ready = batch.origins.ready.to_numpy()
        x = batch.x[keep[ready]]
        origins = batch.origins.loc[keep].reset_index(drop=True)
        ranks = batch.ranks.loc[batch.ranks.timestamp.isin(hours)]
        return type(batch)(hours, origins, x, ranks, dict(batch.stats, block=str(day.date())))

    # ================================================================== warm-up
    def warm_up(self):
        """Score the 73 hours before the session start from real history (persistence warm-up)."""
        start, anchor = self.session.start, self.session.anchor
        have = self.db.one("SELECT COUNT(DISTINCT stamp) AS n FROM predictions WHERE session_id = ? AND stamp < ?",
                           (self.session.session_id, iso(start)))["n"]
        if have >= CHAIN_WARMUP_HOURS or self.book.last_stamp is not None:
            return
        self.set_state("WARMING_UP", f"scoring {CHAIN_WARMUP_HOURS} h of history from {anchor}")
        hours = pd.date_range(anchor, start, freq="h", inclusive="left", tz="UTC")
        if self.acquisition is not None:
            self.ensure_data(hours[-1], require=True)
        days = sorted(set(hours.floor("D")))
        for day in days:
            block = hours[hours.floor("D") == day]
            t0 = time.monotonic()
            scored, batch = self.scores_for(block)
            with self.db.transaction() as conn:
                for stamp in block:
                    part = scored.loc[pd.DatetimeIndex(scored.timestamp) == stamp] if len(scored) else scored
                    self._record_scores(conn, stamp, part, batch, origin="WARMUP")
                conn.execute(
                    "INSERT OR IGNORE INTO cycles (cycle_id, session_id, stamp, kind, status, started_at, finished_at, n_ready, n_scored, details_json)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (f"{self.session.session_id}:{iso(day)}:WARMUP", self.session.session_id, iso(block[0]), "WARMUP",
                     "COMPLETED", iso(self.clock.now()), iso(self.clock.now()),
                     None if batch is None else int(batch.origins.ready.sum()), int(len(scored)),
                     dumps({"hours": [iso(h) for h in block], "seconds": round(time.monotonic() - t0, 2)})),
                )
        self._event("INFO", "WARMUP_DONE", f"Warm-up scored {len(hours)} hours from {anchor}")
        self.set_state("READY", "warm-up complete; first decision at the first cycle")

    def _record_scores(self, conn, stamp, scored, batch, origin):
        sid = self.session.session_id
        if batch is not None:
            o = batch.origins.loc[batch.origins.timestamp == stamp]
            insert_many(conn, "origins", [
                dict(session_id=sid, stamp=iso(stamp), symbol=r.symbol, reason=r.reason, ready=int(r.ready))
                for r in o.itertuples()
            ], replace=True)
        usable = scored.dropna(subset=["return_168h_rank"]) if len(scored) else scored
        if len(usable):
            frame = usable[["symbol", SCORE, "return_168h_rank"]].reset_index(drop=True)
            self.signals.add_scores(stamp, frame)
            rank_pct = frame[SCORE].rank(pct=True, method="average").to_numpy()
            insert_many(conn, "predictions", [
                dict(session_id=sid, stamp=iso(stamp), symbol=r.symbol, score=float(getattr(r, SCORE)),
                     return_168h_rank=float(r.return_168h_rank), rank_pct=float(pct), origin=origin)
                for r, pct in zip(frame.itertuples(), rank_pct, strict=True)
            ], replace=True)

    # ================================================================== the hourly cycle
    def next_stamp(self):
        if self.book.last_stamp is None:
            return self.session.start
        return self.book.last_stamp + HOUR

    def due_at(self, stamp):
        return stamp + HOUR + pd.Timedelta(seconds=self.settings.cycle_grace_seconds)

    def deadline(self, stamp):
        return stamp + HOUR + pd.Timedelta(minutes=self.settings.execution_deadline_minutes)

    def run_cycle(self, stamp, kind="LIVE", data_reports=None):
        """Book row `stamp`, scores `stamp`, decision `stamp - 1h`, pending orders for `stamp + 1h`; one transaction.

        The engines advance in memory before the transaction commits. If anything fails, the
        transaction is rolled back and the engines are rebuilt from the database, so memory and
        SQLite never diverge and the same cycle can be retried.
        """
        try:
            return self._run_cycle(stamp, kind, data_reports)
        except Exception:
            if self.session is not None:
                self._restore()
            raise

    def _run_cycle(self, stamp, kind, data_reports):
        stamp = floor_hour(stamp)
        sid = self.session.session_id
        cycle_id = f"{sid}:{iso(stamp)}"
        done = self.db.one("SELECT status FROM cycles WHERE cycle_id = ?", (cycle_id,))
        if done and done["status"] == "COMPLETED":
            return {"cycle_id": cycle_id, "status": "ALREADY_COMPLETED"}
        if stamp != self.next_stamp():
            raise RuntimeError(f"Cycle {stamp} out of order; next is {self.next_stamp()}")
        started = self.clock.now()
        timings = {}
        t0 = time.monotonic()

        # ---- 1. book row `stamp`
        desired = self.portfolio.target_row(stamp)
        symbols = sorted(set(self.book.symbols) | set(desired.index))
        prices = self.reader.perp_closes(symbols, [stamp]).iloc[0] if symbols else pd.Series(dtype=float)
        events = self.reader.funding_events(symbols, self.clock.now())
        # CATCH_UP: the data arrived after the execution deadline; the book is marked, nothing is traded.
        step = self.book.step(stamp, desired, prices, events, trade=kind != "CATCH_UP")
        timings["book"] = round(time.monotonic() - t0, 3)

        # ---- 2. scores `stamp`
        t1 = time.monotonic()
        scored, batch = self.scores_for(pd.DatetimeIndex([stamp]))
        timings["features_and_scores"] = round(time.monotonic() - t1, 3)
        t2 = time.monotonic()
        origin = stamp - HOUR
        with self.db.transaction() as conn:
            self._record_scores(conn, stamp, scored, batch, origin="PROSPECTIVE" if kind == "LIVE" else kind)
            # ---- 3. decision `stamp - 1h`, finalized with the perp closes of origin and origin + 1h
            if origin >= self.session.start:
                names = list(self.signals.scores.frame().columns)
                decision = self.signals.decide(origin, self.reader.perp_closes(names, [origin, stamp]))
            else:
                decision = StampDecision(origin, None, pd.Series(dtype=float), "BEFORE_SESSION")
            applied = self.state != "PAUSED" and origin >= self.session.start  # risk halt: recorded, not traded
            # a pre-session origin is not applied either, but it is not a halt
            reason = decision.reason if applied or origin < self.session.start else "PAUSED"
            if applied:
                self.portfolio.add(origin, decision.weights)
            self._record_decision(conn, origin, decision, applied)
            self._record_book(conn, stamp, step, kind, started)
            pending = self._record_pending(conn, stamp + HOUR, step)
            day_summary = None
            if (stamp + HOUR).floor("D") == stamp + HOUR:
                day_summary = self._close_day(conn, stamp.floor("D"))
            timings["decision_and_persist"] = round(time.monotonic() - t2, 3)
            n_universe = None if batch is None else int(len(batch.origins))
            details = {"timings": timings, "decision_stamp": iso(origin), "decision_reason": decision.reason,
                       "prices_missing": int((~step.tradable).sum()), "forced_exits": int(step.row["forced_exits"]),
                       "funding_complete": bool(step.row["funding_complete"]), "pending_orders": pending,
                       "day": day_summary, "feature_stats": None if batch is None else _jsonable(batch.stats),
                       "data": [r.as_dict() for r in data_reports or []]}
            conn.execute(
                "INSERT OR REPLACE INTO cycles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (cycle_id, sid, iso(stamp), kind, "COMPLETED", iso(self.due_at(stamp)), iso(started),
                 iso(self.clock.now()), iso(stamp + HOUR), n_universe,
                 None if batch is None else int(batch.origins.ready.sum()), int(len(scored)),
                 int((decision.weights != 0).sum()),
                 int(step.row["filled_orders"] + step.row["blocked_orders"]),
                 reason, None, dumps(details)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO book_state VALUES (?,?,?)", (sid, iso(stamp), dumps(self.book.state())),
            )
            conn.execute(
                "UPDATE app_state SET last_cycle_id = ?, last_stamp = ?, heartbeat_at = ?, next_cycle_at = ? WHERE session_id = ?",
                (cycle_id, iso(stamp), iso(self.clock.now()), iso(self.due_at(stamp + HOUR)), sid),
            )
        self._consecutive_failures = 0
        if day_summary and day_summary["halted"] and self.state != "PAUSED":
            self.set_state("PAUSED", "risk halt: product drawdown below the approved level; no new decisions")
        return {"cycle_id": cycle_id, "status": "COMPLETED", "kind": kind, "reason": decision.reason, "timings": timings}

    # ---------------------------------------------------------------- persistence helpers
    def _record_decision(self, conn, origin, decision, applied):
        sid = self.session.session_id
        if decision.rows is None or not len(decision.rows):
            return
        rows = []
        for symbol, r in decision.rows.iterrows():
            rows.append(dict(
                session_id=sid, stamp=iso(origin), symbol=symbol, persistent_rank=_num(r.persistent_rank),
                strength=_num(r.strength), eligible=int(bool(r.eligible)), selection=_num(r.selection),
                tcn_weight=_num(r.tcn_weight), momentum_weight=_num(r.momentum_weight),
                weight=_num(r.weight), applied=int(applied),
            ))
        insert_many(conn, "signals", rows, replace=True)

    def _record_book(self, conn, stamp, step, kind, started):
        sid = self.session.session_id
        row = dict(step.row)
        ledger = dict(session_id=sid, stamp=iso(stamp), **{
            k: (None if isinstance(v, float) and not np.isfinite(v) else (int(v) if isinstance(v, (bool, np.bool_)) else v))
            for k, v in row.items() if k != "timestamp"
        })
        ledger["prices_missing"] = int((~step.tradable).sum())
        insert_many(conn, "ledger", [ledger], replace=True)
        capital = self.session.initial_capital * self.weights_on(conn, stamp)[0]
        positions = []
        for j, symbol in enumerate(step.symbols):
            if abs(step.post[j]) > EPSILON or abs(step.desired[j]) > EPSILON:
                positions.append(dict(session_id=sid, stamp=iso(stamp), symbol=symbol, quantity=float(step.quantity[j]),
                                      mark=_num(step.mark[j]), notional=float(step.post[j]), desired=float(step.desired[j]),
                                      tradable=int(step.tradable[j])))
        insert_many(conn, "positions", positions, replace=True)
        orders, trades, funding = [], [], []
        executed = iso(stamp + HOUR - pd.Timedelta(milliseconds=1))
        cost_rate = self.book.cost_one_way
        for j, symbol in enumerate(step.symbols):
            forced = step.forced[j]
            if abs(forced) > EPSILON:  # held name without a price: exited at its last mark
                order_id = f"{sid}:{iso(stamp)}:{symbol}:FORCED_EXIT"
                orders.append(dict(order_id=order_id, session_id=sid, created_at=iso(started), row_stamp=iso(stamp),
                                   symbol=symbol, side="BUY" if forced > 0 else "SELL", target_weight=0.0,
                                   requested_notional=float(forced * capital), filled_notional=float(forced * capital),
                                   fill_price=_num(step.mark[j]), alpha=None, cost=float(-cost_rate * abs(forced) * capital),
                                   status="FORCED_EXIT", updated_at=iso(self.clock.now())))
                trades.append(dict(trade_id=f"T:{order_id}", session_id=sid, stamp=iso(stamp), executed_at=executed,
                                   symbol=symbol, side="BUY" if forced > 0 else "SELL", notional=float(forced * capital),
                                   quantity=float(forced * capital / step.mark[j]), price=float(step.mark[j]),
                                   cost=float(-cost_rate * abs(forced) * capital), order_id=order_id))
            gap = step.desired[j] - (step.pre[j] if step.tradable[j] else 0.0)
            fill = step.fills[j]
            if abs(gap) <= EPSILON and abs(step.blocked[j]) <= EPSILON:
                continue
            if not step.tradable[j]:
                status = "BLOCKED"
            elif abs(step.blocked[j]) > EPSILON:
                status = "MISSED"
            elif abs(fill - gap) <= 1e-12 * max(1.0, abs(gap)):
                status = "FILLED"
            else:
                status = "PARTIAL"
            order_id = f"{sid}:{iso(stamp)}:{symbol}"
            orders.append(dict(order_id=order_id, session_id=sid, created_at=iso(started), row_stamp=iso(stamp), symbol=symbol,
                               side="BUY" if gap > 0 else "SELL", target_weight=float(step.desired[j]),
                               requested_notional=float(gap * capital), filled_notional=float(fill * capital),
                               fill_price=_num(step.mark[j]) if step.tradable[j] else None, alpha=float(step.row["alpha"]),
                               cost=float(-cost_rate * abs(fill) * capital), status=status, updated_at=iso(self.clock.now())))
            if abs(fill) > EPSILON and step.tradable[j]:
                trades.append(dict(trade_id=f"T:{order_id}", session_id=sid, stamp=iso(stamp), executed_at=executed, symbol=symbol,
                                   side="BUY" if fill > 0 else "SELL", notional=float(fill * capital),
                                   quantity=float(fill * capital / step.mark[j]), price=float(step.mark[j]),
                                   cost=float(-cost_rate * abs(fill) * capital), order_id=order_id))
        for j, symbol in enumerate(step.symbols):
            if abs(step.carried[j]) > EPSILON:
                funding.append(dict(session_id=sid, stamp=iso(stamp), symbol=symbol, carried=float(step.carried[j]),
                                    amount=float(step.funding_by_symbol[j]), known=int(step.funding_known[j])))
        # orders left PENDING for this row by the previous cycle but not traded now
        conn.execute("DELETE FROM orders WHERE session_id = ? AND row_stamp = ? AND status = 'PENDING'", (sid, iso(stamp)))
        insert_many(conn, "orders", orders, replace=True)
        insert_many(conn, "trades", trades, replace=True)
        insert_many(conn, "funding_payments", funding, replace=True)

    def _record_pending(self, conn, row, step):
        """Orders for the next book row at the current marks (known now; filled at close[row])."""
        sid = self.session.session_id
        desired = self.portfolio.target_row(row)
        capital = self.session.initial_capital * self.weights_on(conn, row)[0]
        symbols = list(dict.fromkeys(list(step.symbols) + list(desired.index)))
        post = dict(zip(step.symbols, step.post))
        rows = []
        for symbol in symbols:
            target = float(desired.get(symbol, 0.0))
            gap = target - float(post.get(symbol, 0.0))
            if abs(gap) <= EPSILON:
                continue
            rows.append(dict(order_id=f"{sid}:{iso(row)}:{symbol}", session_id=sid, created_at=iso(self.clock.now()),
                             row_stamp=iso(row), symbol=symbol, side="BUY" if gap > 0 else "SELL", target_weight=target,
                             requested_notional=gap * capital, filled_notional=None, fill_price=None, alpha=None, cost=None,
                             status="PENDING", updated_at=iso(self.clock.now())))
        insert_many(conn, "orders", rows, replace=True)
        insert_many(conn, "targets", [
            dict(session_id=sid, stamp=iso(row), symbol=s, weight=float(w)) for s, w in desired.items() if abs(w) > EPSILON
        ], replace=True)
        return len(rows)

    def weights_on(self, conn, when):
        """(w_A, w_B) in force on the UTC day of `when` (strategy/allocation.py)."""
        rows = allocation.history(conn, self.session.session_id)
        return allocation.in_force(rows, when, (self.strategy.w_a, self.strategy.w_b))

    def _close_day(self, conn, day):
        """After the last hourly row of `day`: TREND through `day`, product equity, halt check."""
        sid = self.session.session_id
        b_net = None
        if day >= self.session.trend_start:
            daily = self.pipeline.daily(day + DAY)
            result = self.trend.run(daily, self.session.trend_start, day + DAY)
            frame = result.daily
            insert_many(conn, "trend_days", [
                dict(session_id=sid, day=iso(d), net=float(r.net), gross=float(r.gross), turnover=float(r.turnover))
                for d, r in frame.iterrows()
            ], replace=True)
            symbols = set(result.weights) | set(result.members)
            insert_many(conn, "trend_positions", [
                dict(session_id=sid, day=iso(day), symbol=s, weight=float(result.weights.get(s, 0.0)), member=int(bool(result.members.get(s))))
                for s in sorted(symbols)
            ], replace=True)
            b_net = float(frame.net.iloc[-1]) if len(frame) else None
        ledger = pd.DataFrame(conn.execute(
            "SELECT stamp, net_return, funding_complete FROM ledger WHERE session_id = ? AND stamp >= ? AND stamp < ?",
            (sid, iso(day), iso(day + DAY))).fetchall(), columns=["stamp", "net_return", "funding_complete"])
        a = float(ledger.net_return.astype(float).sum()) if len(ledger) else 0.0
        b = 0.0 if b_net is None else b_net
        w_a, w_b = self.weights_on(conn, day)
        product = w_a * a + w_b * b
        previous = conn.execute(
            "SELECT cumulative, peak FROM equity_daily WHERE session_id = ? AND day < ? ORDER BY day DESC LIMIT 1",
            (sid, iso(day))).fetchone()
        cumulative = (previous[0] if previous else 0.0) + product
        peak = max(previous[1] if previous else 0.0, cumulative)
        drawdown = cumulative - peak
        equity = self.session.initial_capital * (1.0 + cumulative)
        conn.execute(
            "INSERT OR REPLACE INTO equity_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, iso(day), a, b, product, cumulative, peak, drawdown, equity, int(len(ledger)),
             int(ledger.funding_complete.astype(int).sum()) if len(ledger) else 0, int(b_net is not None), 1),
        )
        mdd = conn.execute("SELECT MIN(drawdown) FROM equity_daily WHERE session_id = ?", (sid,)).fetchone()[0]
        halted = mdd is not None and mdd < self.strategy.halt_level
        if halted:
            conn.execute("UPDATE app_state SET halted = 1 WHERE session_id = ?", (sid,))
            self._event("ERROR", "RISK_HALT", f"Product drawdown {mdd:.4f} below halt level {self.strategy.halt_level}",
                        conn=conn)
        return {"day": iso(day), "sleeve_a": a, "sleeve_b": b_net, "product": product, "cumulative": cumulative,
                "drawdown": drawdown, "halted": bool(halted)}


def _num(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _jsonable(stats):
    return json.loads(json.dumps(stats, default=str))
