"""Decision Orchestrator: session lifecycle and the hourly decision cycle.

Clock and stamps (all UTC):

  row / stamp u      open time of hourly candle u; the candle closes at u + 1h - 1 ms
  cycle for u        runs at u + 1h + grace, once the candle has closed and data is fetched
    1. book row u    fills at close[u] towards target(u) = mean of origins u-13 .. u-2 (all
                     finalized before close[u]); funding for settlements in (C_{u-1}, C_u]
    2. scores u      features from data with open_time <= u, TCN scores of origin u
    3. decision u-1  origin u-1 is finalized now that perp closes of u-1 and u are known:
                     72 h persistence, magnitude-sized TCN quintiles, weekly momentum, 50/50 blend
                     (first used by book row u + 1)
    4. pending u+1   orders for row u + 1 at the last mark (filled at the next cycle)
    5. day close     at u = 23:00: TREND through day floor(u), product equity, risk halt

One hourly cycle runs in a single SQLite transaction; any failure rolls back and rebuilds the
in-memory engines from SQLite so memory and storage never diverge.
"""

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import pandas as pd

from paper_trading import shared_code
from paper_trading.clock import Clock
from paper_trading.engine.orders import build_book_records, build_pending_records
from paper_trading.engine.persistence import SESSION_MODEL_FIELDS, SessionStore
from paper_trading.market.acquisition import DataAcquisition, DatasetReport
from paper_trading.market.reader import MarketReader
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.model.package import build_model, load_package
from paper_trading.settings import Settings
from paper_trading.states import AppState, CycleKind, EventKind, EventLevel
from paper_trading.storage.db import Database, iso
from paper_trading.strategy import allocation
from paper_trading.strategy.book import PaperBook
from paper_trading.strategy.config import verify_strategy
from paper_trading.strategy.features import FeatureBatch, FeaturePipeline
from paper_trading.strategy.prediction import SCORE, PredictionEngine
from paper_trading.strategy.signals import PortfolioEngine, SignalEngine, StampDecision
from paper_trading.strategy.trend import TrendEngine
from quant.features import feature_span
from quant.nat import not_nat
from quant.signals.persistence import WINDOW_HOURS

log = logging.getLogger(__name__)
HOUR = not_nat(pd.Timedelta(hours=1))
DAY = not_nat(pd.Timedelta(days=1))
CHAIN_WARMUP_HOURS = WINDOW_HOURS + 1  # anchor = start - 73 h: origin `start` has 72 h of scores

STATES: tuple[AppState, ...] = get_args(AppState.__value__)


class DataNotReady(RuntimeError):
    """Required data for a cycle is not available yet (retry until the deadline)."""


@dataclass
class SessionInfo:
    session_id: str
    start: pd.Timestamp
    anchor: pd.Timestamp
    trend_start: pd.Timestamp
    initial_capital: float


def floor_hour(ts: pd.Timestamp | str) -> pd.Timestamp:
    return not_nat(pd.Timestamp(ts)).tz_convert("UTC").floor("h")


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        clock: Clock,
        market: DirectoryMarketData,
        acquisition: DataAcquisition | None = None,
        db: Database | None = None,
        score_override: pd.DataFrame | None = None,
        block_features: bool = False,
    ) -> None:
        self.settings = settings
        self.clock = clock
        self.market = market
        self.acquisition = acquisition
        self.db = db or Database(settings.db_path)
        self.store = SessionStore(self.db)
        self.score_override = score_override  # replay/parity only: archived scores instead of model
        self.block_features = block_features  # replay only: precompute features per UTC day
        self.lock = threading.RLock()
        self.state: AppState = "INITIALIZING"
        self.reason = None
        self.session: SessionInfo | None = None
        self._feature_block = {}
        self._consecutive_failures = 0

    @property
    def current(self) -> SessionInfo:
        """The open session; available once `initialise()` has resumed or created it."""
        if self.session is None:
            raise RuntimeError("No session is open: call initialise() first")
        return self.session

    # ================================================================== start-up
    def initialise(self) -> SessionInfo:
        """Verify code and model package, open database, resume or create a session."""
        self.db.migrate()
        self.code_report = shared_code.report()
        self.package = load_package(self.settings.model_package)
        self.strategy = verify_strategy(self.package.strategy)
        self.model = build_model(self.package, self.settings.device, self.settings.torch_threads)
        self.pipeline = FeaturePipeline(self.market, self.package.manifest)
        self.prediction = PredictionEngine(self.model, self.package.manifest)
        self.reader = MarketReader(self.market)
        self.trend = TrendEngine(self.strategy.trend_history_start)

        existing = self.store.find_session(self.settings.session_id)
        if existing:
            self._check_identity(existing)
            session = self.session = self._session_info(existing)
            self._restore()
        else:
            session = self.session = self._create_session()
            self.signals = SignalEngine(session.anchor, session.start)
            self.portfolio = PortfolioEngine(session.anchor)
            self.book = PaperBook()
        with self.db.transaction() as conn:
            allocation.ensure_default(
                conn,
                session.session_id,
                session.start,
                (self.strategy.w_a, self.strategy.w_b),
                self.clock.now(),
            )
        return session

    def _check_identity(self, row: dict[str, Any]) -> None:
        identity = self.package.identity
        mismatch = {k: (row[k], identity[k]) for k in SESSION_MODEL_FIELDS if row[k] != identity[k]}
        if mismatch:
            raise RuntimeError(
                f"Session {row['session_id']} was started with a different model package: {mismatch}. "
                "Start a new session (new var dir or PT_SESSION_ID) to use another model."
            )

        config = json.loads(row["config_json"])
        if config.get("trend_version") != TrendEngine.VERSION:
            raise RuntimeError(
                f"Session {row['session_id']} uses incompatible TREND rules. "
                "Start a new session (new var dir or PT_SESSION_ID)."
            )
        for name, stored, current in (
            ("mode", row["mode"], self.settings.mode),
            ("strategy", config.get("strategy"), self.package.strategy),
        ):
            if stored != current:
                raise RuntimeError(
                    f"Session {row['session_id']} was started with a different {name}. "
                    "Start a new session (new var dir or PT_SESSION_ID)."
                )
        stored_code = config.get("shared_code", {})
        changed = [m for m, digest in self.code_report.items() if stored_code.get(m) != digest]
        if changed:  # not refused: the digest also changes with a comment
            self._event(
                "WARNING",
                "SESSION_RESTORED",
                f"Strategy code changed since the session started: {', '.join(changed)}",
                session_id=row["session_id"],
            )

    def _session_info(self, row: dict[str, Any]) -> SessionInfo:
        return SessionInfo(
            row["session_id"],
            not_nat(pd.Timestamp(row["start_hour"])),
            not_nat(pd.Timestamp(row["chain_anchor"])),
            not_nat(pd.Timestamp(row["trend_start"])),
            float(row["initial_capital"]),
        )

    def _create_session(self) -> SessionInfo:
        now = self.clock.now()
        if self.settings.session_start == "next_hour":
            start = floor_hour(now) + HOUR
        else:
            start = not_nat(pd.Timestamp(self.settings.session_start))
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            if start != start.floor("h"):
                raise ValueError("session_start must be on the hour")
        anchor = start - CHAIN_WARMUP_HOURS * HOUR
        trend_start = start.ceil("D")
        session_id = (
            self.settings.session_id or f"S{start:%Y%m%dT%H}Z-{self.package.manifest.model_id[:24]}"
        )
        config = {
            "settings": json.loads(self.settings.model_dump_json()),
            "strategy": self.package.strategy,
            "shared_code": self.code_report,
            "trend_version": TrendEngine.VERSION,
            "score_override": self.score_override is not None,
            "block_features": self.block_features,
        }
        with self.db.transaction() as conn:
            self.store.insert_session(
                conn,
                session_id=session_id,
                created_at=now,
                mode=self.settings.mode,
                start=start,
                anchor=anchor,
                trend_start=trend_start,
                initial_capital=self.settings.initial_capital,
                identity=self.package.identity,
                strategy_id=self.package.strategy["strategy_id"],
                config=config,
            )
        self._event(
            "INFO",
            "SESSION_CREATED",
            f"Session {session_id} starts at {start}",
            session_id=session_id,
            data={
                "start": iso(start),
                "chain_anchor": iso(anchor),
                "trend_start": iso(trend_start),
            },
        )
        return SessionInfo(
            session_id, start, anchor, trend_start, float(self.settings.initial_capital)
        )

    def _restore(self) -> None:
        """Rebuild in-memory engines from persisted SQLite rows (identical order and arithmetic)."""
        scores, blended, book_state, app_state = self.store.load_restoration(
            self.current.session_id
        )
        self.signals = SignalEngine(self.current.anchor, self.current.start)
        for stamp, part in scores.groupby("stamp", sort=True):
            self.signals.add_scores(
                not_nat(pd.Timestamp(str(stamp))), part[["symbol", SCORE, "return_168h_rank"]]
            )
        self.portfolio = PortfolioEngine(self.current.anchor)
        for stamp, part in blended.groupby("stamp", sort=True):
            self.portfolio.add(
                not_nat(pd.Timestamp(str(stamp))),
                pd.Series(part.weight.to_numpy(dtype=float), index=part.symbol.to_numpy()),
            )
        self.book = PaperBook.from_state(book_state) if book_state else PaperBook()
        if app_state and app_state["halted"]:
            self.set_state("PAUSED", "risk halt active (restored)")
        self._event(
            "INFO",
            "SESSION_RESTORED",
            f"Restored {len(scores)} predictions, book at {self.book.last_stamp}",
        )

    # ================================================================== state + events
    def set_state(self, state: AppState, reason: str | None = None) -> None:
        assert state in STATES
        with self.lock:
            changed = state != self.state
            self.state, self.reason = state, reason
        if self.session is None:
            return
        with self.db.transaction() as conn:
            self.store.update_state(conn, self.session.session_id, state, reason, self.clock.now())
        if changed:
            level = (
                "WARNING"
                if state in ("DEGRADED", "PAUSED")
                else ("ERROR" if state == "ERROR" else "INFO")
            )
            self._event(level, "STATE", f"{state}: {reason or ''}")

    def _event(
        self,
        level: EventLevel,
        kind: EventKind,
        message: str,
        data: dict[str, Any] | None = None,
        session_id: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        sid = session_id or (self.session.session_id if self.session else None)
        now = self.clock.now()
        if conn is not None:
            self.store.insert_event(conn, sid, now, level, kind, message, data)
        else:
            with self.db.transaction() as c:
                self.store.insert_event(c, sid, now, level, kind, message, data)
        getattr(log, level.lower() if level != "WARNING" else "warning", log.info)(
            "%s %s", kind, message
        )

    def heartbeat(self, next_cycle_at: pd.Timestamp | None = None) -> None:
        if self.session is None:
            return
        with self.db.transaction() as conn:
            self.store.update_heartbeat(
                conn, self.session.session_id, self.clock.now(), next_cycle_at
            )

    # ================================================================== data
    def ensure_data(
        self, stamp: pd.Timestamp, require: bool = True, *, start_stamp: pd.Timestamp | None = None
    ) -> list[DatasetReport]:
        """Fetch live market data required for cycle `stamp` and record data-quality reports."""
        if self.acquisition is None:
            return []
        end = stamp + HOUR
        acq = self.acquisition
        reports = [acq.sync_klines("spot_1d", sorted(self._daily_symbols(acq)), end.floor("D"))]
        if reports[0].added_rows:
            self.pipeline.reload_daily()
        members = self.pipeline.membership(stamp.floor("D"))
        span = feature_span((stamp,) if start_stamp is None else (start_stamp, stamp))
        # Sync all active USDT spot pairs so live cross-sectional volatility medians match the
        # full spot market panel used in backtesting and promoted members have full warmup.
        spot_symbols = sorted(acq.exchange_symbols("spot"))
        reports.append(acq.sync_klines("spot_1h", spot_symbols, end, floor=span.start))
        # At 00:00 the 23:00 decision and the open targets still need names that left the universe.
        candidates = set(members.loc[members.date >= (stamp - HOUR).floor("D"), "symbol"])
        targets = self.portfolio.target_row(stamp)
        candidates |= set(targets.index[targets != 0])
        perp_listed = acq.exchange_symbols("perp")
        perp_symbols = sorted((candidates & perp_listed) | set(self._held_symbols()))
        reports.append(
            acq.sync_klines("perp_1h", perp_symbols, end, floor=self.current.start - 3 * DAY)
        )
        reports.append(
            acq.sync_funding(
                sorted(set(self._held_symbols()) | set(self._target_symbols())),
                self.clock.now(),
                floor=self.current.start - 30 * DAY,
            )
        )
        reports.append(
            acq.sync_metrics(
                not_nat(pd.Timestamp(self.settings.archives.complete_until)).floor("D"),
                (stamp - DAY).floor("D"),
            )
        )
        with self.db.transaction() as conn:
            self.store.save_data_quality(conn, self.current.session_id, self.clock.now(), reports)
        daily, spot, perp = reports[:3]
        self._await_missing(stamp, acq, daily, spot, perp, require)
        if require:
            min_spot = max(
                self.package.manifest.preprocessing.min_cross_section,
                int(spot.symbols * 0.8),
            )
            if spot.complete < min_spot:
                raise DataNotReady(f"spot 1h complete for {spot.complete}/{spot.symbols} symbols")
            if perp.symbols and perp.complete < perp.symbols * 0.8:
                raise DataNotReady(f"perp 1h complete for {perp.complete}/{perp.symbols} symbols")
        return reports

    def _await_missing(
        self,
        stamp: pd.Timestamp,
        acq: DataAcquisition,
        daily: DatasetReport,
        spot: DatasetReport,
        perp: DatasetReport,
        require: bool,
    ) -> None:
        """Raise `DataNotReady` while a retry can still bring the candles this cycle needs.

        The strategy handles a candle the exchange does not have, as in the backtest. A failed
        request says nothing about the market, so it blocks the cycle even after the deadline.
        """
        for report in (daily, spot, perp):
            if len(report.failed) > report.symbols * 0.2:
                raise DataNotReady(
                    f"{report.dataset} requests failed for {len(report.failed)}/{report.symbols} symbols"
                )
        held = set(self._held_symbols()) & set(perp.missing)
        if held:  # a contract delisted since the list was cached has no candle to wait for
            held &= acq.exchange_symbols("perp", max_age=0 * HOUR)
        trend = set()
        if (stamp + HOUR).hour == 0:  # the day close books the return of these holdings
            day_before = stamp.floor("D") - DAY
            trend = self.store.trend_holdings(self.current.session_id, day_before)
            trend &= set(daily.missing)
        for report, names in ((perp, held), (daily, trend)):
            waiting = names if require else names & set(report.failed)
            if waiting:
                raise DataNotReady(
                    f"{report.dataset} candle missing for held {', '.join(sorted(waiting))}"
                )

    def _daily_symbols(self, acq: DataAcquisition) -> set[str]:
        names = set()
        for d in self.settings.archives.spot_1d:
            names |= {p.stem for p in Path(d).glob("*USDT.parquet")}
        listed = acq.exchange_symbols("spot")
        return (names | listed) & listed

    def _held_symbols(self) -> list[str]:
        return [s for s, q in zip(self.book.symbols, self.book.quantity, strict=True) if abs(q) > 0]

    def _target_symbols(self) -> list[str]:
        return list(self.portfolio.columns)

    # ================================================================== features + warm-up
    def scores_for(self, hours: pd.DatetimeIndex) -> tuple[pd.DataFrame, FeatureBatch | None]:
        """Return `(scored_df, feature_batch)` for `hours` (model inference or parity override)."""
        hours = pd.DatetimeIndex(hours)
        if self.score_override is not None:
            frame = self.score_override
            part = (
                frame.loc[frame.index.isin(hours)]
                .reset_index()
                .rename(columns={"index": "timestamp"})
            )
            return part, None
        batch = self._features(hours)
        return self.prediction.score(batch), batch

    def _features(self, hours: pd.DatetimeIndex) -> FeatureBatch:
        if not self.block_features or len(hours) != 1:
            return self.pipeline.build(hours)
        day = hours[0].floor("D")
        if day not in self._feature_block:
            block = pd.date_range(day, day + DAY, freq="h", inclusive="left", tz="UTC")
            block = block[block >= self.current.anchor]
            self._feature_block = {day: self.pipeline.build(block)}
        batch = self._feature_block[day]
        keep = batch.origins.timestamp.isin(hours).to_numpy()
        ready = batch.origins.ready.to_numpy()
        x = batch.x[keep[ready]]
        origins = batch.origins.loc[keep].reset_index(drop=True)
        ranks = batch.ranks.loc[batch.ranks.timestamp.isin(hours)]
        return type(batch)(hours, origins, x, ranks, dict(batch.stats, block=str(day.date())))

    def warm_up(self) -> None:
        """Score the 73 pre-session hours required to initialize 72-hour signal persistence."""
        start, anchor = self.current.start, self.current.anchor
        if (
            self.store.count_warmup_hours(self.current.session_id, start) >= CHAIN_WARMUP_HOURS
            or self.book.last_stamp is not None
        ):
            return
        self.set_state("WARMING_UP", f"scoring {CHAIN_WARMUP_HOURS} h of history from {anchor}")
        hours = pd.date_range(anchor, start, freq="h", inclusive="left", tz="UTC")
        if self.acquisition is not None:
            self.ensure_data(hours[-1], require=True, start_stamp=hours[0])
        # pandas attaches `DatetimeIndex.floor` at runtime, so its type stubs do not declare it.
        days = hours.floor("D")  # ty: ignore[missing-attribute]
        for day in sorted(set(days)):
            block = hours[days == day]
            t0 = time.monotonic()
            scored, batch = self.scores_for(block)
            with self.db.transaction() as conn:
                for stamp in block:
                    part = (
                        scored.loc[pd.DatetimeIndex(scored.timestamp) == stamp]
                        if len(scored)
                        else scored
                    )
                    self._record_scores(conn, stamp, part, batch, origin="WARMUP")
                self.store.save_warmup_cycle(
                    conn,
                    self.current.session_id,
                    day,
                    block[0],
                    self.clock.now(),
                    None if batch is None else int(batch.origins.ready.sum()),
                    int(len(scored)),
                    {"hours": [iso(h) for h in block], "seconds": round(time.monotonic() - t0, 2)},
                )
        self._event("INFO", "WARMUP_DONE", f"Warm-up scored {len(hours)} hours from {anchor}")
        self.set_state("READY", "warm-up complete; first decision at the first cycle")

    def _record_scores(
        self,
        conn: sqlite3.Connection,
        stamp: pd.Timestamp,
        scored: pd.DataFrame,
        batch: FeatureBatch | None,
        origin: str,
    ) -> None:
        origins_df = (
            batch.origins.loc[batch.origins.timestamp == stamp] if batch is not None else None
        )
        usable = scored.dropna(subset=["return_168h_rank"]) if len(scored) else scored
        frame = None
        rank_pct = None
        if len(usable):
            frame = usable[["symbol", SCORE, "return_168h_rank"]].reset_index(drop=True)
            self.signals.add_scores(stamp, frame)
            rank_pct = frame[SCORE].rank(pct=True, method="average").to_numpy()
        self.store.save_scores(
            conn, self.current.session_id, stamp, origins_df, frame, rank_pct, origin
        )

    # ================================================================== hourly cycle
    def next_stamp(self) -> pd.Timestamp:
        return self.current.start if self.book.last_stamp is None else self.book.last_stamp + HOUR

    def due_at(self, stamp: pd.Timestamp) -> pd.Timestamp:
        return not_nat(stamp + HOUR + pd.Timedelta(seconds=self.settings.cycle_grace_seconds))

    def deadline(self, stamp: pd.Timestamp) -> pd.Timestamp:
        return not_nat(
            stamp + HOUR + pd.Timedelta(minutes=self.settings.execution_deadline_minutes)
        )

    def run_cycle(
        self,
        stamp: pd.Timestamp,
        kind: CycleKind = "LIVE",
        data_reports: list[DatasetReport] | None = None,
    ) -> dict[str, Any]:
        """Execute one hourly cycle atomically; on error, roll back and rebuild engines from SQLite."""
        try:
            return self._run_cycle(stamp, kind, data_reports)
        except Exception:
            if self.session is not None:
                self._restore()
            raise

    def _run_cycle(
        self, stamp: pd.Timestamp, kind: CycleKind, data_reports: list[DatasetReport] | None
    ) -> dict[str, Any]:
        stamp = floor_hour(stamp)
        sid = self.current.session_id
        cycle_id = f"{sid}:{iso(stamp)}"
        if self.store.cycle_status(cycle_id) == "COMPLETED":
            return {"cycle_id": cycle_id, "status": "ALREADY_COMPLETED"}
        if stamp != self.next_stamp():
            raise RuntimeError(f"Cycle {stamp} out of order; next is {self.next_stamp()}")
        started = self.clock.now()
        timings = {}

        # 1. Mark-to-market & rebalance book at close[stamp]
        t0 = time.monotonic()
        desired = self.portfolio.target_row(stamp)
        symbols = sorted(set(self.book.symbols) | set(desired.index))
        prices = (
            self.reader.perp_closes(symbols, [stamp]).iloc[0] if symbols else pd.Series(dtype=float)
        )
        if symbols and not (prices > 0).any():  # a source that ended, not a mass delisting
            raise DataNotReady(f"no perpetual price at {iso(stamp)} for any symbol")
        vol_multipliers = (
            self.reader.spot_vol_multipliers(stamp, symbols) if symbols else pd.Series(dtype=float)
        )
        events = self.reader.funding_events(symbols, self.clock.now())
        step = self.book.step(
            stamp,
            desired,
            prices,
            events,
            vol_multipliers=vol_multipliers,
            trade=kind != "CATCH_UP",
        )
        timings["book"] = round(time.monotonic() - t0, 3)

        # 2. Compute features and model scores for origin `stamp`
        t1 = time.monotonic()
        scored, batch = self.scores_for(pd.DatetimeIndex([stamp]))
        timings["features_and_scores"] = round(time.monotonic() - t1, 3)

        # 3-5. Finalize decision `stamp - 1h`, persist book + pending orders + optional day close
        t2 = time.monotonic()
        origin = stamp - HOUR
        with self.db.transaction() as conn:
            # A retry can change the scheduler state to DEGRADED or ERROR during a risk halt.
            halted = self.store.is_halted(conn, sid)
            self._record_scores(
                conn, stamp, scored, batch, origin="PROSPECTIVE" if kind == "LIVE" else kind
            )
            if origin >= self.current.start:
                names = list(self.signals.scores.frame().columns)
                closes = self.reader.perp_closes(names, [origin, stamp])
                if names and not (closes.loc[stamp] > 0).any():
                    raise DataNotReady(f"no perpetual price at {iso(stamp)} for any scored symbol")
                decision = self.signals.decide(origin, closes)
            else:
                decision = StampDecision(origin, None, pd.Series(dtype=float), "BEFORE_SESSION")
            applied = not halted and origin >= self.current.start
            reason = decision.reason if applied or origin < self.current.start else "PAUSED"
            if applied:
                self.portfolio.add(origin, decision.weights)
            self.store.save_decision(conn, sid, origin, decision, applied)

            capital = self.current.initial_capital * self.weights_on(conn, stamp)[0]
            records = build_book_records(
                sid, stamp, step, capital, self.book.cost_one_way, started, self.clock.now()
            )
            self.store.save_book(conn, sid, stamp, records)

            next_row = stamp + HOUR
            next_capital = self.current.initial_capital * self.weights_on(conn, next_row)[0]
            next_desired = self.portfolio.target_row(next_row)
            next_symbols = list(dict.fromkeys(list(step.symbols) + list(next_desired.index)))
            next_vol = (
                self.reader.spot_vol_multipliers(next_row, next_symbols)
                if next_symbols
                else pd.Series(dtype=float)
            )
            pending_orders, target_rows = build_pending_records(
                sid,
                next_row,
                next_desired,
                step,
                next_capital,
                self.clock.now(),
                vol_multipliers=next_vol,
            )
            self.store.save_pending(conn, pending_orders, target_rows)

            day_summary = (
                self._close_day(conn, stamp.floor("D")) if next_row.floor("D") == next_row else None
            )
            timings["decision_and_persist"] = round(time.monotonic() - t2, 3)
            details = {
                "timings": timings,
                "decision_stamp": iso(origin),
                "decision_reason": reason,
                "prices_missing": int((~step.tradable).sum()),
                "forced_exits": int(step.row["forced_exits"]),
                "funding_complete": bool(step.row["funding_complete"]),
                "pending_orders": len(pending_orders),
                "day": day_summary,
                "feature_stats": None if batch is None else _jsonable(batch.stats),
                "data": [r.as_dict() for r in data_reports or []],
            }
            if reason == "PAUSED":
                details["signal_reason"] = decision.reason
            self.store.save_cycle_complete(
                conn,
                cycle_id=cycle_id,
                session_id=sid,
                stamp=stamp,
                kind=kind,
                due_at=self.due_at(stamp),
                started_at=started,
                finished_at=self.clock.now(),
                data_as_of=next_row,
                n_universe=None if batch is None else int(len(batch.origins)),
                n_ready=None if batch is None else int(batch.origins.ready.sum()),
                n_scored=int(len(scored)),
                n_signals=int((decision.weights != 0).sum()),
                n_orders=int(step.row["filled_orders"] + step.row["blocked_orders"]),
                reason=reason,
                details=details,
                book_state=self.book.state(),
                next_cycle_at=self.due_at(next_row),
            )
        self._consecutive_failures = 0
        if (halted or (day_summary and day_summary["halted"])) and self.state != "PAUSED":
            self.set_state(
                "PAUSED", "risk halt: product drawdown below the approved level; no new decisions"
            )
        return {
            "cycle_id": cycle_id,
            "status": "COMPLETED",
            "kind": kind,
            "reason": reason,
            "timings": timings,
        }

    def weights_on(self, conn: sqlite3.Connection, when: pd.Timestamp) -> tuple[float, float]:
        """Return `(w_A, w_B)` in force on the UTC day of `when`."""
        rows = allocation.history(conn, self.current.session_id)
        return allocation.in_force(rows, when, (self.strategy.w_a, self.strategy.w_b))

    def _close_day(self, conn: sqlite3.Connection, day: pd.Timestamp) -> dict[str, Any]:
        """Close UTC `day`: update TREND sleeve, combine product equity, and check risk halt."""
        sid = self.current.session_id
        b_net = None
        if day >= self.current.trend_start:
            daily = self.pipeline.daily(day + DAY)
            result = self.trend.run(daily, self.current.trend_start, day + DAY)
            self.store.save_trend_day(conn, sid, day, result)
            b_net = float(result.daily.net.iloc[-1]) if len(result.daily) else None
        ledger = self.store.day_ledger(conn, sid, day)
        a = float(ledger.net_return.astype(float).sum()) if len(ledger) else 0.0
        b = 0.0 if b_net is None else b_net
        w_a, w_b = self.weights_on(conn, day)
        product = w_a * a + w_b * b
        prev_cum, prev_peak = self.store.previous_equity(conn, sid, day)
        cumulative = prev_cum + product
        peak = max(prev_peak, cumulative)
        drawdown = cumulative - peak
        equity = self.current.initial_capital * (1.0 + cumulative)
        self.store.save_day_equity(
            conn,
            session_id=sid,
            day=day,
            sleeve_a=a,
            sleeve_b=b,
            product=product,
            cumulative=cumulative,
            peak=peak,
            drawdown=drawdown,
            equity=equity,
            a_hours=int(len(ledger)),
            a_funding_complete_hours=int(ledger.funding_complete.astype(int).sum())
            if len(ledger)
            else 0,
            b_available=b_net is not None,
        )
        mdd = self.store.min_drawdown(conn, sid)
        halted = mdd is not None and mdd < self.strategy.halt_level
        if halted:
            self.store.mark_halted(conn, sid)
            self._event(
                "ERROR",
                "RISK_HALT",
                f"Product drawdown {mdd:.4f} below halt level {self.strategy.halt_level}",
                conn=conn,
            )
        return {
            "day": iso(day),
            "sleeve_a": a,
            "sleeve_b": b_net,
            "product": product,
            "cumulative": cumulative,
            "drawdown": drawdown,
            "halted": bool(halted),
        }


def _jsonable(stats: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(stats, default=str))
