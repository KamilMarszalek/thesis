"""Application runtime: orchestrator + scheduler thread + read side for the API.

One process owns the database as writer (a lock file prevents a second writer). The scheduler
thread wakes for each hourly cycle at close + grace, fetches what the cycle needs, retries
while data is late, and after the deadline runs the cycle as CATCH_UP (no fills). A failed
download of needed prices blocks the cycle even then, because the book closes positions without a
price. Cycles never overlap: they run one at a time on this single thread.
"""

import json
import logging
import os
import threading
import traceback
from functools import cached_property
from pathlib import Path
from typing import Self

import pandas as pd

from paper_trading import shared_code
from paper_trading.api.schemas import ModelInfo, ReferencePerformance
from paper_trading.clock import Clock, SystemClock
from paper_trading.engine.orchestrator import DataNotReady, Orchestrator
from paper_trading.engine.persistence import SESSION_MODEL_FIELDS, SessionStore
from paper_trading.market.acquisition import DataAcquisition
from paper_trading.market.binance import BinanceClient, BinanceError
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.market.store import LiveStore
from paper_trading.model.package import ModelPackage, load_package
from paper_trading.settings import Settings
from paper_trading.states import AppState, CycleKind
from paper_trading.storage.db import Database, dumps, iso
from paper_trading.strategy import allocation
from paper_trading.strategy.features import MetricsNotAvailable
from quant.features import MACRO_CHANNELS
from quant.nat import not_nat

log = logging.getLogger(__name__)
MAX_CONSECUTIVE_FAILURES = 3


class WriterLock:
    """Exclusive lock file next to the database (one writer process per database)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(str(path) + ".lock")
        self.handle = None

    def acquire(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.handle.close()
            self.handle = None
            raise RuntimeError(
                f"Another process is already writing {self.path.with_suffix('')}"
            ) from error
        return self

    def release(self) -> None:
        if self.handle:
            try:
                if os.name == "nt":
                    import msvcrt

                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self.handle.close()
                self.handle = None


class Runtime:
    def __init__(
        self, settings: Settings, clock: Clock | None = None, client: BinanceClient | None = None
    ) -> None:
        self.settings = settings
        self.clock = clock or SystemClock()
        self.live = settings.run_scheduler
        self.db = Database(settings.db_path)
        self.read_db = (
            Database(settings.db_path) if self.live else Database(settings.db_path, readonly=True)
        )
        self.stop_event = threading.Event()
        self.thread = None
        self.orchestrator: Orchestrator | None = None
        self._state: AppState = "INITIALIZING"
        self._reason = "starting"
        self.lock = None
        self.package = None
        self.client = client

    # ------------------------------------------------------------------ read helpers
    def state(self) -> AppState:
        if self.orchestrator is not None:
            return self.orchestrator.state
        if not self.live:
            sid = self.session_id()
            row = (
                self.read_db.one("SELECT state FROM app_state WHERE session_id = ?", (sid,))
                if sid
                else None
            )
            return row["state"] if row else self._state
        return self._state

    def reason(self) -> str | None:
        if self.orchestrator is not None:
            return self.orchestrator.reason
        return self._reason

    def session_id(self) -> str | None:
        if self.orchestrator is not None and self.orchestrator.session is not None:
            return self.orchestrator.session.session_id
        try:
            row = SessionStore(self.read_db).find_session(self.settings.session_id)
        except Exception:  # database not created yet
            return None
        if row:
            identity = self._package().identity
            if all(row[k] == identity[k] for k in SESSION_MODEL_FIELDS):
                return row["session_id"]
        return None

    def clock_kind(self) -> str:
        return getattr(self.clock, "kind", "system")

    def default_weights(self) -> tuple[float, float]:
        pkg = self._package()
        return float(pkg.strategy["product"]["w_A"]), float(pkg.strategy["product"]["w_B"])

    def allocations(self) -> list[allocation.Allocation]:
        sid = self.session_id()
        return allocation.history(self.read_db.connect(), sid) if sid else []

    def weights(self, day: pd.Timestamp | str | None = None) -> tuple[float, float]:
        """(w_A, w_B) in force on `day` (default: today, UTC)."""
        day = self.clock.now() if day is None else day
        return allocation.in_force(self.allocations(), day, self.default_weights())

    def allocation_editable(self) -> bool:
        return self.live and self.session_id() is not None

    def set_allocation(self, tcn_share: float) -> tuple[str, float, float, bool]:
        """Schedule a new TCN/TREND split from the next UTC day (writer process only)."""
        if not self.live:
            raise PermissionError(
                "this database is read-only (replay, demo or an archived session)"
            )
        sid = self.session_id()
        if sid is None:
            raise PermissionError("no session yet")
        now = self.clock.now()
        with self.db.transaction() as conn:
            day, w_a, w_b, changed = allocation.schedule(
                conn, sid, tcn_share, now, self.default_weights()
            )
            message = (
                f"Allocation from {day}: TCN {w_a:.2%}, TREND {w_b:.2%}"
                if changed
                else f"Pending allocation change for {day} cancelled"
            )
            conn.execute(
                "INSERT INTO events (session_id, at, level, kind, message, data_json) VALUES (?,?,?,?,?,?)",
                (
                    sid,
                    iso(now),
                    "INFO",
                    "ALLOCATION",
                    message,
                    dumps({"effective_day": day, "w_a": w_a, "w_b": w_b, "changed": changed}),
                ),
            )
        log.info("ALLOCATION %s", message)
        return day, w_a, w_b, changed

    def _package(self) -> ModelPackage:
        if self.package is None:
            self.package = load_package(self.settings.model_package)
        return self.package

    def model_info(self) -> ModelInfo:
        from paper_trading.api import schemas as S

        pkg = self._package()
        m = pkg.manifest
        regime = set(MACRO_CHANNELS)
        features = [
            S.FeatureOut(
                index=i,
                name=f,
                group="regime (lag 48 h)" if f in regime else "cross-sectional rank",
            )
            for i, f in enumerate(m.features)
        ]
        return S.ModelInfo(
            model_id=m.model_id,
            model_version=m.model_version,
            display_name=m.display_name,
            architecture=m.architecture.type,
            architecture_config=m.architecture.config,
            checkpoint_sha256=m.checkpoint.sha256,
            manifest_sha256=pkg.manifest_sha256,
            sequence_length=m.sequence_length,
            num_features=len(m.features),
            features=features,
            feature_pipeline=f"{m.feature_pipeline.name}@{m.feature_pipeline.version}",
            score=m.score.model_dump(),
            training=m.training.model_dump(),
            synthetic=m.synthetic,
            provenance=m.provenance,
            strategy=pkg.strategy,
            shared_code=shared_code.report(),
            inference={
                "device": self.settings.device,
                "torch_threads": self.settings.torch_threads,
                "batching": "one forward pass per decision hour",
                "input": f"[batch, {m.sequence_length}, {len(m.features)}] float32",
            },
        )

    @cached_property
    def reference_performance(self) -> ReferencePerformance | None:
        """Backtest stored in the package; None without the file or with `"available": false`."""
        path = self._package().root / "reference_performance.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ReferencePerformance.model_validate(data) if data["available"] else None

    # ------------------------------------------------------------------ live loop
    def start(self) -> None:
        if not self.live:
            return
        self.lock = WriterLock(self.settings.db_path).acquire()
        self.thread = threading.Thread(
            target=self._run, name="paper-trading-scheduler", daemon=True
        )
        self.thread.start()

    def stop(self, timeout: float = 30) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout)
            if self.thread.is_alive():  # still writing: the lock is released with the process
                log.warning(
                    "The scheduler did not stop within %s s; keeping the writer lock", timeout
                )
                return
        if self.lock:
            self.lock.release()

    def build_orchestrator(self) -> Orchestrator:
        settings = self.settings
        store = LiveStore(settings.market_dir)
        market = DirectoryMarketData(settings.archives, live_dir=settings.market_dir)
        client = self.client or BinanceClient(settings.binance)
        acquisition = DataAcquisition(client, store, settings.archives, self.clock)
        return Orchestrator(settings, self.clock, market, acquisition=acquisition, db=self.db)

    def _run(self) -> None:
        try:
            self._schedule()
        except Exception as error:  # a dead scheduler must never look like a running one
            self._state, self._reason = (
                "ERROR",
                f"scheduler stopped: {type(error).__name__}: {error}",
            )
            log.exception("Scheduler stopped")
            if self.orchestrator is not None:
                self.orchestrator.state, self.orchestrator.reason = self._state, self._reason

    def _schedule(self) -> None:
        try:
            self.orchestrator = self.build_orchestrator()
            self.orchestrator.initialise()
        except Exception as error:  # incompatible package, integrity failure, unreadable database
            self._state, self._reason = "ERROR", f"{type(error).__name__}: {error}"
            log.exception("Initialisation failed")
            if self.orchestrator is not None:
                self.orchestrator.state, self.orchestrator.reason = self._state, self._reason
                if self.orchestrator.session is not None:
                    self.orchestrator.set_state("ERROR", self._reason)
            return
        orch = self.orchestrator
        while not self.stop_event.is_set():
            try:
                orch.warm_up()
                break
            except (DataNotReady, MetricsNotAvailable, BinanceError, OSError) as error:
                orch.set_state("WARMING_UP", f"waiting for history: {error}")
                self.clock.sleep_until(
                    self._retry_at(),
                    self.stop_event,
                )
            except Exception as error:
                orch.set_state("ERROR", f"warm-up failed: {type(error).__name__}: {error}")
                log.exception("Warm-up failed")
                return
        if orch.state not in ("PAUSED",):
            orch.set_state(
                "READY" if orch.book.last_stamp is None else "RUNNING",
                "waiting for the next candle close",
            )
        failures = 0
        while not self.stop_event.is_set():
            stamp = orch.next_stamp()
            due = orch.due_at(stamp)
            now = self.clock.now()
            if now < due:
                orch.heartbeat(due)
                self.clock.sleep_until(
                    min(due, not_nat(now + pd.Timedelta(seconds=60))), self.stop_event
                )
                continue
            late = now > orch.deadline(stamp)
            kind = "CATCH_UP" if late else "LIVE"
            try:
                reports = orch.ensure_data(stamp, require=not late)
            except Exception as error:
                detail = str(error)
                if not isinstance(error, (DataNotReady, BinanceError, OSError)):
                    detail = f"{type(error).__name__}: {error}"
                    log.exception("Fetching data for %s failed", stamp)
                orch.set_state("DEGRADED", f"data for {iso(stamp)} not ready: {detail}")
                self.clock.sleep_until(
                    self._retry_at(),
                    self.stop_event,
                )
                continue
            try:
                result = orch.run_cycle(stamp, kind=kind, data_reports=reports)
                failures = 0
            except Exception as error:
                failures += 1
                self._record_failure(orch, stamp, kind, error)
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    orch.set_state(
                        "ERROR",
                        f"{failures} consecutive failed cycles; last: {type(error).__name__}: {error}",
                    )
                else:
                    orch.set_state(
                        "DEGRADED", f"cycle {iso(stamp)} failed: {type(error).__name__}: {error}"
                    )
                self.clock.sleep_until(
                    self._retry_at(2 ** min(failures, 4)),
                    self.stop_event,
                )
                continue
            if orch.state == "PAUSED":
                continue
            degraded = [r.dataset for r in reports if r.status != "OK"]
            if kind == "CATCH_UP":
                orch.set_state(
                    "DEGRADED",
                    f"cycle {iso(stamp)} ran as CATCH_UP (data after the deadline): no fills",
                )
            elif degraded:
                orch.set_state(
                    "DEGRADED",
                    f"cycle {iso(stamp)} completed with degraded data: {', '.join(degraded)}",
                )
            else:
                orch.set_state("RUNNING", f"cycle {iso(stamp)} completed ({result.get('reason')})")

    def _retry_at(self, factor: int = 1) -> pd.Timestamp:
        delay = pd.Timedelta(seconds=self.settings.data_retry_seconds * factor)
        return not_nat(self.clock.now() + delay)

    def _record_failure(
        self, orch: Orchestrator, stamp: pd.Timestamp, kind: CycleKind, error: Exception
    ) -> None:
        log.exception("Cycle %s failed", stamp)
        try:
            with orch.db.transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO cycles (cycle_id, session_id, stamp, kind, status, started_at, finished_at, error)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (
                        f"{orch.current.session_id}:{iso(stamp)}:FAILED:{iso(self.clock.now())}",
                        orch.current.session_id,
                        iso(stamp),
                        kind,
                        "FAILED",
                        iso(self.clock.now()),
                        iso(self.clock.now()),
                        "".join(traceback.format_exception(error))[-4000:],
                    ),
                )
            orch._event(
                "ERROR",
                "CYCLE_FAILED",
                f"Cycle {iso(stamp)} failed: {type(error).__name__}: {error}",
            )
        except Exception:
            log.exception("Could not record the failure")
