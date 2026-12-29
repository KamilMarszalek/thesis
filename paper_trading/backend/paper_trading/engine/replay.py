"""Replay mode: run the live orchestrator on historical archives under a replay clock.

The same Orchestrator, Feature Pipeline, Prediction Engine, Signal/Portfolio Engines, Paper Book
and accounting run as in live mode; only the clock (ReplayClock) and the data source (archives,
no network) differ. Two feature modes:

* strict (default for short checks): each hour builds its own features under an as-of guard
  that raises if any read reaches past the replay clock;
* block: features for a whole UTC day are built once and sliced per hour. Origins only use rows
  at or before their own stamp (verified bit-identical to per-hour builds by
  tests/test_reference_parity.py::test_day_block_features_equal_per_hour_builds), so the result is the same; the guard is
  off in this mode because the block itself reads to the end of the day.
"""

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from paper_trading.clock import ReplayClock, utc
from paper_trading.engine.orchestrator import CHAIN_WARMUP_HOURS, HOUR, Orchestrator
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.settings import Settings
from paper_trading.states import SessionMode
from paper_trading.storage.db import Database, iso
from quant.nat import not_nat
from quant.signals.persistence import HourlySchedule

log = logging.getLogger(__name__)


def run_replay(
    settings: Settings,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    *,
    db_path: Path | str,
    score_override: pd.DataFrame | None = None,
    block_features: bool = True,
    progress: Callable[[int, int, float], None] | None = None,
    mode: SessionMode = "replay",
) -> Orchestrator:
    """Replay [start, end) into `db_path`. mode="demo" marks a session built on synthetic data."""
    if mode not in ("replay", "demo"):
        raise ValueError(mode)
    schedule = HourlySchedule(utc(start), utc(end))
    start, end = schedule.start, schedule.end_exclusive
    archive_end = utc(settings.archives.complete_until)
    if end > archive_end:
        raise ValueError(
            f"Replay end {end} is after the end of the archives (complete_until = {archive_end})"
        )
    if score_override is not None:
        needed = pd.date_range(start - CHAIN_WARMUP_HOURS * HOUR, end, freq="h", inclusive="left")
        missing = needed.difference(score_override.index)
        if len(missing):
            raise ValueError(
                f"The supplied scores miss {len(missing)} of {len(needed)} hours, "
                f"warm-up included; the first is {iso(missing[0])}"
            )
    clock = ReplayClock(start)
    if Path(db_path).is_file():  # resuming: the replay clock continues where the session stopped
        row = (
            Database(db_path).one("SELECT MAX(stamp) AS last FROM book_state")
            if Database(db_path).version()
            else None
        )
        if row and row["last"]:
            clock.set(
                not_nat(
                    pd.Timestamp(row["last"])
                    + HOUR
                    + pd.Timedelta(seconds=settings.cycle_grace_seconds)
                )
            )
    as_of = None if block_features else clock.now
    market = DirectoryMarketData(settings.archives, live_dir=None, as_of=as_of)
    settings = settings.model_copy(
        update={"mode": mode, "session_start": start.isoformat(), "db_path": str(db_path)}
    )
    orchestrator = Orchestrator(
        settings,
        clock,
        market,
        acquisition=None,
        db=Database(db_path),
        score_override=score_override,
        block_features=block_features,
    )
    session = orchestrator.initialise()
    if session.start != start:
        raise ValueError(f"{db_path} holds a session that starts at {session.start}, not {start}")
    next_stamp = orchestrator.next_stamp()
    if next_stamp > end:
        raise ValueError(
            f"{db_path} already extends to {next_stamp}, beyond the requested end {end}"
        )
    if next_stamp == end:
        # date_range(t, t, inclusive="left") still produces t. Do not start another cycle.
        saved = orchestrator.db.one(
            "SELECT state, reason FROM app_state WHERE session_id = ?", (session.session_id,)
        )
        if saved is None:
            raise RuntimeError(f"Missing app state for session {session.session_id}")
        orchestrator.state, orchestrator.reason = saved["state"], saved["reason"]
        log.info("Replay already complete for [%s, %s)", start, end)
        return orchestrator

    stored = orchestrator.store.find_session(session.session_id)
    supplied = score_override is not None
    if stored is None or json.loads(stored["config_json"])["score_override"] != supplied:
        raise RuntimeError(
            f"{db_path} was started with another score source (model or supplied scores)"
        )

    orchestrator.warm_up()
    if orchestrator.state != "PAUSED":
        orchestrator.set_state("RUNNING", "replay")
    t0 = time.monotonic()
    stamps = pd.date_range(next_stamp, end, freq="h", inclusive="left")
    for i, stamp in enumerate(stamps):
        clock.set(orchestrator.due_at(stamp))
        orchestrator.run_cycle(stamp, kind="REPLAY")
        if progress and (i % 24 == 23 or i == len(stamps) - 1):
            progress(i + 1, len(stamps), time.monotonic() - t0)
    return orchestrator
