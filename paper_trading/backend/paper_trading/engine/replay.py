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

import logging
import time
from pathlib import Path

import pandas as pd

from paper_trading.clock import ReplayClock
from paper_trading.engine.orchestrator import HOUR, Orchestrator
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.storage.db import Database
from quant.nat import not_nat

log = logging.getLogger(__name__)


def run_replay(
    settings,
    start,
    end,
    *,
    db_path,
    score_override=None,
    block_features=True,
    progress=None,
    mode="replay",
):
    """Replay [start, end) into `db_path`. mode="demo" marks a session built on synthetic data."""
    if mode not in ("replay", "demo"):
        raise ValueError(mode)
    start, end = not_nat(pd.Timestamp(start)), not_nat(pd.Timestamp(end))
    clock = ReplayClock(start)
    if Path(db_path).is_file():  # resuming: the replay clock continues where the session stopped
        row = (
            Database(db_path).one("SELECT MAX(stamp) AS last FROM book_state")
            if Database(db_path).version()
            else None
        )
        if row and row["last"]:
            clock.set(
                pd.Timestamp(row["last"])
                + HOUR
                + pd.Timedelta(seconds=settings.cycle_grace_seconds)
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
    session = (
        orchestrator.initialise()
    )  # an existing database resumes its session (engines rebuilt from SQLite)
    if session.start != start:
        raise ValueError(f"{db_path} holds a session that starts at {session.start}, not {start}")
    orchestrator.warm_up()
    if orchestrator.state != "PAUSED":
        orchestrator.set_state("RUNNING", "replay")
    t0 = time.monotonic()
    stamps = pd.date_range(orchestrator.next_stamp(), end, freq="h", inclusive="left")
    for i, stamp in enumerate(stamps):
        clock.set(orchestrator.due_at(stamp))
        orchestrator.run_cycle(stamp, kind="REPLAY")
        if progress and (i % 24 == 23 or i == len(stamps) - 1):
            progress(i + 1, len(stamps), time.monotonic() - t0)
    return orchestrator
