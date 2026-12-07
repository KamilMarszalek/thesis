"""Deterministic API for the Playwright end-to-end tests.

Builds the synthetic market of tests/synthetic.py in a temporary directory, replays 60 hours
through the real orchestrator (archived-style synthetic scores, real TCN package for identity,
real strategy engines), and serves the resulting database read-only with a frozen clock.

  python -m tests.e2e_server --port 8020
  python -m tests.e2e_server --port 8021 --writable   # settings can be changed (no scheduler runs)
"""

import argparse
import logging
import tempfile
from pathlib import Path

import pandas as pd
import uvicorn
from paper_trading.api.app import build_app
from paper_trading.clock import ReplayClock
from paper_trading.engine.replay import run_replay
from paper_trading.runtime import Runtime

from tests.synthetic import make_world

HOURS = 60


def build(root, writable=False):
    world = make_world(root, hours=HOURS + 2, missing_prices=["2026-03-02 05:00"])
    db = Path(root) / "e2e.sqlite3"
    run_replay(
        world.settings,
        world.start,
        world.start + pd.Timedelta(hours=HOURS),
        db_path=db,
        score_override=world.scores,
        mode="demo",
    )  # synthetic market: the UI labels the session as demo data
    settings = world.settings.model_copy(update={"db_path": str(db), "run_scheduler": writable})
    clock = ReplayClock(world.start + pd.Timedelta(hours=HOURS, minutes=5))
    return build_app(Runtime(settings, clock=clock), manage_runtime=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument(
        "--writable",
        action="store_true",
        help="writer runtime: PUT /api/v1/config/allocation works",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    root = tempfile.mkdtemp(prefix="pt-e2e-")
    app = build(root, writable=args.writable)
    print(f"e2e database in {root}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
