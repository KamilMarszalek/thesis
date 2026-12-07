import warnings
from pathlib import Path

import pandas as pd
import pytest
from paper_trading.clock import ReplayClock
from paper_trading.engine.orchestrator import Orchestrator
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.storage.db import Database

import paper_trading  # noqa: F401  (puts the repository root on sys.path)
from tests import reference
from tests.synthetic import make_world

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
PACKAGE = Path(paper_trading.APP_ROOT) / "model_packages" / "tcn_l24_repaired_final_pre2026"


def pytest_collection_modifyitems(config, items):
    if reference.available():
        return
    skip = pytest.mark.skip(reason="research archives not available on this machine")
    for item in items:
        if "reference_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path)


def make_orchestrator(world, db_path=None, clock=None, settings=None):
    settings = settings or world.settings
    clock = clock or ReplayClock(world.start)
    market = DirectoryMarketData(settings.archives)
    db = Database(db_path or (Path(settings.var_dir) / "test.sqlite3"))
    orch = Orchestrator(
        settings, clock, market, acquisition=None, db=db, score_override=world.scores
    )
    return orch, clock


def run_hours(orch, clock, n, kind="REPLAY"):
    results = []
    for _ in range(n):
        stamp = orch.next_stamp()
        clock.set(orch.due_at(stamp))
        results.append(orch.run_cycle(stamp, kind=kind))
    return results


@pytest.fixture
def package_path():
    return PACKAGE


def utc(s):
    return pd.Timestamp(s, tz="UTC")
