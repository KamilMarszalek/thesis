"""A failed download must never be treated as a delisted contract or a missing daily candle.

The strategy closes a held position that has no price. That is right for a contract the exchange no
longer quotes and wrong for a request that failed, so a cycle waits for data it could still get.
"""

from pathlib import Path

import pandas as pd
import pytest
import requests
from paper_trading.engine.orchestrator import DataNotReady, Orchestrator
from paper_trading.engine.replay import run_replay
from paper_trading.market.acquisition import DataAcquisition, DatasetReport
from paper_trading.market.binance import BinanceError
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.market.store import LiveStore
from paper_trading.storage.db import iso

from quant.nat import not_nat
from tests.conftest import make_orchestrator, run_hours
from tests.synthetic import make_world
from tests.test_market import Response, client_for

HOUR = not_nat(pd.Timedelta(hours=1))


class FakeAcquisition:
    """Reports of a sync in which the named symbols failed or have no candle yet."""

    def __init__(self, listed, failed=None, absent=None, delisted=(), added=None):
        self.listed = set(listed)
        self.added = added or {}
        self.failed = failed or {}
        self.absent = absent or {}
        self.delisted = set(delisted)
        self.requested = {}

    def exchange_symbols(self, market, max_age=None):
        # The cached perpetual list still holds a contract that was delisted a moment ago.
        refreshed = market == "perp" and max_age is not None
        return self.listed - self.delisted if refreshed else set(self.listed)

    def sync_klines(self, kind, symbols, end, floor=None):
        self.requested[kind] = list(symbols)
        failed = [s for s in symbols if s in self.failed.get(kind, ())]
        absent = [s for s in symbols if s in self.absent.get(kind, ())]
        missing = failed + absent
        return DatasetReport(
            kind,
            "DEGRADED" if missing else "OK",
            symbols=len(symbols),
            complete=len(symbols) - len(missing),
            missing=missing,
            failed=failed,
            added_rows=self.added.get(kind, 0),
        )

    def sync_funding(self, symbols, end, floor):
        return DatasetReport("funding", "OK", symbols=len(symbols), complete=len(symbols))

    def sync_metrics(self, first_day, last_day):
        return DatasetReport("metrics", "OK", symbols=2, complete=2)


@pytest.fixture
def running(world, tmp_path):
    """A session with open positions, at hour 20 of its first day."""
    orch, clock = make_orchestrator(world, db_path=tmp_path / "a.sqlite3")
    orch.initialise()
    orch.warm_up()
    run_hours(orch, clock, 20)
    assert orch._held_symbols()
    return orch, clock


@pytest.mark.parametrize("require", [True, False], ids=["before-deadline", "after-deadline"])
def test_failed_price_of_a_held_contract_blocks_the_cycle(world, running, require):
    orch, _ = running
    held = orch._held_symbols()[0]
    orch.acquisition = FakeAcquisition(world.symbols, failed={"perp_1h": [held]})
    with pytest.raises(DataNotReady, match=held):
        orch.ensure_data(orch.next_stamp(), require=require)


@pytest.mark.parametrize("kind", ["spot_1d", "spot_1h", "perp_1h"])
def test_unreachable_source_blocks_a_catch_up_cycle(world, running, kind):
    orch, _ = running
    orch.acquisition = FakeAcquisition(world.symbols, failed={kind: world.symbols})
    with pytest.raises(DataNotReady, match="requests failed"):
        orch.ensure_data(orch.next_stamp(), require=False)


def test_late_candle_of_a_held_contract_is_awaited_only_until_the_deadline(world, running):
    orch, _ = running
    held = orch._held_symbols()[0]
    orch.acquisition = FakeAcquisition(world.symbols, absent={"perp_1h": [held]})
    with pytest.raises(DataNotReady, match=held):
        orch.ensure_data(orch.next_stamp())
    orch.ensure_data(orch.next_stamp(), require=False)


def test_delisted_contract_does_not_block_the_cycle(world, running):
    orch, _ = running
    held = orch._held_symbols()[0]
    for state in ("absent", "failed"):
        orch.acquisition = FakeAcquisition(
            world.symbols, delisted=[held], **{state: {"perp_1h": [held]}}
        )
        orch.ensure_data(orch.next_stamp())


def test_day_closes_only_with_the_daily_candles_of_trend_holdings(tmp_path):
    world = make_world(tmp_path, hours=72)
    orch, clock = make_orchestrator(world, db_path=tmp_path / "a.sqlite3")
    orch.initialise()
    orch.warm_up()
    run_hours(orch, clock, 24)
    held = sorted(orch.store.trend_holdings(orch.current.session_id, world.start))[0]
    late = {"absent": {"spot_1d": [held]}}
    orch.acquisition = FakeAcquisition(world.symbols, **late)
    orch.ensure_data(orch.next_stamp())  # 00:00 does not close a day
    orch.acquisition = None
    run_hours(orch, clock, 23)
    closing = orch.next_stamp()
    assert closing.hour == 23
    orch.acquisition = FakeAcquisition(world.symbols, **late)
    with pytest.raises(DataNotReady, match=held):
        orch.ensure_data(closing)
    orch.ensure_data(closing, require=False)
    orch.acquisition = FakeAcquisition(world.symbols, failed={"spot_1d": [held]})
    with pytest.raises(DataNotReady, match=held):
        orch.ensure_data(closing, require=False)


def test_late_daily_candles_refresh_the_universe_without_a_restart(world, running):
    orch, _ = running
    stamp = orch.next_stamp()
    day = stamp.floor("D")
    late = world.symbols[0]
    file = Path(world.settings.archives.spot_1d[0]) / f"{late}.parquet"
    complete = pd.read_parquet(file)
    complete[complete.index < day - 96 * HOUR].to_parquet(file)
    orch.acquisition = FakeAcquisition(world.symbols)
    orch.ensure_data(stamp)
    assert late not in set(orch.pipeline.universe(day).symbol)

    complete.to_parquet(file)  # the next attempt downloads the missing candles
    orch.acquisition = FakeAcquisition(world.symbols, added={"spot_1d": 4})
    orch.ensure_data(stamp)
    assert set(orch.pipeline.universe(day).symbol) == set(world.symbols)


def test_prices_are_requested_for_yesterdays_universe_and_open_targets(world, running, monkeypatch):
    """At 00:00 the 23:00 decision still needs the names that just left the universe."""
    orch, clock = running
    run_hours(orch, clock, 4)
    stamp = orch.next_stamp()
    assert stamp.hour == 0
    today, left, target = "S00USDT", "S01USDT", "S02USDT"
    members = pd.DataFrame(
        {"date": [stamp, stamp - 24 * HOUR, stamp - 48 * HOUR], "symbol": [today, left, "S03USDT"]}
    )
    monkeypatch.setattr(orch.pipeline, "membership", lambda day: members)
    monkeypatch.setattr(orch, "_held_symbols", lambda: [])
    monkeypatch.setattr(
        orch.portfolio, "target_row", lambda row: pd.Series({target: 0.01, "S04USDT": 0.0})
    )
    orch.acquisition = acq = FakeAcquisition(world.symbols)
    orch.ensure_data(stamp)
    assert acq.requested["perp_1h"] == [today, left, target]


def test_cycle_without_any_price_is_refused(world, running):
    """A source that ends is not a market in which every contract was delisted at once."""
    orch, clock = running
    before = orch.db.query("SELECT * FROM ledger")
    held = orch.book.quantity.copy()
    orch.settings.archives.perp_1h.clear()
    stamp = orch.next_stamp()
    clock.set(orch.due_at(stamp))
    with pytest.raises(DataNotReady, match="no perpetual price"):
        orch.run_cycle(stamp, kind="REPLAY")
    assert orch.db.query("SELECT * FROM ledger") == before
    assert orch.next_stamp() == stamp and (orch.book.quantity == held).all()


class Exchange:
    """HTTP session that serves the candles of `world` recorded after the archives end."""

    def __init__(self, world):
        self.headers, self.online, self.symbols = {}, True, world.symbols
        self.frames = {}
        for path, kind in (("/api/v3/klines", "spot_1h"), ("/fapi/v1/klines", "perp_1h")):
            folder = Path(getattr(world.settings.archives, kind)[0])
            self.frames[path] = {f.stem: pd.read_parquet(f) for f in folder.glob("*.parquet")}

    def get(self, url, params=None, timeout=None):
        if not self.online:
            raise requests.ConnectionError("network down")
        params = params or {}
        path = url.split(".com", 1)[1]
        payload = []
        if path.endswith("/exchangeInfo"):
            common = dict(quoteAsset="USDT", status="TRADING", contractType="PERPETUAL")
            payload = {"symbols": [dict(symbol=s, **common) for s in self.symbols]}
        elif path in self.frames and params["interval"] == "1h":
            bars = self.frames[path][params["symbol"]]
            opened = bars.index.astype("datetime64[ms, UTC]").astype("int64")
            keep = (opened >= params["startTime"]) & (opened <= params["endTime"])
            payload = [
                [int(t), r.open, r.high, r.low, r.close, r.volume, int(t) + 3_599_999]
                + [r.quote_volume, r.trades_count, r.taker_buy_base_vol, r.taker_buy_quote_vol, 0]
                for t, r in zip(opened[keep], bars[keep].itertuples(), strict=True)
            ]
        return Response(404 if path.endswith(".zip") else 200, payload)


def test_network_outage_past_the_deadline_keeps_every_position(world, tmp_path):
    exchange = Exchange(world)
    settings = world.settings
    archive_end = world.start - 48 * HOUR  # the rest, warm-up included, is downloaded
    settings.archives.complete_until = archive_end.isoformat()
    for kind in ("spot_1h", "perp_1h"):
        for file in Path(getattr(settings.archives, kind)[0]).glob("*.parquet"):
            bars = pd.read_parquet(file)
            bars[bars.index < archive_end].to_parquet(file)
    orch, clock = make_orchestrator(world, db_path=tmp_path / "a.sqlite3")
    live = tmp_path / "live"
    market = DirectoryMarketData(settings.archives, live_dir=live)
    acquisition = DataAcquisition(client_for(exchange), LiveStore(live), settings.archives, clock)
    orch = Orchestrator(
        settings, clock, market, acquisition=acquisition, db=orch.db, score_override=world.scores
    )
    orch.initialise()
    orch.warm_up()
    for _ in range(4):
        stamp = orch.next_stamp()
        clock.set(orch.due_at(stamp))
        orch.run_cycle(stamp, data_reports=orch.ensure_data(stamp))
    held = set(orch._held_symbols())
    assert held

    exchange.online = False  # the symbol lists of the last cycle are still cached
    stamp += HOUR
    clock.set(orch.deadline(stamp) + HOUR)
    with pytest.raises((DataNotReady, BinanceError)):
        orch.ensure_data(stamp, require=False)

    exchange.online = True
    orch.run_cycle(stamp, "CATCH_UP", orch.ensure_data(stamp, require=False))
    assert set(orch._held_symbols()) == held
    row = orch.db.one("SELECT * FROM ledger WHERE stamp = ?", (iso(stamp),))
    assert row is not None and row["forced_exits"] == 0 and row["prices_missing"] == 0


def test_replay_beyond_the_archives_is_refused_before_writing(world, tmp_path):
    path = tmp_path / "beyond.sqlite3"
    with pytest.raises(ValueError, match="complete_until"):
        run_replay(world.settings, world.start, world.end + HOUR, db_path=path)
    assert not path.exists()


@pytest.mark.parametrize(
    ("first", "last"),
    [(5, 5), (0, 0), (-73, -1), (-73, 5)],
    ids=["last-hour", "first-hour", "warm-up", "all"],
)
def test_replay_with_missing_supplied_scores_is_refused_before_writing(
    world, tmp_path, first, last
):
    path = tmp_path / "scores.sqlite3"
    hours = world.scores.index
    gap = (hours >= world.start + first * HOUR) & (hours <= world.start + last * HOUR)
    with pytest.raises(ValueError, match=iso(world.start + first * HOUR)):
        run_replay(
            world.settings,
            world.start,
            world.start + 6 * HOUR,
            db_path=path,
            score_override=world.scores[~gap],
        )
    assert not path.exists()


def test_replay_without_any_perpetual_price_stops(world, tmp_path):
    """No price for any scored symbol is missing data, not a market without signals."""
    world.settings.archives.perp_1h.clear()
    with pytest.raises(DataNotReady, match="no perpetual price"):
        run_replay(
            world.settings,
            world.start,
            world.start + 6 * HOUR,
            db_path=tmp_path / "no-prices.sqlite3",
            score_override=world.scores,
        )
