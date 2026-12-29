"""Binance client (fake HTTP session), live store and data acquisition — no network."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import requests
from paper_trading.clock import ManualClock
from paper_trading.market.acquisition import DataAcquisition
from paper_trading.market.binance import BinanceClient, BinanceError, SchemaError, validate_klines
from paper_trading.market.sources import METRIC_FIELDS
from paper_trading.market.store import LiveStore
from paper_trading.settings import ArchiveSources, BinanceSettings

from quant.nat import not_nat

H = 3_600_000
T0 = int(pd.Timestamp("2026-11-01", tz="UTC").value // 1_000_000)


METRICS_HEADER = ",".join(METRIC_FIELDS) + "\n"


class Response:
    def __init__(self, status=200, payload=None, headers=None, content=b""):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.content = content
        self.text = "" if payload is None else str(payload)

    def json(self):
        return self._payload


class FakeBinance:
    """Serves hourly klines and funding from a deterministic series; scripted failures first."""

    def __init__(self, hours=3000, now_ms=None, script=(), weight=10, unknown=(), bad_price=()):
        self.headers = {}
        self.calls = []
        self.script = list(script)
        self.weight = weight
        self.unknown = set(unknown)
        self.bad_price = set(bad_price)  # (symbol, open_ms) served with a negative close
        self.now_ms = now_ms if now_ms is not None else T0 + hours * H + 10 * 60_000
        self.hours = hours

    def bar(self, symbol, open_ms):
        price = 100.0 + (open_ms - T0) / H * 0.01 + (hash(symbol) % 7)
        return [
            open_ms,
            f"{price}",
            f"{price + 1}",
            f"{price - 1}",
            "-1" if (symbol, open_ms) in self.bad_price else f"{price + 0.5}",
            "10",
            open_ms + H - 1,
            "1000",
            5,
            "4",
            "400",
            "0",
        ]

    def get(self, url, params=None, timeout=None):
        params = params or {}
        self.calls.append((url, dict(params)))
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if params and params.get("symbol") in self.unknown:
            return Response(400, {"code": -1121, "msg": "Invalid symbol."})
        headers = {"X-MBX-USED-WEIGHT-1M": str(self.weight)}
        if url.endswith("/klines"):
            start, end, limit = params["startTime"], params["endTime"], params["limit"]
            last_open = self.now_ms - (
                self.now_ms % H
            )  # the in-progress candle is served too, like Binance
            opens = range(start - start % H + (H if start % H else 0), min(end, last_open) + 1, H)
            return Response(
                200, [self.bar(params["symbol"], o) for o in list(opens)[:limit]], headers
            )
        if url.endswith("/fundingRate"):
            start, end = params["startTime"], params["endTime"]
            times = [t for t in range(T0, self.now_ms, 8 * H) if start <= t + 1 <= end][
                : params["limit"]
            ]
            return Response(
                200,
                [
                    {
                        "symbol": params["symbol"],
                        "fundingTime": t + 1,
                        "fundingRate": "0.0001",
                        "markPrice": "1",
                    }
                    for t in times
                ],
                headers,
            )
        if url.endswith("/exchangeInfo"):
            return Response(
                200,
                {
                    "symbols": [
                        {
                            "symbol": s,
                            "quoteAsset": "USDT",
                            "status": "TRADING",
                            "contractType": "PERPETUAL",
                        }
                        for s in ("AAAUSDT", "BBBUSDT")
                    ]
                },
                headers,
            )
        if url.endswith("/fundingInfo"):
            return Response(200, [{"symbol": "BBBUSDT", "fundingIntervalHours": 4}], headers)
        if url.endswith(".zip"):
            if "2026-11-03" in url:
                return Response(404)
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as z:
                z.writestr("m.csv", METRICS_HEADER + "2026-11-01 00:05:00,BTCUSDT,1,1,1,1,1,1\n")
            return Response(200, content=buffer.getvalue())
        return Response(404)


def client_for(fake, sleeps=None, **overrides):
    settings = BinanceSettings(backoff_seconds=0.01, max_retries=3, **overrides)
    sleeps = sleeps if sleeps is not None else []
    return BinanceClient(settings, session=fake, sleep=sleeps.append)


# ---------------------------------------------------------------------- client
def test_klines_paginate_and_drop_the_open_candle():
    fake = FakeBinance(hours=2500)
    client = client_for(fake)
    now = pd.Timestamp(fake.now_ms, unit="ms", tz="UTC")
    bars, rejected = client.klines(
        "perp",
        "AAAUSDT",
        "1h",
        pd.Timestamp(T0, unit="ms", tz="UTC"),
        now.ceil("h") + pd.Timedelta(hours=1),
        server_now=now,
    )
    kline_calls = [c for c in fake.calls if c[0].endswith("/klines")]
    assert rejected == []
    assert len(kline_calls) == 2  # 1500 + 1000 rows (perp limit 1500)
    assert len(bars) == 2500 and bars.index.is_monotonic_increasing and bars.index.is_unique
    assert bars.index[-1] == now.floor("h") - pd.Timedelta(
        hours=1
    )  # the running candle is not stored
    assert bars.index.unit == "ms" and str(bars.index.tz) == "UTC"
    assert list(bars.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trades_count",
        "taker_buy_base_vol",
        "taker_buy_quote_vol",
    ]


def test_retries_429_and_5xx_with_backoff_then_succeed():
    sleeps = []
    fake = FakeBinance(
        script=[
            Response(429, headers={"Retry-After": "2"}),
            Response(503),
            requests.Timeout("slow"),
        ]
    )
    client = client_for(fake, sleeps)
    assert client.server_time is not None
    response = client.get("perp", "/fapi/v1/exchangeInfo")
    assert response.status_code == 200
    assert client.stats.retries == 3 and len(sleeps) == 3
    assert sleeps[0] >= 2.0  # Retry-After honoured
    assert sleeps[2] > sleeps[1]  # exponential


def test_gives_up_after_bounded_retries():
    fake = FakeBinance(script=[Response(500)] * 10)
    client = client_for(fake)
    with pytest.raises(BinanceError, match="giving up after 4 attempts"):
        client.get("spot", "/api/v3/time")
    assert len(fake.calls) == 4


def test_client_errors_are_not_retried():
    fake = FakeBinance(unknown={"NOPEUSDT"})
    client = client_for(fake)
    with pytest.raises(BinanceError, match="HTTP 400"):
        client.klines(
            "spot",
            "NOPEUSDT",
            "1h",
            pd.Timestamp(T0, unit="ms", tz="UTC"),
            pd.Timestamp(T0 + 5 * H, unit="ms", tz="UTC"),
        )
    assert len(fake.calls) == 1


def test_throttles_near_the_weight_budget():
    sleeps = []
    fake = FakeBinance(weight=1190)  # perp budget = 2400 * 0.5
    client = client_for(fake, sleeps)
    client.get("perp", "/fapi/v1/exchangeInfo", weight=1)
    client.get("perp", "/fapi/v1/exchangeInfo", weight=20)
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 60.5 and client.stats.throttled_seconds > 0


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (lambda row: [row[0] + 1, *row[1:]], "open_time"),
        (lambda row: [*row[:6], row[6] + 1, *row[7:]], "close_time"),
        (lambda row: [*row[:6], row[0] - 1, *row[7:]], "close_time"),
        (lambda row: [*row[:4], "-1", *row[5:]], "price"),
        (lambda row: [*row[:4], "nan", *row[5:]], "price"),
    ],
)
def test_malformed_kline_is_skipped_without_losing_its_neighbours(bad, reason):
    rows = [FakeBinance().bar("X", T0 + i * H) for i in range(3)]
    bars, rejected = validate_klines([rows[0], bad(rows[1]), rows[2]], "X", H)
    assert list(pd.DatetimeIndex(bars.index).asi8) == [T0, T0 + 2 * H]
    assert len(rejected) == 1 and reason in rejected[0] and "2026-11-01T01:00" in rejected[0]


def test_candle_shortened_by_a_trading_halt_is_kept_once_its_hour_is_over():
    """Binance ends the candle at the halt; the Vision archives behind the backtests keep it."""
    row = FakeBinance().bar("X", T0)
    row[6] = T0 + H // 2 - 1
    during = not_nat(pd.Timestamp(T0 + H - 1, unit="ms", tz="UTC"))
    bars, rejected = validate_klines([row], "X", H, server_now=during)
    assert bars.empty and rejected == []
    bars, rejected = validate_klines(
        [row], "X", H, server_now=not_nat(during + pd.Timedelta(milliseconds=1))
    )
    assert bars.close.tolist() == [float(row[4])] and rejected == []


def test_duplicate_klines_are_collapsed():
    row = FakeBinance().bar("X", T0)
    bars, rejected = validate_klines([row, row], "X", H)
    assert len(bars) == 1 and rejected == []


def test_unparseable_klines_are_a_schema_error():
    row = FakeBinance().bar("X", T0)
    with pytest.raises(SchemaError, match="klines X"):
        validate_klines([[*row[:4], "n/a", *row[5:]]], "X", H)


def test_funding_history_and_vision_metrics():
    fake = FakeBinance(hours=100)
    client = client_for(fake)
    rows = client.funding_history(
        "AAAUSDT",
        pd.Timestamp(T0, unit="ms", tz="UTC"),
        pd.Timestamp(fake.now_ms, unit="ms", tz="UTC"),
    )
    assert (
        len(rows) == 13
        and rows.index.name == "calc_time"
        and (rows.last_funding_rate == 1e-4).all()
    )
    content, frame = client.vision_metrics("BTCUSDT", "2026-11-01")
    assert content[:2] == b"PK" and len(frame) == 1
    assert client.vision_metrics("BTCUSDT", "2026-11-03") is None


# ---------------------------------------------------------------------- store
def _bars(start, n, shift=0.0):
    index = pd.DatetimeIndex(
        pd.date_range(start, periods=n, freq="h", tz="UTC").as_unit("ms"), name="open_time"
    )
    return pd.DataFrame({"close": np.arange(n, dtype=float) + shift}, index=index)


def test_store_is_append_only_and_counts_conflicts(tmp_path):
    store = LiveStore(tmp_path)
    now = not_nat(pd.Timestamp("2026-11-02", tz="UTC"))
    assert store.append("perp_1h", "AAAUSDT", _bars("2026-11-01", 5), now) == (5, 0)
    assert store.append("perp_1h", "AAAUSDT", _bars("2026-11-01", 5), now) == (
        0,
        0,
    )  # duplicates ignored
    added, conflicts = store.append(
        "perp_1h", "AAAUSDT", _bars("2026-11-01 03:00", 4, shift=100.0), now
    )
    assert (added, conflicts) == (
        2,
        2,
    )  # 2 new rows; 2 overlapping rows differ: kept as first received
    frame = store.read("perp_1h", "AAAUSDT")
    assert frame is not None
    assert len(frame) == 7 and frame.close.iloc[3] == 3.0 and frame.index.is_monotonic_increasing
    assert "received_at" in frame and not list(tmp_path.rglob("*.tmp"))
    assert store.last("perp_1h", "AAAUSDT") == pd.Timestamp("2026-11-01 06:00", tz="UTC")


# ---------------------------------------------------------------------- acquisition
def test_daily_receipt_follows_response_across_month_boundary(tmp_path):
    end = not_nat(pd.Timestamp("2026-12-01", tz="UTC"))
    clock = ManualClock(end)

    class DelayedDailyClient(BinanceClient):
        def klines(self, market, symbol, interval, start, end, server_now=None):
            clock.advance("3s")
            bars = pd.DataFrame(
                {"close": [2.0], "quote_volume": [1e6]}, index=pd.DatetimeIndex([start])
            )
            return bars, []

    store = LiveStore(tmp_path)
    archives = ArchiveSources(complete_until="2026-11-30T00:00:00Z")
    acq = DataAcquisition(DelayedDailyClient(BinanceSettings()), store, archives, clock)
    report = acq.sync_klines("spot_1d", ["XDOWNUSDT"], end)
    assert report.added_rows == 1
    bars = store.read("spot_1d", "XDOWNUSDT")
    assert bars is not None
    assert bars.received_at.iloc[0] == pd.Timestamp("2026-12-01T00:00:03Z")


def test_acquisition_incremental_sync_and_quality(tmp_path):
    fake = FakeBinance(hours=48, unknown={"BADUSDT"})
    clock = ManualClock(not_nat(pd.Timestamp(fake.now_ms, unit="ms", tz="UTC")))
    archives = ArchiveSources(
        spot_1d=[],
        spot_1h=[],
        perp_1h=[],
        funding=[],
        metrics=[],
        complete_until="2026-11-01T00:00:00Z",
    )
    acq = DataAcquisition(client_for(fake), LiveStore(tmp_path), archives, clock, workers=2)
    end = clock.now().floor("h")
    report = acq.sync_klines("perp_1h", ["AAAUSDT", "BBBUSDT"], end)
    assert report.status == "OK" and report.complete == 2 and report.added_rows == 2 * 48
    again = acq.sync_klines("perp_1h", ["AAAUSDT", "BBBUSDT"], end)
    assert again.added_rows == 0 and again.status == "OK"
    bad = acq.sync_klines("perp_1h", ["AAAUSDT", "BADUSDT"], end)
    assert bad.status == "DEGRADED" and bad.missing == ["BADUSDT"] and bad.errors
    late = acq.sync_klines("perp_1h", ["AAAUSDT"], not_nat(end + pd.Timedelta(hours=2)))
    assert late.status == "STALE" and late.missing == ["AAAUSDT"]
    funding = acq.sync_funding(
        ["AAAUSDT", "BBBUSDT"], clock.now(), floor=not_nat(pd.Timestamp("2026-11-01", tz="UTC"))
    )
    assert funding.status == "OK" and funding.added_rows == 2 * 7  # settlements at 0, 8, ..., 48 h
    stored = LiveStore(tmp_path).read("funding", "BBBUSDT")
    default = LiveStore(tmp_path).read("funding", "AAAUSDT")
    assert stored is not None and default is not None
    assert (stored.funding_interval_hours == 4.0).all()  # from fundingInfo; default 8 h otherwise
    assert (default.funding_interval_hours == 8.0).all()
    metrics = acq.sync_metrics(
        not_nat(pd.Timestamp("2026-11-01", tz="UTC")), not_nat(pd.Timestamp("2026-11-04", tz="UTC"))
    )
    assert metrics.status == "STALE" or metrics.status == "DEGRADED"
    assert any(m.endswith("2026-11-03") for m in metrics.missing)
    assert LiveStore(tmp_path).has_metrics("BTCUSDT", not_nat(pd.Timestamp("2026-11-02")))
    assert not LiveStore(tmp_path).has_metrics(
        "BTCUSDT", not_nat(pd.Timestamp("2026-11-04"))
    )  # never past an unpublished day


def test_malformed_candle_does_not_block_its_symbol(tmp_path):
    fake = FakeBinance(hours=5, bad_price={("AAAUSDT", T0 + 2 * H)})
    clock = ManualClock(not_nat(pd.Timestamp(fake.now_ms, unit="ms", tz="UTC")))
    archives = ArchiveSources(complete_until="2026-11-01T00:00:00Z")
    store = LiveStore(tmp_path)
    acq = DataAcquisition(client_for(fake), store, archives, clock)
    end = clock.now().floor("h")
    report = acq.sync_klines("spot_1h", ["AAAUSDT", "BBBUSDT"], end)
    stored = store.read("spot_1h", "AAAUSDT")
    assert stored is not None
    assert [pd.Timestamp(t).hour for t in stored.index] == [0, 1, 3, 4]
    assert report.complete == 2 and report.missing == []
    assert report.status == "DEGRADED"
    assert len(report.errors) == 1
    assert "AAAUSDT" in report.errors[0] and "2026-11-01T02:00" in report.errors[0]
    # The next cycle starts after the last stored candle, so the bad one is reported once.
    fake.now_ms += H
    clock.advance("1h")
    later = acq.sync_klines("spot_1h", ["AAAUSDT", "BBBUSDT"], not_nat(end + pd.Timedelta(hours=1)))
    assert later.status == "OK" and later.errors == [] and later.added_rows == 2


def test_as_of_guard_refuses_reads_past_the_clock(world):
    """The data layer itself refuses to observe anything later than the controlled clock."""
    from paper_trading.market.reader import MarketReader
    from paper_trading.market.sources import DirectoryMarketData, FutureReadError

    now = world.start + pd.Timedelta(hours=5)
    market = DirectoryMarketData(world.settings.archives, as_of=lambda: now)
    reader = MarketReader(market)
    symbols = list(world.symbols[:3])
    # the candle opened at now - 1h closed at `now`: observable
    seen = reader.perp_closes(symbols, [now - pd.Timedelta(hours=1)])
    assert seen.notna().all().all()
    with pytest.raises(FutureReadError):
        reader.perp_closes(symbols, [now])  # closes at now + 1h: not yet observable
    # spot vol multipliers for bar `stamp` read spot bars up to `stamp - 2h` (closes at `stamp - 1h`).
    stamp_ok = now + pd.Timedelta(hours=1)
    mult = reader.spot_vol_multipliers(stamp_ok, symbols)
    assert len(mult) == len(symbols) and (mult > 0).all() and (mult != 1.0).any()
    with pytest.raises(FutureReadError):
        reader.spot_vol_multipliers(now + pd.Timedelta(hours=2), symbols)
    with pytest.raises(FutureReadError):
        market.metrics_snapshots(
            symbols[0], now - pd.Timedelta(hours=2), now + pd.Timedelta(minutes=5)
        )
    unguarded = MarketReader(DirectoryMarketData(world.settings.archives))
    assert unguarded.perp_closes(symbols, [now]).shape == (1, 3)  # no guard outside replay/tests


def test_market_reader_masks_malformed_ohlc_and_reloads_live_updates(tmp_path):
    from paper_trading.market.reader import MarketReader
    from paper_trading.market.sources import DirectoryMarketData

    archive_spot = tmp_path / "archive_spot"
    live_dir = tmp_path / "live"
    live_spot = live_dir / "spot_1h"
    archive_spot.mkdir(parents=True)
    live_spot.mkdir(parents=True)

    stamps = pd.date_range("2026-11-01", periods=3, freq="h", tz="UTC").as_unit("ms")
    pd.DataFrame(
        {
            "open": [10.0, -1.0, 12.0],
            "high": [11.0, 11.0, 13.0],
            "low": [9.0, 9.0, 11.0],
            "close": [10.5, 10.5, 12.5],
        },
        index=pd.DatetimeIndex(stamps, name="open_time"),
    ).to_parquet(archive_spot / "AAAUSDT.parquet")

    archives = ArchiveSources(
        spot_1d=[], spot_1h=[str(archive_spot)], perp_1h=[], funding=[], metrics=[]
    )
    reader = MarketReader(DirectoryMarketData(archives, live_dir=live_dir))
    first = reader.spot_closes([stamps[2], stamps[0], stamps[1]], symbols=["AAAUSDT"])
    assert first.loc[stamps[0], "AAAUSDT"] == pytest.approx(10.5)
    assert np.isnan(first.loc[stamps[1], "AAAUSDT"])  # non-positive open masks entire bar
    assert first.loc[stamps[2], "AAAUSDT"] == pytest.approx(12.5)

    # New hour added in live store is picked up automatically via mtime invalidation.
    extra = stamps[-1] + pd.Timedelta(hours=1)
    pd.DataFrame(
        {"open": [13.0], "high": [14.0], "low": [12.0], "close": [13.5]},
        index=pd.DatetimeIndex([extra], name="open_time"),
    ).to_parquet(live_spot / "AAAUSDT.parquet")
    updated = reader.spot_closes([extra], symbols=["AAAUSDT"])
    assert updated.loc[extra, "AAAUSDT"] == pytest.approx(13.5)


def test_ensure_data_syncs_full_spot_market_and_guards_incomplete_source(world, tmp_path):
    from paper_trading.engine.orchestrator import DataNotReady
    from paper_trading.market.acquisition import DatasetReport

    from tests.conftest import make_orchestrator

    class RecordingAcquisition:
        def __init__(self, listed, complete_override=None):
            self.listed = set(listed)
            self.complete_override = complete_override
            self.calls = []

        def exchange_symbols(self, market):
            return set(self.listed) if market == "spot" else set(world.symbols)

        def sync_klines(self, kind, symbols, end, floor=None):
            self.calls.append((kind, list(symbols), end, floor))
            complete = (
                self.complete_override
                if kind == "spot_1h" and self.complete_override is not None
                else len(symbols)
            )
            return DatasetReport(kind, "OK", symbols=len(symbols), complete=complete)

        def sync_funding(self, symbols, end, floor):
            return DatasetReport("funding", "OK", symbols=len(symbols), complete=len(symbols))

        def sync_metrics(self, first_day, last_day):
            return DatasetReport("metrics", "OK", symbols=2, complete=2)

    extra_market = [f"EXTRA{i:02d}USDT" for i in range(10)]
    all_spot = list(world.symbols) + extra_market
    acq = RecordingAcquisition(all_spot)
    orch, _ = make_orchestrator(world, db_path=tmp_path / "a.sqlite3")
    orch.acquisition = acq
    orch.initialise()
    stamp = world.start
    early = stamp - pd.Timedelta(hours=73)
    orch.ensure_data(stamp, require=True, start_stamp=early)
    spot_call = next(c for c in acq.calls if c[0] == "spot_1h")
    assert spot_call[1] == sorted(all_spot)  # includes non-universe spot pairs for vol median
    assert spot_call[3] == early - pd.Timedelta(hours=910)

    # Incomplete spot source (< 80% complete) must raise DataNotReady even if >= min_cross_section.
    orch.acquisition = RecordingAcquisition(all_spot, complete_override=20)
    with pytest.raises(DataNotReady, match="spot 1h complete"):
        orch.ensure_data(stamp, require=True)


def test_spot_vol_multipliers_archive_to_live_transition_matches_batch_and_is_causal(tmp_path):
    from paper_trading.market.reader import MarketReader
    from paper_trading.market.sources import DirectoryMarketData

    from quant.no_trade_band import spot_vol_multipliers

    archive_spot = tmp_path / "archive_spot"
    live_dir = tmp_path / "live"
    live_spot = live_dir / "spot_1h"
    archive_spot.mkdir(parents=True)
    live_spot.mkdir(parents=True)

    rng = np.random.default_rng(7)
    stamps = pd.date_range("2026-10-20 00:00", periods=260, freq="h", tz="UTC").as_unit("ms")
    cutoff = pd.Timestamp("2026-10-26 00:00", tz="UTC")
    symbols = [f"M{i:02d}USDT" for i in range(12)]
    full_closes = {}
    for i, sym in enumerate(symbols):
        vol = 0.005 + 0.004 * (i % 5)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, size=len(stamps))))
        frame = pd.DataFrame(
            {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close},
            index=pd.DatetimeIndex(stamps, name="open_time"),
        )
        full_closes[sym] = close
        frame.loc[frame.index < cutoff].to_parquet(archive_spot / f"{sym}.parquet")
        frame.loc[frame.index >= cutoff].to_parquet(live_spot / f"{sym}.parquet")

    batch_panel = pd.DataFrame(full_closes, index=stamps)
    archives = ArchiveSources(
        spot_1d=[], spot_1h=[str(archive_spot)], perp_1h=[], funding=[], metrics=[]
    )
    reader = MarketReader(DirectoryMarketData(archives, live_dir=live_dir))

    # Check across the archive->live boundary: pure archive, split window, and pure live.
    query_stamps = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-10-27 12:00", tz="UTC"),
            pd.Timestamp("2026-10-28 00:00", tz="UTC"),
            pd.Timestamp("2026-10-29 06:00", tz="UTC"),
        ]
    )
    target = symbols[:4]
    expected = spot_vol_multipliers(batch_panel, query_stamps, target)
    for stamp in query_stamps:
        got = reader.spot_vol_multipliers(stamp, target)
        pd.testing.assert_series_equal(
            got, expected.loc[stamp], check_names=False, check_exact=True
        )

    # Prefix invariance: mutating future live bars after stamp - 2h cannot change stamp's multiplier.
    probe = query_stamps[0]
    before = reader.spot_vol_multipliers(probe, target)
    for sym in symbols:
        p = live_spot / f"{sym}.parquet"
        df = pd.read_parquet(p)
        future = df.index > probe - pd.Timedelta(hours=2)
        df.loc[future, ["open", "high", "low", "close"]] *= 9.0
        df.to_parquet(p)
    after = reader.spot_vol_multipliers(probe, target)
    pd.testing.assert_series_equal(after, before, check_exact=True)


def test_failed_requests_are_reported_apart_from_missing_candles(tmp_path):
    fake = FakeBinance(hours=5, unknown={"BADUSDT"})
    clock = ManualClock(not_nat(pd.Timestamp(fake.now_ms, unit="ms", tz="UTC")))
    archives = ArchiveSources(complete_until="2026-11-01T00:00:00Z")
    acq = DataAcquisition(client_for(fake), LiveStore(tmp_path), archives, clock)
    end = not_nat(clock.now().floor("h") + pd.Timedelta(hours=1))
    report = acq.sync_klines("perp_1h", ["AAAUSDT", "BADUSDT"], end)
    assert report.missing == ["AAAUSDT", "BADUSDT"]  # AAAUSDT answered, its candle is still open
    assert report.failed == ["BADUSDT"]


@pytest.mark.parametrize(
    "payload", [[[]], [["x", *["1"] * 11]], [None]], ids=["empty-row", "text-time", "null-row"]
)
def test_unreadable_payload_fails_only_its_own_symbol(tmp_path, payload):
    fake = FakeBinance(hours=5, script=[Response(200, payload)])
    clock = ManualClock(not_nat(pd.Timestamp(fake.now_ms, unit="ms", tz="UTC")))
    archives = ArchiveSources(complete_until="2026-11-01T00:00:00Z")
    acq = DataAcquisition(client_for(fake), LiveStore(tmp_path), archives, clock, workers=1)
    report = acq.sync_klines("spot_1h", ["AAAUSDT", "BBBUSDT"], clock.now().floor("h"))
    assert report.failed == ["AAAUSDT"] and report.complete == 1


def _zipped(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("m.csv", text)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "content",
    [b"not a zip", _zipped("no_timestamp,wrong_name\n1,2\n"), _zipped(METRICS_HEADER)],
    ids=["not-a-zip", "other-columns", "no-rows"],
)
def test_corrupt_metrics_archive_is_reported_and_requested_again(tmp_path, content):
    fake = FakeBinance(script=[Response(200, content=content)])
    clock = ManualClock(not_nat(pd.Timestamp("2026-11-03", tz="UTC")))
    archives = ArchiveSources(complete_until="2026-11-01T00:00:00Z", metrics=[])
    store = LiveStore(tmp_path)
    acq = DataAcquisition(client_for(fake), store, archives, clock)
    day = not_nat(pd.Timestamp("2026-11-01", tz="UTC"))
    report = acq.sync_metrics(day, day)
    assert report.status == "DEGRADED" and "BTCUSDT 2026-11-01" in report.errors[0]
    assert not store.has_metrics("BTCUSDT", day)
    assert acq.sync_metrics(day, day).status == "OK" and store.has_metrics("BTCUSDT", day)
