"""Data Acquisition: bring the live store up to a target instant and report data quality.

Archives (read-only research data) are complete until `archives.complete_until`; the live store
continues from there. For every dataset the acquirer fetches only what is missing (from the last
stored row, or from the archive end), drops candles that have not closed, deduplicates, and
records gaps, malformed candles, conflicts and freshness. Nothing here decides what the strategy
does with missing data: the strategy chain treats an absent bar exactly as the backtest does.
"""

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from paper_trading.clock import Clock
from paper_trading.market.binance import PERP, SPOT, BinanceClient, BinanceError
from paper_trading.market.store import LiveStore
from paper_trading.settings import ArchiveSources
from paper_trading.states import DataStatus
from quant.nat import not_nat

log = logging.getLogger(__name__)
HOUR = not_nat(pd.Timedelta(hours=1))
DAY = not_nat(pd.Timedelta(days=1))
DEFAULT_FUNDING_INTERVAL_HOURS = 8.0
REGIME_SYMBOLS = ("BTCUSDT", "ETHUSDT")

type Fetch[R] = Callable[[], R]


@dataclass
class DatasetReport:
    dataset: str
    status: DataStatus
    symbols: int = 0
    expected_last: str | None = None
    complete: int = 0
    missing: list = field(default_factory=list)
    failed: list = field(default_factory=list)  # symbols whose request failed
    added_rows: int = 0
    conflicts: int = 0
    errors: list = field(default_factory=list)
    last_timestamp: str | None = None
    lag_seconds: float | None = None
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _iso(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None else pd.Timestamp(ts).isoformat()


class DataAcquisition:
    def __init__(
        self,
        client: BinanceClient,
        store: LiveStore,
        archives: ArchiveSources,
        clock: Clock,
        workers: int = 4,
    ) -> None:
        self.client = client
        self.store = store
        self.archives = archives
        self.archive_end = not_nat(pd.Timestamp(archives.complete_until))
        self.clock = clock
        self.workers = workers
        self._exchange = {}
        self._intervals = None
        self._intervals_at = None

    # ------------------------------------------------------------------ helpers
    def exchange_symbols(self, market: str, max_age: pd.Timedelta | None = None) -> set[str]:
        max_age = 6 * HOUR if max_age is None else max_age
        cached = self._exchange.get(market)
        now = self.clock.now()
        if cached is None or now - cached[0] > max_age:
            self._exchange[market] = (now, set(self.client.exchange_symbols(market)))
        return self._exchange[market][1]

    def funding_interval(self, symbol: str) -> float:
        now = self.clock.now()
        stale = self._intervals_at is None or now - self._intervals_at > 6 * HOUR
        if self._intervals is None or stale:
            self._intervals = self.client.funding_intervals()
            self._intervals_at = now
        return self._intervals.get(symbol, DEFAULT_FUNDING_INTERVAL_HOURS)

    def _start(
        self, kind: str, symbol: str, step: pd.Timedelta, floor: pd.Timestamp | None = None
    ) -> pd.Timestamp:
        last = self.store.last(kind, symbol)
        start = self.archive_end if last is None else last + step
        if floor is not None:
            start = max(start, floor)
        return start

    def _run[R](self, jobs: list[tuple[str, Fetch[R]]]) -> list[tuple[str, R | None, str | None]]:
        results = []
        if not jobs:
            return results
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [(symbol, pool.submit(fn)) for symbol, fn in jobs]
            for symbol, future in futures:
                try:
                    results.append((symbol, future.result(), None))
                except BinanceError as error:
                    results.append((symbol, None, str(error)))
                except Exception as error:  # e.g. an unreadable payload: only this symbol fails
                    log.exception("Fetching %s failed", symbol)
                    results.append((symbol, None, f"{type(error).__name__}: {error}"))
        return results

    # ------------------------------------------------------------------ klines
    def sync_klines(
        self, kind: str, symbols: list[str], end: pd.Timestamp, floor: pd.Timestamp | None = None
    ) -> DatasetReport:
        """Closed candles with open_time < end for `symbols`; returns a DatasetReport."""
        started = time.monotonic()
        market = SPOT if kind.startswith("spot") else PERP
        interval = "1d" if kind == "spot_1d" else "1h"
        step = DAY if interval == "1d" else HOUR
        server_now = self.clock.now()
        report = DatasetReport(kind, "OK", symbols=len(symbols), expected_last=_iso(end - step))

        def job(symbol: str) -> tuple[str, Fetch[tuple[int, int, list[str]]]]:
            def fetch() -> tuple[int, int, list[str]]:
                start = self._start(kind, symbol, step, floor)
                if start >= end:
                    return 0, 0, []
                bars, rejected = self.client.klines(
                    market, symbol, interval, start, end, server_now=server_now
                )
                # The TREND pair clock must not backdate a daily response to request start.
                received_at = self.clock.now() if kind == "spot_1d" else server_now
                return *self.store.append(kind, symbol, bars, received_at), rejected

            return symbol, fetch

        for symbol, result, error in self._run([job(s) for s in symbols]):
            if result is None:
                report.failed.append(symbol)
                report.errors.append(f"{symbol}: {str(error)[:160]}")
                continue
            report.added_rows += result[0]
            report.conflicts += result[1]
            report.errors += [f"{symbol}: {message}" for message in result[2]]
        expected = end - step
        lasts = []
        for symbol in symbols:
            last = self.store.last(kind, symbol)
            if last is not None and last >= expected:
                report.complete += 1
                lasts.append(last)
            else:
                report.missing.append(symbol)
        report.last_timestamp = _iso(max(lasts)) if lasts else None
        report.lag_seconds = (server_now - (expected + step)).total_seconds()
        report.status = self._status(report)
        report.seconds = round(time.monotonic() - started, 2)
        return report

    @staticmethod
    def _status(report: DatasetReport) -> DataStatus:
        if report.symbols == 0:
            return "OK"
        if report.complete == 0:
            return "ERROR" if report.errors else "STALE"
        if report.missing or report.errors or report.conflicts:
            return "DEGRADED"
        return "OK"

    # ------------------------------------------------------------------ funding
    def sync_funding(
        self, symbols: list[str], end: pd.Timestamp, floor: pd.Timestamp
    ) -> DatasetReport:
        started = time.monotonic()
        server_now = self.clock.now()
        report = DatasetReport("funding", "OK", symbols=len(symbols), expected_last=_iso(end))

        def job(symbol: str) -> tuple[str, Fetch[tuple[int, int]]]:
            def fetch() -> tuple[int, int]:
                last = self.store.last("funding", symbol)
                start = (
                    floor
                    if last is None
                    else max(not_nat(last + pd.Timedelta(milliseconds=1)), floor)
                )
                if start >= end:
                    return 0, 0
                rows = self.client.funding_history(symbol, start, end)
                rows["funding_interval_hours"] = self.funding_interval(symbol)
                return self.store.append(
                    "funding",
                    symbol,
                    rows[["funding_interval_hours", "last_funding_rate"]],
                    server_now,
                )

            return symbol, fetch

        for symbol, result, error in self._run([job(s) for s in symbols]):
            if result is None:
                report.failed.append(symbol)
                report.errors.append(f"{symbol}: {str(error)[:160]}")
                continue
            report.added_rows += result[0]
            report.conflicts += result[1]
        lasts = [self.store.last("funding", s) for s in symbols]
        report.complete = sum(1 for x in lasts if x is not None)
        report.missing = [s for s, x in zip(symbols, lasts, strict=True) if x is None]
        known = [x for x in lasts if x is not None]
        report.last_timestamp = _iso(max(known)) if known else None
        report.status = self._status(report)
        report.seconds = round(time.monotonic() - started, 2)
        return report

    # ------------------------------------------------------------------ metrics
    def archive_metrics_day(self, symbol: str, day: pd.Timestamp) -> bool:
        for directory in self.archives.metrics:
            if (Path(directory) / symbol / f"{symbol}-metrics-{day:%Y-%m-%d}.zip").is_file():
                return True
        return False

    def sync_metrics(self, first_day: pd.Timestamp, last_day: pd.Timestamp) -> DatasetReport:
        """Vision daily metrics archives for days [first_day, last_day] not held yet."""
        started = time.monotonic()
        report = DatasetReport(
            "metrics", "OK", symbols=len(REGIME_SYMBOLS), expected_last=_iso(last_day)
        )
        days = pd.date_range(
            pd.Timestamp(first_day).floor("D"), pd.Timestamp(last_day).floor("D"), freq="D"
        )
        latest = {}
        for symbol in REGIME_SYMBOLS:
            for day in days:
                if self.archive_metrics_day(symbol, day) or self.store.has_metrics(symbol, day):
                    latest[symbol] = day
                    continue
                try:
                    result = self.client.vision_metrics(symbol, day)
                except Exception as error:  # including a corrupt archive: requested again later
                    log.warning("Metrics of %s for %s failed: %s", symbol, day.date(), error)
                    report.errors.append(f"{symbol} {day.date()}: {type(error).__name__}: {error}")
                    break
                if result is None:
                    report.missing.append(f"{symbol}:{day.date()}")
                    break  # later days cannot be published before this one
                self.store.save_metrics(symbol, day, result[0])
                report.added_rows += len(result[1])
                latest[symbol] = day
        report.complete = (
            sum(1 for s in REGIME_SYMBOLS if latest.get(s) is not None and latest[s] >= days[-1])
            if len(days)
            else 2
        )
        known = [d for d in latest.values() if d is not None]
        report.last_timestamp = _iso(min(known)) if known else None
        if len(days):
            report.lag_seconds = (self.clock.now() - (days[-1] + DAY)).total_seconds()
        report.status = self._status(report)
        report.seconds = round(time.monotonic() - started, 2)
        return report
