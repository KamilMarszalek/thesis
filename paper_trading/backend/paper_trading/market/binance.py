"""Binance public market data client (read-only, unauthenticated).

Only public GET endpoints are used; the client has no API keys, signs nothing and has no code
path that could place an order. It provides:

* weight-aware throttling: the `X-MBX-USED-WEIGHT-1M` header returned by Binance is tracked and
  the client sleeps until the next minute before it would exceed a configured fraction of the
  limit;
* bounded retries with exponential backoff and jitter on timeouts, connection errors, HTTP 5xx,
  418 and 429 (honouring `Retry-After`);
* pagination of klines and funding history by time;
* validation of every row: candles whose interval is not over yet are dropped, malformed candles
  are skipped one by one and returned as `rejected` messages.
"""

import io
import logging
import random
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import requests

from paper_trading.clock import Clock
from paper_trading.market.sources import METRIC_FIELDS
from paper_trading.settings import BinanceSettings
from quant.nat import not_nat

log = logging.getLogger(__name__)

SPOT = "spot"
PERP = "perp"
KLINE_FIELDS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]
FLOAT_FIELDS = [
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
INTERVAL_MS = {"1h": 3_600_000, "1d": 86_400_000}
WEIGHT_LIMIT = {SPOT: 6000, PERP: 2400}


class BinanceError(RuntimeError):
    pass


class SchemaError(BinanceError):
    pass


@dataclass
class CallStats:
    requests: int = 0
    retries: int = 0
    throttled_seconds: float = 0.0
    last_weight: dict[str, int] = field(default_factory=dict)  # market -> used weight
    errors: int = 0


class BinanceClient:
    def __init__(
        self,
        settings: BinanceSettings,
        session: requests.Session | None = None,
        clock: Clock | None = None,
        sleep: Callable[[float], object] = time.sleep,
    ) -> None:
        self.s = settings
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = settings.user_agent
        self.clock = clock
        self.sleep = sleep
        self.lock = threading.Lock()
        self.stats = CallStats(last_weight={SPOT: 0, PERP: 0})
        self._minute = {SPOT: None, PERP: None}

    # ------------------------------------------------------------------ transport
    def _base(self, market: str) -> str:
        return self.s.spot_base if market == SPOT else self.s.futures_base

    def _throttle(self, market: str, weight: int) -> None:
        budget = WEIGHT_LIMIT[market] * self.s.weight_budget_fraction
        now = time.time()
        minute = int(now // 60)
        if self._minute[market] != minute:
            self._minute[market] = minute
            self.stats.last_weight[market] = 0
        if self.stats.last_weight[market] + weight > budget:
            wait = 60 - (now % 60) + 0.5
            log.info(
                "Binance %s weight %s near budget %s, waiting %.1fs",
                market,
                self.stats.last_weight[market],
                budget,
                wait,
            )
            self.stats.throttled_seconds += wait
            self.sleep(wait)
            self._minute[market] = int(time.time() // 60)
            self.stats.last_weight[market] = 0

    def get(
        self,
        market: str,
        path: str,
        params: dict[str, str | int] | None = None,
        weight: int = 1,
        base: str | None = None,
    ) -> requests.Response:
        url = (base or self._base(market)) + path
        attempt = 0
        while True:
            with self.lock:
                self._throttle(market, weight)
                self.stats.requests += 1
            try:
                response = self.session.get(url, params=params, timeout=self.s.timeout_seconds)
            except (requests.Timeout, requests.ConnectionError) as error:
                reason = f"{type(error).__name__}: {error}"
                retry_after = None
            else:
                used = response.headers.get("X-MBX-USED-WEIGHT-1M") or response.headers.get(
                    "x-mbx-used-weight-1m"
                )
                if used is not None:
                    with self.lock:
                        self.stats.last_weight[market] = int(used)
                        self._minute[market] = int(time.time() // 60)
                if response.status_code == 200:
                    return response
                reason = f"HTTP {response.status_code}: {response.text[:200]}"
                retry_after = response.headers.get("Retry-After")
                if response.status_code not in (418, 429) and response.status_code < 500:
                    self.stats.errors += 1
                    raise BinanceError(f"{url} {params}: {reason}")
            attempt += 1
            if attempt > self.s.max_retries:
                self.stats.errors += 1
                raise BinanceError(f"{url} {params}: giving up after {attempt} attempts ({reason})")
            delay = self.s.backoff_seconds * 2 ** (attempt - 1) * (1 + 0.25 * random.random())
            if retry_after is not None:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            self.stats.retries += 1
            log.warning(
                "Binance retry %s/%s in %.1fs: %s", attempt, self.s.max_retries, delay, reason
            )
            self.sleep(delay)

    # ------------------------------------------------------------------ endpoints
    def server_time(self, market: str = SPOT) -> pd.Timestamp:
        path = "/api/v3/time" if market == SPOT else "/fapi/v1/time"
        server_ms = self.get(market, path).json()["serverTime"]
        return not_nat(pd.Timestamp(server_ms, unit="ms", tz="UTC"))

    def exchange_symbols(self, market: str) -> list[str]:
        """Symbols currently TRADING with quote USDT (spot) or USDT-margined perpetuals."""
        if market == SPOT:
            data = self.get(SPOT, "/api/v3/exchangeInfo", {"permissions": "SPOT"}, weight=20).json()
            return sorted(
                s["symbol"]
                for s in data["symbols"]
                if s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"
            )
        data = self.get(PERP, "/fapi/v1/exchangeInfo", weight=1).json()
        return sorted(
            s["symbol"]
            for s in data["symbols"]
            if s.get("quoteAsset") == "USDT"
            and s.get("contractType") == "PERPETUAL"
            and s.get("status") == "TRADING"
        )

    def klines(
        self,
        market: str,
        symbol: str,
        interval: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        server_now: pd.Timestamp | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Closed candles with open_time in [start, end), paginated; see `validate_klines`."""
        step = INTERVAL_MS[interval]
        path = "/api/v3/klines" if market == SPOT else "/fapi/v1/klines"
        limit = 1000 if market == SPOT else 1500
        cursor = int(pd.Timestamp(start).value // 1_000_000)
        stop = int(pd.Timestamp(end).value // 1_000_000)
        rows = []
        while cursor < stop:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": stop - 1,
                "limit": limit,
            }
            weight = 2 if market == SPOT else 5
            batch = self.get(market, path, params, weight=weight).json()
            if not isinstance(batch, list):
                raise SchemaError(f"klines {symbol}: unexpected payload {str(batch)[:200]}")
            if not batch:
                break
            rows.extend(batch)
            last_open = int(batch[-1][0])
            if last_open + step <= cursor:
                raise SchemaError(f"klines {symbol}: pagination did not advance")
            cursor = last_open + step
            if len(batch) < limit:
                break
        return validate_klines(rows, symbol, step, server_now)

    def funding_history(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Settled funding events with calc_time in [start, end): index calc_time; last_funding_rate."""
        cursor = int(pd.Timestamp(start).value // 1_000_000)
        stop = int(pd.Timestamp(end).value // 1_000_000)
        rows = []
        while cursor < stop:
            params = {"symbol": symbol, "startTime": cursor, "endTime": stop - 1, "limit": 1000}
            batch = self.get(PERP, "/fapi/v1/fundingRate", params, weight=1).json()
            if not isinstance(batch, list):
                raise SchemaError(f"fundingRate {symbol}: unexpected payload {str(batch)[:200]}")
            if not batch:
                break
            rows.extend(batch)
            last = int(batch[-1]["fundingTime"])
            if last + 1 <= cursor:
                raise SchemaError(f"fundingRate {symbol}: pagination did not advance")
            cursor = last + 1
            if len(batch) < 1000:
                break
        return validate_funding(rows, symbol)

    def funding_intervals(self) -> dict[str, float]:
        """Symbols whose funding interval differs from the default (Binance `fundingInfo`)."""
        data = self.get(PERP, "/fapi/v1/fundingInfo", weight=1).json()
        return {
            row["symbol"]: float(row["fundingIntervalHours"])
            for row in data
            if "fundingIntervalHours" in row
        }

    def vision_metrics(
        self, symbol: str, day: pd.Timestamp | str
    ) -> tuple[bytes, pd.DataFrame] | None:
        """Binance Vision daily 5-minute metrics archive for `day`, or None if not published yet."""
        day = not_nat(pd.Timestamp(day))
        url = f"{self.s.vision_base}/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{day:%Y-%m-%d}.zip"
        attempt = 0
        while True:
            try:
                response = self.session.get(url, timeout=self.s.timeout_seconds)
            except (requests.Timeout, requests.ConnectionError) as error:
                reason = str(error)
            else:
                self.stats.requests += 1
                if response.status_code == 404:
                    return None
                if response.status_code == 200:
                    content = response.content
                    with zipfile.ZipFile(io.BytesIO(content)) as archive:
                        frame = pd.read_csv(archive.open(archive.namelist()[0]))
                    missing = [c for c in METRIC_FIELDS if c not in frame.columns]
                    if missing or frame.empty:
                        raise SchemaError(f"{url}: {len(frame)} rows, missing columns {missing}")
                    return content, frame
                reason = f"HTTP {response.status_code}"
            attempt += 1
            if attempt > self.s.max_retries:
                raise BinanceError(f"{url}: {reason}")
            self.stats.retries += 1
            self.sleep(self.s.backoff_seconds * 2 ** (attempt - 1))


def validate_klines(
    rows: list[list[Any]], symbol: str, step_ms: int, server_now: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Return `(bars, rejected)`: valid closed candles by open_time (ms, UTC), skipped-row messages.

    A trading halt can end a candle early (close_time before the end of its interval). Such a
    candle is valid, as in the Binance Vision archives, once its nominal interval is over.
    """
    frame = pd.DataFrame(rows, columns=KLINE_FIELDS) if rows else pd.DataFrame(columns=KLINE_FIELDS)
    if frame.empty:
        out = pd.DataFrame(columns=FLOAT_FIELDS, dtype=float)
        out.index = pd.DatetimeIndex([], tz="UTC", name="open_time").as_unit("ms")
        return out, []
    try:
        open_ms = frame.open_time.astype("int64")
        close_ms = frame.close_time.astype("int64")
        values = frame[FLOAT_FIELDS].astype(float)
    except (TypeError, ValueError) as error:
        raise SchemaError(f"klines {symbol}: {error}") from error
    prices = values[["open", "high", "low", "close"]].to_numpy()
    reason = np.select(
        [
            open_ms % step_ms != 0,
            (close_ms <= open_ms) | (close_ms >= open_ms + step_ms),
            ~(np.isfinite(prices) & (prices > 0)).all(axis=1),
        ],
        [
            "open_time off the interval grid",
            "close_time outside the interval",
            "non-positive or non-finite price",
        ],
        default="",
    )
    closed = np.ones(len(frame), dtype=bool)
    if server_now is not None:
        now_ms = int(pd.Timestamp(server_now).value // 1_000_000)
        closed = (open_ms + step_ms <= now_ms).to_numpy()
    rejected = [
        f"{pd.Timestamp(stamp, unit='ms', tz='UTC').isoformat()} skipped: {why}"
        for stamp, why in zip(open_ms[closed], reason[closed], strict=True)
        if why
    ]
    keep = closed & (reason == "")
    values, open_ms = values[keep], open_ms[keep]
    index = pd.to_datetime(open_ms.to_numpy(), unit="ms", utc=True).as_unit("ms")
    values.index = pd.DatetimeIndex(index, name="open_time")
    return values[~values.index.duplicated(keep="first")].sort_index(), rejected


def validate_funding(rows: list[dict[str, Any]], symbol: str) -> pd.DataFrame:
    if not rows:
        out = pd.DataFrame(
            {
                "funding_interval_hours": pd.Series(dtype=float),
                "last_funding_rate": pd.Series(dtype=float),
            }
        )
        out.index = pd.DatetimeIndex([], tz="UTC", name="calc_time").as_unit("ms")
        return out
    frame = pd.DataFrame(rows)
    if not {"fundingTime", "fundingRate"} <= set(frame.columns):
        raise SchemaError(f"fundingRate {symbol}: missing fields")
    if (frame.get("symbol", symbol) != symbol).any():
        raise SchemaError(f"fundingRate {symbol}: rows of another symbol")
    stamps = pd.DatetimeIndex(
        pd.to_datetime(frame.fundingTime.astype("int64").to_numpy(), unit="ms", utc=True)
    )
    out = pd.DataFrame(
        {
            "last_funding_rate": pd.to_numeric(frame.fundingRate, errors="coerce")
            .astype(float)
            .to_numpy()
        },
        index=pd.DatetimeIndex(stamps.as_unit("ms"), name="calc_time"),
    )
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out
