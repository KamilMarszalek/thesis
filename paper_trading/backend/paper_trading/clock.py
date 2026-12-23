"""Exchangeable clocks. Domain code receives a clock; it never reads the system time itself."""

import threading
import time
from typing import Protocol

import pandas as pd

from quant.nat import not_nat

HOUR = not_nat(pd.Timedelta(hours=1))


def utc(value: pd.Timestamp | str) -> pd.Timestamp:
    stamp = not_nat(pd.Timestamp(value))
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


class Clock(Protocol):
    def now(self) -> pd.Timestamp: ...

    def sleep_until(self, when: pd.Timestamp, stop: threading.Event | None = None) -> bool:
        """Block until `when`; return False if `stop` was set first."""
        ...


class SystemClock:
    """Real UTC time."""

    kind = "system"

    def now(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC")

    def sleep_until(self, when: pd.Timestamp, stop: threading.Event | None = None) -> bool:
        while True:
            remaining = (utc(when) - self.now()).total_seconds()
            if remaining <= 0:
                return True
            if stop is not None:
                if stop.wait(min(remaining, 30.0)):
                    return False
            else:
                time.sleep(min(remaining, 30.0))


class ManualClock:
    """Test clock: time moves only when the test moves it."""

    kind = "manual"

    def __init__(self, start: pd.Timestamp | str) -> None:
        self._now = utc(start)
        self._lock = threading.Lock()

    def now(self) -> pd.Timestamp:
        with self._lock:
            return self._now

    def set(self, when: pd.Timestamp | str) -> None:
        with self._lock:
            self._now = utc(when)

    def advance(self, delta: pd.Timedelta | str) -> None:
        with self._lock:
            self._now = not_nat(self._now + pd.Timedelta(delta))

    def sleep_until(self, when: pd.Timestamp, stop: threading.Event | None = None) -> bool:
        if stop is not None and stop.is_set():
            return False
        with self._lock:
            if utc(when) > self._now:
                self._now = utc(when)
        return True


class ReplayClock(ManualClock):
    """Historical replay: sleeping jumps straight to the wake-up time, so a year replays in minutes."""

    kind = "replay"
