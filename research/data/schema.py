from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from research.data.constants import (
    DOMAIN,
    MAX_MONTH,
    MAX_YEAR,
    MIN_MONTH,
    MIN_YEAR,
)


class MarketType(Enum):
    FUTURES = "futures"
    OPTION = "option"
    SPOT = "spot"


class TimeAgg(Enum):
    DAILY = "daily"
    MONTHLY = "monthly"


class MarketDataType(Enum):
    AGG_TRADES = "aggTrades"
    KLINES = "klines"
    TRADES = "trades"


class Symbol(Enum):
    BTC = "BTCUSDT"
    ETH = "ETHUSDT"


class Timeframe(Enum):
    S1 = "1s"
    M1 = "1m"
    M3 = "3m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H2 = "2h"
    H4 = "4h"
    H6 = "6h"
    H8 = "8h"
    H12 = "12h"
    D1 = "1d"
    D3 = "3d"
    W1 = "1w"
    MO1 = "1mo"


SYMBOLS = [Symbol.BTC.value, Symbol.ETH.value]


def is_in_valid_range(curr_val: int, min_val: int, max_val: int) -> bool:
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    return min_val <= curr_val <= max_val


@dataclass
class TimeInterval:
    year: int
    month: int
    day: int | None = None

    def __post_init__(self) -> None:
        if not is_in_valid_range(self.year, MIN_YEAR, MAX_YEAR):
            raise ValueError(f"year must be between {MIN_YEAR} and {MAX_YEAR}")

        if not is_in_valid_range(self.month, MIN_MONTH, MAX_MONTH):
            raise ValueError(
                f"month must be between {MIN_MONTH} and {MAX_MONTH}",
            )

    def __str__(self) -> str:
        return (
            f"{self.year}-{self.month:02d}"
            if self.day is None
            else f"{self.year}-{self.month:02d}-{self.day:02d}"
        )


@dataclass
class DataChunk:
    symbol: str
    market_type: MarketType
    time_agg: TimeAgg
    market_data_type: MarketDataType
    timeframe: Timeframe
    time_interval: TimeInterval
    domain: str = field(default=DOMAIN)

    @property
    def file_name(self) -> str:
        return f"{self.symbol}-{self.timeframe.value}-{self.time_interval}.zip"

    def __str__(self) -> str:
        return (
            f"{self.domain}/{self.market_type.value}/{self.time_agg.value}"
            f"/{self.market_data_type.value}/{self.symbol}"
            f"/{self.timeframe.value}/{self.file_name}"
        )

    @property
    def checksum_url(self) -> str:
        return f"{str(self)}.CHECKSUM"


class DownloadableChunk(Protocol):
    @property
    def file_name(self) -> str: ...

    @property
    def checksum_url(self) -> str: ...

    def __str__(self) -> str: ...


@dataclass(frozen=True)
class AggTradesChunk:
    symbol: str
    market_type: MarketType
    time_agg: TimeAgg
    time_interval: TimeInterval
    domain: str = field(default=DOMAIN)

    @property
    def file_name(self) -> str:
        return f"{self.symbol}-aggTrades-{self.time_interval}.zip"

    def __str__(self) -> str:
        return (
            f"{self.domain}/{self.market_type.value}/{self.time_agg.value}"
            f"/{MarketDataType.AGG_TRADES.value}/{self.symbol}/{self.file_name}"
        )

    @property
    def checksum_url(self) -> str:
        return f"{str(self)}.CHECKSUM"
