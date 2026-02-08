import json
from dataclasses import dataclass
from enum import Enum

import requests  # pyright: ignore[reportMissingModuleSource]

SYMBOLS = ["BTCUSDC", "ETHUSDC"]
TYPE = "MINI"
DOMAIN = "https://data.binance.vision/data"

MIN_YEAR = 2019
MAX_YEAR = 2025

MIN_MONTH = 1
MAX_MONTH = 12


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
    BTC = "BTCUSDC"
    ETH = "ETHUSDC"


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


def is_in_valid_range(curr_val: int, min_val: int, max_val: int) -> bool:
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    return min_val <= curr_val <= max_val


@dataclass
class TimeInterval:
    year: int
    month: int
    day: int | None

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
    symbol: Symbol
    market_type: MarketType
    time_agg: TimeAgg
    market_data_type: MarketDataType
    timeframe: Timeframe
    time_interval: TimeInterval
    domain: str = DOMAIN

    def __str__(self) -> str:
        file_name = f"{self.symbol}-{self.timeframe}-{self.time_interval}.zip"
        return f"{self.domain}/{self.market_type}/{self.time_agg}/{self.market_data_type}/{self.symbol}/{self.timeframe}/{file_name}"


def main():
    payload = {
        "symbols": json.dumps(SYMBOLS, separators=(",", ":")),
        "type": TYPE,
    }
    resp = requests.get(
        "https://api.binance.com/api/v3/ticker",
        params=payload,
    )
    data = json.loads(resp.content)
    print(data)


if __name__ == "__main__":
    main()
