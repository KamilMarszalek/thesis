import hashlib
import http
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from pathlib import Path

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)

DOMAIN = "https://data.binance.vision/data"

MIN_YEAR = 2019
MAX_YEAR = 2025

MIN_MONTH = 1
MAX_MONTH = 12

MAX_WORKERS = 8

HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def is_sha256_hex(s: str) -> bool:
    return bool(HEX_RE.fullmatch(s))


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


SYMBOLS = [Symbol.BTC.value, Symbol.ETH.value]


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


def download_raw(datachunk: DataChunk) -> None:
    out_path = Path("raw", f"{datachunk.file_name}.part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    computed_hash = hashlib.sha256()
    with requests.get(str(datachunk), stream=True) as r:
        r.raise_for_status()
        with out_path.open("wb") as file_handle:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file_handle.write(chunk)
                    computed_hash.update(chunk)
        if verify_checksum(computed_hash.hexdigest(), datachunk):
            out_path.rename(Path("raw") / datachunk.file_name)
            logging.info(f"Downloaded: {datachunk.file_name}")
        else:
            logging.warning(f"Invalid checksum - skip: {datachunk.file_name}")
            out_path.unlink(missing_ok=True)


def verify_checksum(computed_hash: str, datachunk: DataChunk) -> bool:
    resp = requests.get(datachunk.checksum_url)
    resp.raise_for_status()
    valid_checksum = resp.text.split()[0].strip()
    if not is_sha256_hex(valid_checksum):
        raise ValueError("Retrieved checksum is not valid HEX format")
    return valid_checksum == computed_hash


def calc_hash(
    datachunk: DataChunk,
    chunk_size: int = 1024 * 1024,
    base_directory: Path = Path("raw"),
) -> str:
    computed_hash = hashlib.sha256()
    path = base_directory / datachunk.file_name

    with path.open("rb") as file_handle:
        for chunk in iter(partial(file_handle.read, chunk_size), b""):
            computed_hash.update(chunk)

    return computed_hash.hexdigest()


def file_already_downloaded_and_proper(datachunk: DataChunk) -> bool:
    dest_path = Path(f"raw/{datachunk.file_name}")
    if not dest_path.exists():
        return False
    computed_hash = calc_hash(datachunk)
    return verify_checksum(computed_hash, datachunk)


def _fetch_one(datachunk: DataChunk) -> None:
    try:
        if file_already_downloaded_and_proper(datachunk):
            logging.info(
                f"Already downloaded and proper: {datachunk.file_name}",
            )
            return
        download_raw(datachunk)
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        if status == http.HTTPStatus.NOT_FOUND:
            logging.warning(f"Not found:{str(datachunk)}")
        else:
            logging.error(f"Error downloading {datachunk.file_name}: {e}")
    except Exception as e:
        logging.error(f"Unexpected error for {datachunk.file_name}: {e}")


def fetch_data() -> None:
    chunks = [
        DataChunk(
            symbol,
            MarketType.SPOT,
            TimeAgg.MONTHLY,
            MarketDataType.KLINES,
            Timeframe.H1,
            TimeInterval(year, month),
        )
        for year in range(MIN_YEAR, MAX_YEAR + 1)
        for month in range(MIN_MONTH, MAX_MONTH + 1)
        for symbol in SYMBOLS
    ]

    logging.info(
        f"Fetching {len(chunks)} data chunks with {MAX_WORKERS} workers",
    )
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        list(executor.map(_fetch_one, chunks))
    logging.info("Done")


if __name__ == "__main__":
    fetch_data()
