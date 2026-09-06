import http
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from research.data.constants import (
    MAX_MONTH,
    MAX_WORKERS,
    MAX_YEAR,
    MIN_MONTH,
    MIN_YEAR,
    TIMEOUT,
)
from research.data.integrity import (
    DEFAULT_CHUNK_SIZE,
    file_exists_and_has_valid_checksum,
    verify_file_checksum,
)
from research.data.schema import (
    SYMBOLS,
    AggTradesChunk,
    DataChunk,
    DownloadableChunk,
    MarketDataType,
    MarketType,
    TimeAgg,
    Timeframe,
    TimeInterval,
)

logger = logging.getLogger(__name__)


RAW_DATA_DIR = Path("data/raw/klines")
RAW_AGG_TRADES_DIR = Path("data/raw/agg_trades")
AGG_TRADES_MAX_WORKERS = 1


def _retrying_session() -> requests.Session:
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def download_raw(datachunk: DownloadableChunk, raw_dir: Path = RAW_DATA_DIR) -> None:
    part_path = raw_dir / f"{datachunk.file_name}.part"
    final_path = raw_dir / datachunk.file_name

    raw_dir.mkdir(parents=True, exist_ok=True)

    with _retrying_session() as session:
        with session.get(str(datachunk), stream=True, timeout=TIMEOUT) as response:
            response.raise_for_status()

            with part_path.open("wb") as file_handle:
                for chunk in response.iter_content(chunk_size=DEFAULT_CHUNK_SIZE):
                    if chunk:
                        file_handle.write(chunk)

    if verify_file_checksum(part_path, datachunk.checksum_url):
        part_path.rename(final_path)
        logger.info("Downloaded: %s", datachunk.file_name)
    else:
        logger.warning("Invalid checksum - skip: %s", datachunk.file_name)
        part_path.unlink(missing_ok=True)


def file_already_downloaded_and_proper(
    datachunk: DownloadableChunk,
    raw_dir: Path = RAW_DATA_DIR,
) -> bool:
    return file_exists_and_has_valid_checksum(
        raw_dir / datachunk.file_name,
        datachunk.checksum_url,
    )


def _fetch_one(datachunk: DownloadableChunk, raw_dir: Path) -> bool:
    try:
        if file_already_downloaded_and_proper(datachunk, raw_dir=raw_dir):
            logger.info("Already downloaded and proper: %s", datachunk.file_name)
            return True
        download_raw(datachunk, raw_dir=raw_dir)
        return True
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        if status == http.HTTPStatus.NOT_FOUND:
            logger.warning("Not found: %s", str(datachunk))
        else:
            logger.error("Error downloading %s: %s", datachunk.file_name, e)
        return False
    except Exception as e:
        logger.error("Unexpected error for %s: %s", datachunk.file_name, e)
        return False


def _fetch_chunks(
    chunks: list[DownloadableChunk],
    raw_dir: Path,
    *,
    max_workers: int = MAX_WORKERS,
) -> None:
    logger.info("Fetching %d data chunks with %d workers", len(chunks), max_workers)
    worker = partial(_fetch_one, raw_dir=raw_dir)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(worker, chunks))
    failures = len(results) - sum(results)
    if failures:
        raise RuntimeError(f"Failed to fetch {failures} of {len(chunks)} data chunks")
    logger.info("Done")


def kline_chunks(
    timeframe: Timeframe = Timeframe.H1,
    years: range | None = None,
) -> list[DownloadableChunk]:
    return [
        DataChunk(
            symbol,
            MarketType.SPOT,
            TimeAgg.MONTHLY,
            MarketDataType.KLINES,
            timeframe,
            TimeInterval(year, month),
        )
        for year in (years if years is not None else range(MIN_YEAR, MAX_YEAR + 1))
        for month in range(MIN_MONTH, MAX_MONTH + 1)
        for symbol in SYMBOLS
    ]


def fetch_klines(
    raw_dir: Path = RAW_DATA_DIR,
    timeframe: Timeframe = Timeframe.H1,
) -> None:
    _fetch_chunks(kline_chunks(timeframe), raw_dir=raw_dir)


def fetch_agg_trades(raw_dir: Path = RAW_AGG_TRADES_DIR) -> None:
    chunks: list[DownloadableChunk] = [
        AggTradesChunk(
            symbol=symbol,
            market_type=MarketType.SPOT,
            time_agg=TimeAgg.MONTHLY,
            time_interval=TimeInterval(year, month),
        )
        for year in range(MIN_YEAR, MAX_YEAR + 1)
        for month in range(MIN_MONTH, MAX_MONTH + 1)
        for symbol in SYMBOLS
    ]
    _fetch_chunks(chunks, raw_dir=raw_dir, max_workers=AGG_TRADES_MAX_WORKERS)


def fetch_data() -> None:
    """Backward-compatible entry point for the original klines downloader."""
    fetch_klines()
