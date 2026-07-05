import http
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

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
    DataChunk,
    MarketDataType,
    MarketType,
    TimeAgg,
    Timeframe,
    TimeInterval,
)

logger = logging.getLogger(__name__)


RAW_DATA_DIR = Path("data/raw")


def download_raw(datachunk: DataChunk, raw_dir: Path = RAW_DATA_DIR) -> None:
    part_path = raw_dir / f"{datachunk.file_name}.part"
    final_path = raw_dir / datachunk.file_name

    raw_dir.mkdir(parents=True, exist_ok=True)

    with requests.get(str(datachunk), stream=True, timeout=TIMEOUT) as response:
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
    datachunk: DataChunk,
    raw_dir: Path = RAW_DATA_DIR,
) -> bool:
    return file_exists_and_has_valid_checksum(
        raw_dir / datachunk.file_name,
        datachunk.checksum_url,
    )


def _fetch_one(datachunk: DataChunk) -> None:
    try:
        if file_already_downloaded_and_proper(datachunk):
            logger.info("Already downloaded and proper: %s", datachunk.file_name)
            return
        download_raw(datachunk)
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        if status == http.HTTPStatus.NOT_FOUND:
            logger.warning("Not found: %s", str(datachunk))
        else:
            logger.error("Error downloading %s: %s", datachunk.file_name, e)
    except Exception as e:
        logger.error("Unexpected error for %s: %s", datachunk.file_name, e)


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

    logger.info("Fetching %d data chunks with %d workers", len(chunks), MAX_WORKERS)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        list(executor.map(_fetch_one, chunks))
    logger.info("Done")
