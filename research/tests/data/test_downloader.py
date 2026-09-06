from pathlib import Path

from research.data import downloader
from research.data.downloader import kline_chunks
from research.data.schema import (
    SYMBOLS,
    AggTradesChunk,
    MarketType,
    TimeAgg,
    Timeframe,
    TimeInterval,
)


class _Response:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, chunk_size: int):
        del chunk_size
        yield self.payload


class _Session:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, url: str, stream: bool, timeout):
        del url, stream, timeout
        return _Response(self.payload)


def _chunk() -> AggTradesChunk:
    return AggTradesChunk(
        symbol="BTCUSDT",
        market_type=MarketType.SPOT,
        time_agg=TimeAgg.MONTHLY,
        time_interval=TimeInterval(2024, 1),
    )


def test_download_renames_part_only_after_valid_checksum(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(downloader, "_retrying_session", lambda: _Session(b"archive"))
    monkeypatch.setattr(downloader, "verify_file_checksum", lambda path, url: True)

    downloader.download_raw(_chunk(), raw_dir=tmp_path)

    assert (tmp_path / _chunk().file_name).read_bytes() == b"archive"
    assert not (tmp_path / f"{_chunk().file_name}.part").exists()


def test_invalid_checksum_removes_part_and_does_not_publish_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(downloader, "_retrying_session", lambda: _Session(b"bad"))
    monkeypatch.setattr(downloader, "verify_file_checksum", lambda path, url: False)

    downloader.download_raw(_chunk(), raw_dir=tmp_path)

    assert not (tmp_path / _chunk().file_name).exists()
    assert not (tmp_path / f"{_chunk().file_name}.part").exists()


def test_existing_valid_file_is_not_downloaded(tmp_path: Path, monkeypatch):
    final_path = tmp_path / _chunk().file_name
    final_path.write_bytes(b"existing")
    monkeypatch.setattr(
        downloader,
        "file_exists_and_has_valid_checksum",
        lambda path, url: path == final_path,
    )
    monkeypatch.setattr(
        downloader,
        "download_raw",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not download")),
    )

    assert downloader._fetch_one(_chunk(), raw_dir=tmp_path)


def test_kline_and_agg_trades_raw_directories_are_separate():
    assert downloader.RAW_DATA_DIR != downloader.RAW_AGG_TRADES_DIR


class TestKlineChunks:
    def test_the_requested_timeframe_reaches_every_chunk(self):
        chunks = kline_chunks(Timeframe.M5, years=range(2020, 2021))

        assert {str(c).rsplit("/", 2)[-2] for c in chunks} == {"5m"}

    def test_the_frozen_hourly_timeframe_is_still_the_default(self):
        chunks = kline_chunks(years=range(2020, 2021))

        assert {str(c).rsplit("/", 2)[-2] for c in chunks} == {"1h"}

    def test_one_chunk_per_month_and_symbol(self):
        chunks = kline_chunks(Timeframe.M5, years=range(2020, 2022))

        assert len(chunks) == 2 * 12 * len(SYMBOLS)
