from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import pytest

from research.data.agg_trades import (
    iter_agg_trade_chunks,
    load_agg_trade_archive,
    parse_archive_name,
)
from research.data.utils import get_spot_timestamp_unit


def _timestamp(value: str, unit: str) -> int:
    timestamp = pd.Timestamp(value, tz="UTC")
    return timestamp.value // (1_000 if unit == "us" else 1_000_000)


def _archive(tmp_path: Path, year: int, month: int, rows: list[list[object]]) -> Path:
    stem = f"BTCUSDT-aggTrades-{year}-{month:02d}"
    path = tmp_path / f"{stem}.zip"
    payload = "\n".join(",".join(map(str, row)) for row in rows).encode()
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(f"{stem}.csv", BytesIO(payload).getvalue())
    return path


def _row(agg_id: int, timestamp: int, price: str = "100.0", qty: str = "2.0") -> list[object]:
    return [agg_id, price, qty, agg_id * 10, agg_id * 10 + 1, timestamp, "False", "True"]


def test_archive_name_parser():
    assert parse_archive_name(Path("ETHUSDT-aggTrades-2024-03.zip")) == (
        "ETHUSDT",
        2024,
        3,
    )


def test_timestamp_unit_switch():
    assert get_spot_timestamp_unit(2024, 12) == "ms"
    assert get_spot_timestamp_unit(2025, 1) == "us"


@pytest.mark.parametrize("year,unit", [(2024, "ms"), (2025, "us")])
def test_parser_converts_timestamp_to_utc_and_computes_quote_volume(tmp_path, year, unit):
    raw_ts = _timestamp(f"{year}-01-01 00:00:00.123456", unit)
    path = _archive(tmp_path, year, 1, [_row(1, raw_ts)])

    result = load_agg_trade_archive(path)

    assert str(result["timestamp"].dt.tz) == "UTC"
    assert result.loc[0, "price"] == 100.0
    assert result.loc[0, "quantity"] == 2.0
    assert result.loc[0, "quote_volume"] == 200.0
    assert not result.loc[0, "is_buyer_maker"]
    assert result.loc[0, "is_best_match"]


def test_parser_sorts_and_deduplicates_identical_ids(tmp_path):
    ts = _timestamp("2024-01-01 00:00:00", "ms")
    path = _archive(tmp_path, 2024, 1, [_row(2, ts + 1), _row(1, ts), _row(1, ts)])

    result = load_agg_trade_archive(path, chunksize=10)

    assert result["agg_trade_id"].tolist() == [1, 2]


def test_parser_rejects_conflicting_duplicate_ids(tmp_path):
    ts = _timestamp("2024-01-01 00:00:00", "ms")
    path = _archive(tmp_path, 2024, 1, [_row(1, ts), _row(1, ts, qty="3.0")])

    with pytest.raises(ValueError, match="Conflicting"):
        load_agg_trade_archive(path)


def test_parser_rejects_timestamp_outside_archive_month(tmp_path):
    ts = _timestamp("2024-02-01 00:00:00", "ms")
    path = _archive(tmp_path, 2024, 1, [_row(1, ts)])

    with pytest.raises(ValueError, match="outside archive month"):
        load_agg_trade_archive(path)


def test_parser_accepts_identical_nested_csv_members_and_prefers_root(tmp_path):
    stem = "BTCUSDT-aggTrades-2024-01"
    path = tmp_path / f"{stem}.zip"
    root_payload = "1,100,1,1,1,1704067200000,False,True"
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{stem}.csv", root_payload)
        archive.writestr(f"nested/{stem}.csv", root_payload)

    result = load_agg_trade_archive(path)

    assert result["agg_trade_id"].tolist() == [1]


def test_parser_rejects_conflicting_nested_csv_members(tmp_path):
    stem = "BTCUSDT-aggTrades-2024-01"
    path = tmp_path / f"{stem}.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{stem}.csv", "1,100,1,1,1,1704067200000,False,True")
        archive.writestr(f"nested/{stem}.csv", "1,101,1,1,1,1704067200000,False,True")

    with pytest.raises(ValueError, match="Conflicting copies"):
        list(iter_agg_trade_chunks(path))
