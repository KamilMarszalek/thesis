import re
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd

from research.data.utils import get_spot_timestamp_unit

AGG_TRADES_COLUMNS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "timestamp",
    "is_buyer_maker",
    "is_best_match",
]

ARCHIVE_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)-aggTrades-(?P<year>\d{4})-(?P<month>\d{2})$")


def parse_archive_name(path: Path) -> tuple[str, int, int]:
    match = ARCHIVE_RE.fullmatch(path.stem)
    if match is None:
        raise ValueError(f"Unexpected aggTrades archive name: {path.name}")
    return match["symbol"], int(match["year"]), int(match["month"])


def _parse_bool(series: pd.Series, name: str) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    invalid = ~normalized.isin({"true", "false"})
    if invalid.any():
        raise ValueError(f"Invalid boolean value in {name}: {series.loc[invalid].iloc[0]!r}")
    return normalized.eq("true")


def _drop_optional_header(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    first = str(df.iloc[0, 0]).strip().lower().replace(" ", "_")
    if first in {"agg_trade_id", "aggregate_trade_id"}:
        return df.iloc[1:].copy()
    return df


def normalize_agg_trades(
    df: pd.DataFrame,
    *,
    year: int,
    month: int,
) -> pd.DataFrame:
    if len(df.columns) != len(AGG_TRADES_COLUMNS):
        raise ValueError(
            f"aggTrades must have {len(AGG_TRADES_COLUMNS)} columns, got {len(df.columns)}"
        )
    df = df.copy()
    df.columns = AGG_TRADES_COLUMNS
    df = _drop_optional_header(df)
    if df.empty:
        return pd.DataFrame(columns=AGG_TRADES_COLUMNS + ["quote_volume"])

    integer_cols = ["agg_trade_id", "first_trade_id", "last_trade_id"]
    numeric_cols = integer_cols + ["price", "quantity", "timestamp"]
    for column in numeric_cols:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if not np.isfinite(df[["price", "quantity"]].to_numpy(dtype=np.float64)).all():
        raise ValueError("aggTrades price and quantity must be finite")
    if (df["price"] <= 0).any():
        raise ValueError("aggTrades price must be positive")
    if (df["quantity"] < 0).any():
        raise ValueError("aggTrades quantity must be non-negative")

    df[integer_cols] = df[integer_cols].astype("int64")
    raw_timestamp = df["timestamp"].astype("int64")
    df["timestamp"] = pd.to_datetime(
        raw_timestamp,
        unit=get_spot_timestamp_unit(year, month),
        utc=True,
    )
    df["price"] = df["price"].astype("float64")
    df["quantity"] = df["quantity"].astype("float64")
    df["quote_volume"] = df["price"] * df["quantity"]
    df["is_buyer_maker"] = _parse_bool(df["is_buyer_maker"], "is_buyer_maker")
    df["is_best_match"] = _parse_bool(df["is_best_match"], "is_best_match")

    month_start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    month_end = month_start + pd.offsets.MonthBegin(1)
    outside = (df["timestamp"] < month_start) | (df["timestamp"] >= month_end)
    if outside.any():
        raise ValueError(
            f"aggTrades timestamp outside archive month: {df.loc[outside, 'timestamp'].iloc[0]}"
        )

    df = df.sort_values(["timestamp", "agg_trade_id"], kind="stable").reset_index(drop=True)
    duplicated_ids = df["agg_trade_id"].duplicated(keep=False)
    if duplicated_ids.any():
        duplicates = df.loc[duplicated_ids]
        payload_cols = [column for column in df.columns if column != "agg_trade_id"]
        conflicts = duplicates.groupby("agg_trade_id", sort=False)[payload_cols].nunique(
            dropna=False
        )
        if (conflicts > 1).any(axis=None):
            raise ValueError("Conflicting rows found for the same agg_trade_id")
        df = df.drop_duplicates(subset=["agg_trade_id"], keep="first")
    return df.reset_index(drop=True)


def _expected_csv_member(archive: ZipFile, archive_path: Path) -> ZipInfo:
    expected_name = f"{archive_path.stem}.csv"
    matches = [
        info
        for info in archive.infolist()
        if not info.is_dir() and Path(info.filename).name == expected_name
    ]
    if not matches:
        raise ValueError(
            f"Expected {expected_name} in {archive_path.name}, found 0 matching files"
        )
    if len(matches) == 1:
        return matches[0]

    content_signatures = {(info.file_size, info.CRC) for info in matches}
    if len(content_signatures) != 1:
        raise ValueError(
            f"Conflicting copies of {expected_name} in {archive_path.name}: "
            f"found {len(matches)} files with different size or CRC"
        )

    # Some official Binance Vision archives contain the same CSV twice: once at
    # the ZIP root and once below an internal collector path.  ZipInfo keeps the
    # selected entry unambiguous even if a ZIP repeats the exact same filename.
    return min(matches, key=lambda info: (info.filename != expected_name, info.filename))


def iter_agg_trade_chunks(
    archive_path: Path,
    *,
    chunksize: int = 1_000_000,
) -> Iterator[pd.DataFrame]:
    _, year, month = parse_archive_name(archive_path)
    previous_last: pd.Series | None = None

    with ZipFile(archive_path) as archive:
        member = _expected_csv_member(archive, archive_path)
        with archive.open(member) as csv_file:
            reader = pd.read_csv(csv_file, header=None, chunksize=chunksize, low_memory=False)
            for raw_chunk in reader:
                chunk = normalize_agg_trades(raw_chunk, year=year, month=month)
                if chunk.empty:
                    continue

                if previous_last is not None:
                    first = chunk.iloc[0]
                    if first["agg_trade_id"] < previous_last["agg_trade_id"]:
                        raise ValueError("agg_trade_id is not monotonic across CSV chunks")
                    if first["agg_trade_id"] == previous_last["agg_trade_id"]:
                        if not first.equals(previous_last):
                            raise ValueError("Conflicting agg_trade_id across CSV chunks")
                        chunk = chunk.iloc[1:].reset_index(drop=True)
                        if chunk.empty:
                            continue
                previous_last = chunk.iloc[-1].copy()
                yield chunk


def load_agg_trade_archive(archive_path: Path, *, chunksize: int = 1_000_000) -> pd.DataFrame:
    chunks = list(iter_agg_trade_chunks(archive_path, chunksize=chunksize))
    if not chunks:
        return pd.DataFrame(columns=AGG_TRADES_COLUMNS + ["quote_volume"])
    return pd.concat(chunks, ignore_index=True)
