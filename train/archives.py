"""Fixed Binance Vision inventory and readers for the pre-2026 fit."""

import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from itertools import groupby, repeat
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from quant import features, universe
from quant.nat import not_nat

END = pd.Timestamp("2026-01-01", tz="UTC")
GRID_START = pd.Timestamp("2022-01-01", tz="UTC")
METRICS = {"BTCUSDT": "2020-09-01", "ETHUSDT": "2021-12-01"}
VISION = "https://data.binance.vision/data"


def inventory() -> dict[str, list[str]]:
    """Monthly coverage, including inactive pairs and gaps in their listings."""
    with Path(__file__).with_name("spot_archive_inventory.csv").open(encoding="utf-8") as file:
        return {
            symbol: [
                str(month)
                for row in rows
                for month in pd.period_range(row["first_month"], row["last_month"], freq="M")
            ]
            for symbol, rows in groupby(csv.DictReader(file), key=lambda r: r["symbol"])
        }


def metric_days(symbol: str) -> list[str]:
    return pd.date_range(METRICS[symbol], "2025-12-31").strftime("%Y-%m-%d").tolist()


def csv_bytes(payload: bytes) -> io.BytesIO:
    with ZipFile(io.BytesIO(payload)) as archive:
        (name,) = [name for name in archive.namelist() if name.endswith(".csv")]
        return io.BytesIO(archive.read(name))


def klines(payload: bytes) -> pd.DataFrame:
    # Headers are optional and even one monthly file can mix ms and us.
    columns = ["open_time", *features.FIELDS]
    data = csv_bytes(payload)
    header = 0 if data.getvalue().startswith(b"open_time") else None
    frame = pd.read_csv(data, header=header, usecols=[0, 1, 2, 3, 4, 7, 8], names=columns)
    stamp = frame.open_time
    frame["open_time"] = pd.to_datetime(
        stamp.where(stamp < 10**15, stamp // 1000), unit="ms", utc=True
    )
    return frame.set_index("open_time").astype("float64")


def membership(directory: Path) -> pd.DataFrame:
    parts = []
    for symbol in inventory():
        daily = pd.read_parquet(
            directory / f"{symbol}.parquet", columns=list(universe.DAILY_FIELDS)
        )
        parts.append(
            daily.loc[daily.index < END].rename_axis("date").reset_index().assign(symbol=symbol)
        )
    members = universe.membership(pd.concat(parts, ignore_index=True), not_nat(END - features.DAY))
    return members.loc[members.date >= GRID_START]


def metrics(directories: list[Path], symbol: str) -> pd.DataFrame:
    parts = []
    for day in metric_days(symbol):
        name = f"{symbol}-metrics-{day}.zip"
        path = next((d / symbol / name for d in directories if (d / symbol / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(name)
        parts.append(pd.read_csv(csv_bytes(path.read_bytes())))
    frame = pd.concat(parts, ignore_index=True)
    frame["create_time"] = pd.to_datetime(frame.create_time, utc=True).dt.as_unit("ns")
    frame = frame.loc[frame.create_time < END].drop_duplicates("create_time")
    return frame.set_index("create_time").sort_index().resample("1h").last()


def fetch(url: str) -> bytes:
    for delay in (1, 2, 4):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except URLError, TimeoutError, IncompleteRead:
            time.sleep(delay)
    with urlopen(url, timeout=60) as response:
        return response.read()


def download(root: Path) -> None:
    months = inventory()

    def spot(symbol: str, interval: str) -> None:
        path = root / f"spot_{interval}" / f"{symbol}.parquet"
        if path.exists():
            return
        url = f"{VISION}/spot/monthly/klines/{symbol}/{interval}"
        frames = [
            klines(fetch(f"{url}/{symbol}-{interval}-{month}.zip"))
            for month in months[symbol]
            if interval == "1d" or month >= "2022-01"
        ]
        bars = pd.concat(frames).sort_index()
        temp = path.with_suffix(".part")
        bars.loc[~bars.index.duplicated()].to_parquet(temp)
        temp.rename(path)

    def metric(item: tuple[str, str]) -> None:
        symbol, day = item
        name = f"{symbol}-metrics-{day}.zip"
        path = root / "metrics" / symbol / name
        if path.exists():
            return
        data = fetch(f"{VISION}/futures/um/daily/metrics/{symbol}/{name}")
        csv_bytes(data)
        temp = path.with_suffix(".part")
        temp.write_bytes(data)
        temp.rename(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for interval in ("1d", "1h"):
            (root / f"spot_{interval}").mkdir(parents=True, exist_ok=True)
            symbols = (
                sorted(months)
                if interval == "1d"
                else sorted(membership(root / "spot_1d").symbol.unique())
            )
            print(f"Downloading {interval} bars for {len(symbols)} symbols", flush=True)
            list(pool.map(spot, symbols, repeat(interval)))
        for symbol in METRICS:
            (root / "metrics" / symbol).mkdir(parents=True, exist_ok=True)
            print(f"Downloading {symbol} metrics", flush=True)
            list(pool.map(metric, [(symbol, day) for day in metric_days(symbol)]))
