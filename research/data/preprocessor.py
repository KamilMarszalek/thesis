import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd

from research.data.utils import get_spot_timestamp_unit

logger = logging.getLogger(__name__)
RAW_DATA_DIR = Path("data/raw/klines")
PROCESSED_DATA_DIR = Path("data/processed")

KLINES_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]

PRICE_COLS = ["open", "high", "low", "close"]

VOLUME_COLS = [
    "volume",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
]

NUMERIC_COLS = PRICE_COLS + VOLUME_COLS


def get_symbol_from_filename(filename: str) -> str:
    parts = filename.split("-")
    return f"{parts[0]}-{parts[1]}"


def get_ts_unit(year: int, month: int) -> str:
    """
    After January 2025,
    Binance switched from millisecond to microsecond
    timestamps in their Klines data.
    """
    return get_spot_timestamp_unit(year, month)


def get_year_and_month_from_filename(filename: str) -> tuple[int, int]:
    parts = filename.split("-")
    year = int(parts[2])
    month = int(parts[3])
    return year, month


def load_dataframes(raw_data_dir: Path) -> dict[str, list[pd.DataFrame]]:
    dataframes = defaultdict(list)
    for file in sorted(raw_data_dir.glob("*.zip")):
        symbol = get_symbol_from_filename(file.stem)
        year, month = get_year_and_month_from_filename(file.stem)
        df = pd.read_csv(
            file,
            compression="zip",
            header=None,
            names=KLINES_COLUMNS,
        )
        df["open_time"] = pd.to_datetime(
            df["open_time"],
            unit=get_ts_unit(year, month),
            utc=True,
        )
        df["close_time"] = pd.to_datetime(
            df["close_time"],
            unit=get_ts_unit(year, month),
            utc=True,
        )
        dataframes[symbol].append(df)
    return dataframes


SUFFIX_TO_FREQUENCY = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
}


def frequency_for_symbol(symbol: str) -> str:
    """The raw filename already carries the interval, so nothing has to be told it twice."""
    suffix = symbol.rsplit("-", 1)[-1]
    if suffix not in SUFFIX_TO_FREQUENCY:
        raise ValueError(
            f"Unknown interval '{suffix}' in symbol '{symbol}'. "
            f"Known: {', '.join(sorted(SUFFIX_TO_FREQUENCY))}"
        )
    return SUFFIX_TO_FREQUENCY[suffix]


def preprocess(df: pd.DataFrame, expected_frequency: str = "1h") -> pd.DataFrame:
    df = df.drop(columns=["close_time", "ignore"])
    df[NUMERIC_COLS] = df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    df = df.set_index("open_time")
    df = df.sort_index()

    df = df.resample(expected_frequency).asfreq()
    missing_mask = df["close"].isna()
    df["is_missing_candle"] = missing_mask
    gap_count = df["close"].isna().sum()

    if gap_count > 0:
        logger.warning(
            "Data has %d missing rows after resampling. Filling price gaps with forward fill "
            "and volume gaps with zeros.",
            gap_count,
        )

        df[PRICE_COLS] = df[PRICE_COLS].ffill()
        df[VOLUME_COLS] = df[VOLUME_COLS].fillna(0)
    nan_counts = df.isna().sum()
    if nan_counts.any():
        logger.warning("NaN values remain after preprocessing:\n%s", nan_counts[nan_counts > 0])
    return df


def preprocess_data() -> None:
    symbol_to_dfs = load_dataframes(RAW_DATA_DIR)
    if not symbol_to_dfs:
        logger.warning("No raw ZIP files found in %s", RAW_DATA_DIR)
        return

    for symbol, dfs in symbol_to_dfs.items():
        combined_df = pd.concat(dfs)
        combined_df = combined_df.sort_values("open_time")
        combined_df = combined_df.drop_duplicates(subset=["open_time"], keep="last")
        processed_df = preprocess(combined_df, frequency_for_symbol(symbol))
        out_path = PROCESSED_DATA_DIR / f"{symbol}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        processed_df.to_parquet(out_path)
        logger.info("Processed and saved: %s", out_path)
