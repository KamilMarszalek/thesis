import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd

RAW_DATA_DIR = Path("raw")
PROCESSED_DATA_DIR = Path("processed")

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

NUMERIC_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
]


def load_dataframes(raw_data_dir: Path) -> dict[str, list[pd.DataFrame]]:
    dataframes = defaultdict(list)
    for file in sorted(raw_data_dir.glob("*.zip")):
        name_parts = file.stem.split("-")
        symbol = f"{name_parts[0]}-{name_parts[1]}"
        df = pd.read_csv(
            file,
            compression="zip",
            header=None,
            names=KLINES_COLUMNS,
        )
        dataframes[symbol].append(df)
    return dataframes


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop(columns=["close_time", "ignore"])
    df[NUMERIC_COLS] = df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    df = df.set_index("open_time")
    df = df.sort_index()
    expected_frequency = "1h"
    df = df.resample(expected_frequency).asfreq()
    gap_count = df["close"].isna().sum()
    if gap_count > 0:
        logging.warning(
            f"Data has {gap_count} missing rows after resampling. Filling gaps with forward fill."
        )
        df = df.ffill()
    return df


def main() -> None:
    symbol_to_dfs = load_dataframes(RAW_DATA_DIR)
    for symbol, dfs in symbol_to_dfs.items():
        combined_df = pd.concat(dfs)
        combined_df = combined_df.drop_duplicates()
        processed_df = preprocess(combined_df)
        out_path = PROCESSED_DATA_DIR / f"{symbol}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        processed_df.to_parquet(out_path)
        logging.info(f"Processed and saved: {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    main()
