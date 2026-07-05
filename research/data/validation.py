from pathlib import Path

import pandas as pd


def validate_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index must be a DatetimeIndex")

    if not df.index.is_monotonic_increasing:
        raise ValueError("Datetime index must be sorted increasingly")

    if not df.index.is_unique:
        raise ValueError("Datetime index contains duplicates")

    if df.index.tz is None:
        raise ValueError("Datetime index must be timezone-aware")


def validate_ohlcv_values(df: pd.DataFrame) -> None:
    if (df["high"] < df["low"]).any():
        raise ValueError("Found rows where high < low")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")

    volume_cols = [
        "volume",
        "quote_volume",
        "trades_count",
        "taker_buy_base_vol",
        "taker_buy_quote_vol",
    ]

    if (df[volume_cols] < 0).any().any():
        raise ValueError("Volume/trade count columns cannot be negative")


def validate_no_missing_values(df: pd.DataFrame) -> None:
    nan_counts = df.isna().sum()
    if nan_counts.any():
        raise ValueError(f"NaN values found:\n{nan_counts[nan_counts > 0]}")


def validate_processed_dataframe(df: pd.DataFrame) -> None:
    validate_datetime_index(df)
    validate_ohlcv_values(df)
    validate_no_missing_values(df)


def validate_processed_file(path: Path) -> None:
    df = pd.read_parquet(path)
    validate_processed_dataframe(df)
