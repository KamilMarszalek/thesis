import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_future_return(
    df: pd.DataFrame, horizon: int, price_col: str = "close", output_col: str = "future_return"
) -> pd.DataFrame:
    df = df.copy()
    df[output_col] = np.log(df[price_col].shift(-horizon) / df[price_col])
    return df


def add_binary_target(
    df: pd.DataFrame,
    horizon: int,
    threshold: float = 0.0,
    price_col: str = "close",
    future_return_col: str = "future_return",
    target_col: str = "target",
) -> pd.DataFrame:
    df = add_future_return(
        df,
        horizon=horizon,
        price_col=price_col,
        output_col=future_return_col,
    )
    df = df.dropna(subset=[future_return_col])
    df[target_col] = (df[future_return_col] > threshold).astype("int8")
    return df


def load_dataframes(processed_data_dir: Path) -> dict[str, pd.DataFrame]:
    return {file.stem: pd.read_parquet(file) for file in processed_data_dir.glob("*.parquet")}


def build_labels(input_path: Path, output_path: Path, horizon: int, threshold: float) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(input_path)
    if not dataframes:
        logger.warning("No feature Parquet files found in %s", input_path)
        return
    for symbol, df in dataframes.items():
        labeled_df = add_binary_target(df, horizon=horizon, threshold=threshold)
        labeled_df = labeled_df.sort_index()
        labeled_df.to_parquet(output_path / f"{symbol}.parquet")
        class_counts = labeled_df["target"].value_counts(normalize=True).sort_index()
        logger.info("Target distribution for %s:\n%s", symbol, class_counts)
        logger.info(
            "Saved labels for %s: %d rows, %s - %s",
            symbol,
            len(labeled_df),
            labeled_df.index.min(),
            labeled_df.index.max(),
        )
