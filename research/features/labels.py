import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.utils import load_dataframes

logger = logging.getLogger(__name__)

FUTURE_RETURN_COL = "future_return"
TARGET_COL = "target"
TARGET_END_TIME_COL = "target_end_time"


def add_executable_return(
    df: pd.DataFrame,
    horizon: int,
    output_col: str = FUTURE_RETURN_COL,
    target_end_time_col: str = TARGET_END_TIME_COL,
) -> pd.DataFrame:
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    required_columns = {"open"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex")

    result = df.sort_index().copy()

    entry_price = result["open"].shift(-1)
    exit_price = result["open"].shift(-(horizon + 1))

    result[output_col] = np.log(exit_price / entry_price)

    index_as_series = pd.Series(
        result.index,
        index=result.index,
    )
    result[target_end_time_col] = index_as_series.shift(-(horizon + 1))

    return result


def add_profitable_long_target(
    df: pd.DataFrame,
    horizon: int,
    threshold: float,
    future_return_col: str = FUTURE_RETURN_COL,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    if threshold < 0:
        raise ValueError("threshold cannot be negative")

    result = add_executable_return(
        df,
        horizon=horizon,
        output_col=future_return_col,
    )

    result = result.dropna(
        subset=[
            future_return_col,
            TARGET_END_TIME_COL,
        ]
    ).copy()

    result[target_col] = (result[future_return_col] > threshold).astype("int8")

    return result


def build_labels(
    input_path: Path,
    output_path: Path,
    horizon: int,
    threshold: float,
) -> None:
    output_path.mkdir(parents=True, exist_ok=True)

    dataframes = load_dataframes(input_path)

    if not dataframes:
        logger.warning(
            "No feature Parquet files found in %s",
            input_path,
        )
        return

    for symbol, df in dataframes.items():
        labeled_df = add_profitable_long_target(
            df,
            horizon=horizon,
            threshold=threshold,
        )

        output_file = output_path / f"{symbol}.parquet"
        labeled_df.to_parquet(output_file)

        target_distribution = labeled_df[TARGET_COL].value_counts(normalize=True).sort_index()

        positive_rate = float(labeled_df[TARGET_COL].mean())

        logger.info(
            "Target distribution for %s:\n%s",
            symbol,
            target_distribution,
        )
        logger.info(
            (
                "Saved labels for %s: rows=%d, "
                "positive_rate=%.4f, "
                "horizon=%d, threshold=%.4f, "
                "range=%s - %s"
            ),
            symbol,
            len(labeled_df),
            positive_rate,
            horizon,
            threshold,
            labeled_df.index.min(),
            labeled_df.index.max(),
        )
