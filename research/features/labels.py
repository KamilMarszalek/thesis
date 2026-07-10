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

    result = df.copy()

    entry_price = result["open"].shift(-1)
    exit_price = result["open"].shift(-(horizon + 1))

    result[output_col] = np.log(exit_price / entry_price)

    index_series = result.index.to_series(index=result.index)
    result[target_end_time_col] = index_series.shift(-(horizon + 1))

    return result


def add_cost_aware_target(
    df: pd.DataFrame,
    horizon: int,
    threshold: float,
    future_return_col: str = FUTURE_RETURN_COL,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    if threshold < 0:
        raise ValueError("threshold cannot be negative")

    result = add_executable_return(df, horizon=horizon)

    target = pd.Series(pd.NA, index=result.index, dtype="Int8")

    target.loc[result[future_return_col] > threshold] = 1
    target.loc[result[future_return_col] < -threshold] = 0

    result[target_col] = target

    result = result.dropna(
        subset=[future_return_col, TARGET_END_TIME_COL],
    )

    return result


def build_labels(input_path: Path, output_path: Path, horizon: int, threshold: float) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(input_path)

    if not dataframes:
        logger.warning("No feature Parquet files found in %s", input_path)
        return

    for symbol, df in dataframes.items():
        labeled_df = add_cost_aware_target(df, horizon=horizon, threshold=threshold).sort_index()

        labeled_df.to_parquet(output_path / f"{symbol}.parquet")

        eligible_targets = labeled_df[TARGET_COL].dropna()
        class_distribution = eligible_targets.value_counts(normalize=True).sort_index()

        logger.info(
            "Target distribution for %s among eligible samples:\n%s", symbol, class_distribution
        )
        logger.info(
            "%s: eligible=%d, neutral=%d, eligible_rate=%.4f",
            symbol,
            len(eligible_targets),
            labeled_df[TARGET_COL].isna().sum(),
            len(eligible_targets) / len(labeled_df),
        )
