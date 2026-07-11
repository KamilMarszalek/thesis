from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from research.data.utils import load_dataframes

LABELED_DATA_DIR = Path("data/labeled")
SCALERS_DIR = Path("artifacts/scalers")

VAL_START_DATE = "2023-01-01"
TEST_START_DATE = "2024-01-01"

TARGET_COL = "target"
RETURN_COL = "future_return"
TARGET_END_TIME_COL = "target_end_time"

RAW_PRICE_COLS = [
    "open",
    "high",
    "low",
    "close",
]

RAW_VOLUME_COLS = [
    "volume",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
]

ABS_TECH_INDICATOR_COLS = [
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_mid",
    "bb_lower",
    "atr",
]

NON_FEATURE_COLS: frozenset[str] = frozenset(
    [
        TARGET_COL,
        RETURN_COL,
        TARGET_END_TIME_COL,
        *RAW_PRICE_COLS,
        *RAW_VOLUME_COLS,
        *ABS_TECH_INDICATOR_COLS,
    ]
)


def _timestamp_in_index_timezone(
    value: str,
    index: pd.DatetimeIndex,
) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)

    if index.tz is not None and timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(index.tz)
    elif index.tz is None and timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)

    return timestamp


def split_data(
    df: pd.DataFrame,
    val_start_date: str,
    test_start_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex")

    if TARGET_END_TIME_COL not in df.columns:
        raise ValueError(f"Missing required column: {TARGET_END_TIME_COL}")

    result = df.sort_index()

    val_start = _timestamp_in_index_timezone(
        val_start_date,
        result.index,
    )
    test_start = _timestamp_in_index_timezone(
        test_start_date,
        result.index,
    )

    if val_start >= test_start:
        raise ValueError("val_start_date must be earlier than test_start_date")

    train_mask = (result.index < val_start) & (result[TARGET_END_TIME_COL] < val_start)

    val_mask = (
        (result.index >= val_start)
        & (result.index < test_start)
        & (result[TARGET_END_TIME_COL] < test_start)
    )

    test_mask = result.index >= test_start

    train_df = result.loc[train_mask].copy()
    val_df = result.loc[val_mask].copy()
    test_df = result.loc[test_mask].copy()

    if train_df.empty:
        raise ValueError("Train split is empty")

    if val_df.empty:
        raise ValueError("Validation split is empty")

    if test_df.empty:
        raise ValueError("Test split is empty")

    return train_df, val_df, test_df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    feature_columns = [column for column in df.columns if column not in NON_FEATURE_COLS]

    if not feature_columns:
        raise ValueError("No feature columns found")

    non_numeric_columns = [
        column for column in feature_columns if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric_columns:
        raise ValueError(f"Feature columns must be numeric. Invalid columns: {non_numeric_columns}")

    return feature_columns


def normalize_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    StandardScaler,
]:
    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_df[feature_cols])
    val_scaled = scaler.transform(val_df[feature_cols])
    test_scaled = scaler.transform(test_df[feature_cols])

    return (
        np.asarray(train_scaled, dtype=np.float32),
        np.asarray(val_scaled, dtype=np.float32),
        np.asarray(test_scaled, dtype=np.float32),
        scaler,
    )


class CryptoDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_length: int,
        stride: int = 1,
    ) -> None:
        if len(features) != len(targets):
            raise ValueError(
                f"features and targets must have the same length: {len(features)} != {len(targets)}"
            )

        if seq_length <= 0:
            raise ValueError("seq_length must be positive")

        if stride <= 0:
            raise ValueError("stride must be positive")

        if len(features) < seq_length:
            raise ValueError(f"Dataset too short: rows={len(features)}, seq_length={seq_length}")

        features_array = np.asarray(
            features,
            dtype=np.float32,
        ).copy()

        targets_array = np.asarray(
            targets,
            dtype=np.float32,
        ).copy()

        if not np.isfinite(features_array).all():
            raise ValueError("Features contain NaN or infinite values")

        if not np.isfinite(targets_array).all():
            raise ValueError("Targets contain NaN or infinite values")

        invalid_targets = ~np.isin(
            targets_array,
            [0.0, 1.0],
        )

        if invalid_targets.any():
            invalid_values = np.unique(targets_array[invalid_targets])
            raise ValueError(f"Targets must contain only 0 and 1. Found: {invalid_values}")

        self.features = torch.from_numpy(features_array)
        self.targets = torch.from_numpy(targets_array)
        self.seq_length = seq_length
        self.stride = stride

        first_eligible_end = seq_length - 1

        eligible_end_indices = np.arange(
            first_eligible_end,
            len(targets_array),
            dtype=np.int64,
        )
        self.end_indices = eligible_end_indices[::stride]

        if len(self.end_indices) == 0:
            raise ValueError("No samples available after applying seq_length and stride")

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_idx = int(self.end_indices[idx])
        start_idx = end_idx - self.seq_length + 1

        features = self.features[start_idx : end_idx + 1]
        target = self.targets[end_idx]

        return features, target


def _targets_to_numpy(
    df: pd.DataFrame,
) -> np.ndarray:
    return df[TARGET_COL].astype("float32").to_numpy(copy=True)


def save_scaler(
    scaler: StandardScaler,
    feature_cols: list[str],
    symbol: str,
) -> None:
    SCALERS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "scaler": scaler,
            "feature_cols": feature_cols,
        },
        SCALERS_DIR / f"{symbol}_scaler.joblib",
    )


def create_datasets_for_symbol(
    df: pd.DataFrame,
    seq_length: int,
    train_stride: int = 1,
) -> tuple[
    dict[str, CryptoDataset],
    list[str],
    StandardScaler,
]:
    train_df, val_df, test_df = split_data(
        df,
        VAL_START_DATE,
        TEST_START_DATE,
    )

    feature_cols = get_feature_columns(train_df)

    (
        train_scaled,
        val_scaled,
        test_scaled,
        scaler,
    ) = normalize_data(
        train_df,
        val_df,
        test_df,
        feature_cols,
    )

    datasets = {
        "train": CryptoDataset(
            features=train_scaled,
            targets=_targets_to_numpy(train_df),
            seq_length=seq_length,
            stride=train_stride,
        ),
        "val": CryptoDataset(
            features=val_scaled,
            targets=_targets_to_numpy(val_df),
            seq_length=seq_length,
            stride=1,
        ),
        "test": CryptoDataset(
            features=test_scaled,
            targets=_targets_to_numpy(test_df),
            seq_length=seq_length,
            stride=1,
        ),
    }

    return datasets, feature_cols, scaler


def create_datasets(
    seq_length: int,
    train_stride: int = 1,
) -> dict[str, dict[str, CryptoDataset]]:
    dataframes = load_dataframes(LABELED_DATA_DIR)

    if not dataframes:
        raise ValueError(f"No labeled Parquet files found in {LABELED_DATA_DIR}")

    datasets: dict[
        str,
        dict[str, CryptoDataset],
    ] = {}

    for symbol, df in dataframes.items():
        (
            symbol_datasets,
            feature_cols,
            scaler,
        ) = create_datasets_for_symbol(
            df,
            seq_length=seq_length,
            train_stride=train_stride,
        )

        datasets[symbol] = symbol_datasets

        save_scaler(
            scaler,
            feature_cols,
            symbol,
        )

    return datasets
