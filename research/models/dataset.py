from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from research.data.utils import load_dataframes

LABELED_DATA_DIR = Path("data/labeled")
TEST_START_DATE = "2024-01-01"
VAL_START_DATE = "2023-01-01"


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
    df = df.sort_index()

    if TARGET_END_TIME_COL not in df.columns:
        raise ValueError(f"Missing required column: {TARGET_END_TIME_COL}")

    val_start = _timestamp_in_index_timezone(val_start_date, df.index)
    test_start = _timestamp_in_index_timezone(test_start_date, df.index)

    train_mask = (df.index < val_start) & (df[TARGET_END_TIME_COL] < val_start)

    val_mask = (
        (df.index >= val_start) & (df.index < test_start) & (df[TARGET_END_TIME_COL] < test_start)
    )

    test_mask = df.index >= test_start

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()
    test_df = df.loc[test_mask].copy()

    return train_df, val_df, test_df


TARGET_COL = "target"
RETURN_COL = "future_return"

TARGET_END_TIME_COL = "target_end_time"

RAW_PRICE_COLS = ["open", "high", "low", "close"]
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
SCALERS_DIR = Path("artifacts/scalers")


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in NON_FEATURE_COLS]


def normalize_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols])
    val_scaled = scaler.transform(val_df[feature_cols])
    test_scaled = scaler.transform(test_df[feature_cols])
    return train_scaled, val_scaled, test_scaled, scaler


class CryptoDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_length: int, stride: int = 1):
        if len(features) != len(targets):
            raise ValueError(
                f"features and targets must have the same length: {len(features)} != {len(targets)}"
            )

        if seq_length <= 0:
            raise ValueError("seq_length must be positive")

        if stride <= 0:
            raise ValueError("stride must be positive")

        if len(features) < seq_length:
            raise ValueError(
                f"Dataset too short: got {len(features)} rows, seq_length={seq_length}"
            )

        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32).copy())

        self.targets = torch.from_numpy(np.asarray(targets, dtype=np.float32).copy())
        self.seq_length = seq_length
        self.stride = stride

        row_indices = np.arange(len(targets))
        valid_target_mask = ~np.isnan(targets)
        enough_history_mask = row_indices >= seq_length - 1

        stride_mask = ((row_indices - (seq_length - 1)) % stride) == 0

        self.end_indices = row_indices[valid_target_mask & enough_history_mask & stride_mask]

        if len(self.end_indices) == 0:
            raise ValueError(
                "No eligible supervised samples after applying target mask, seq_length and stride"
            )

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        end_idx = int(self.end_indices[idx])
        start_idx = end_idx - self.seq_length + 1

        x = self.features[start_idx : end_idx + 1]
        y = self.targets[end_idx]

        return x, y


def create_datasets(
    seq_length: int,
    train_stride: int = 1,
) -> dict[str, dict[str, CryptoDataset]]:
    dataframes = load_dataframes(LABELED_DATA_DIR)

    if not dataframes:
        raise ValueError(f"No labeled Parquet files found in {LABELED_DATA_DIR}")

    datasets = {}

    for symbol, df in dataframes.items():
        datasets[symbol], feature_cols, scaler = create_datasets_for_symbol(
            df,
            seq_length=seq_length,
            train_stride=train_stride,
        )
        save_scaler(scaler, feature_cols, symbol)

    return datasets


def save_scaler(scaler: StandardScaler, feature_cols: list[str], symbol: str) -> None:
    SCALERS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "feature_cols": feature_cols,
        },
        SCALERS_DIR / f"{symbol}_scaler.joblib",
    )


def _targets_to_numpy(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET_COL].astype("float32").to_numpy(copy=True)


def create_datasets_for_symbol(
    df: pd.DataFrame,
    seq_length: int,
    train_stride: int = 1,
) -> tuple[dict[str, CryptoDataset], list[str], StandardScaler]:
    train_df, val_df, test_df = split_data(
        df,
        VAL_START_DATE,
        TEST_START_DATE,
    )

    feature_cols = get_feature_columns(train_df)

    train_scaled, val_scaled, test_scaled, scaler = normalize_data(
        train_df,
        val_df,
        test_df,
        feature_cols,
    )

    return (
        {
            "train": CryptoDataset(
                train_scaled, _targets_to_numpy(train_df), seq_length, stride=train_stride
            ),
            "val": CryptoDataset(val_scaled, _targets_to_numpy(val_df), seq_length, stride=1),
            "test": CryptoDataset(test_scaled, _targets_to_numpy(test_df), seq_length, stride=1),
        },
        feature_cols,
        scaler,
    )
