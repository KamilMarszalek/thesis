from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from research.analysis.windows import apply_embargo
from research.data.utils import load_dataframes

LABELED_DATA_DIR = Path("data/labeled")
TEST_START_DATE = "2024-01-01"
VAL_START_DATE = "2023-01-01"


def split_data(
    df: pd.DataFrame,
    val_start_date: str,
    test_start_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_index()
    train_df = df[df.index < val_start_date].copy()
    val_df = df[(df.index >= val_start_date) & (df.index < test_start_date)].copy()
    test_df = df[df.index >= test_start_date].copy()
    return train_df, val_df, test_df


TARGET_COL = "target"
RETURN_COL = "future_return"
REALIZED_VOLATILITY_COL = "realized_volatility"
TERMINAL_MOVE_COL = "terminal_move"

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
    [TARGET_COL, RETURN_COL, REALIZED_VOLATILITY_COL, TERMINAL_MOVE_COL]
    + RAW_PRICE_COLS
    + RAW_VOLUME_COLS
    + ABS_TECH_INDICATOR_COLS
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
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_length: int):
        if len(features) != len(targets):
            raise ValueError(
                f"features and targets must have the same length: {len(features)} != {len(targets)}"
            )

        if len(features) < seq_length:
            raise ValueError(
                f"Dataset too short: got {len(features)} rows, seq_length={seq_length}"
            )
        self.features = torch.from_numpy(features).float()
        self.targets = torch.from_numpy(targets).float()
        self.seq_length = seq_length

    def __len__(self) -> int:
        return len(self.features) - self.seq_length + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx : idx + self.seq_length]
        y = self.targets[idx + self.seq_length - 1]
        return x, y


def create_datasets(
    seq_length: int,
    labeled_dir: Path = LABELED_DATA_DIR,
    scalers_dir: Path = SCALERS_DIR,
    val_start: str = VAL_START_DATE,
    test_start: str = TEST_START_DATE,
    embargo_bars: int = 0,
    symbols: list[str] | None = None,
    train_start: str | None = None,
) -> dict[str, dict[str, CryptoDataset]]:
    dataframes = load_dataframes(labeled_dir)
    if symbols is not None:
        dataframes = {name: df for name, df in dataframes.items() if name in symbols}
    if not dataframes:
        raise ValueError(f"No labeled Parquet files found in {labeled_dir}")
    datasets = {}
    for symbol, df in dataframes.items():
        datasets[symbol], feature_cols, scaler = create_datasets_for_symbol(
            df,
            seq_length,
            val_start=val_start,
            test_start=test_start,
            embargo_bars=embargo_bars,
            train_start=train_start,
        )
        save_scaler(scaler, feature_cols, symbol, scalers_dir=scalers_dir)
    return datasets


def save_scaler(
    scaler: StandardScaler,
    feature_cols: list[str],
    symbol: str,
    scalers_dir: Path = SCALERS_DIR,
) -> None:
    scalers_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "feature_cols": feature_cols,
        },
        scalers_dir / f"{symbol}_scaler.joblib",
    )


def create_datasets_for_symbol(
    df: pd.DataFrame,
    seq_length: int,
    val_start: str = VAL_START_DATE,
    test_start: str = TEST_START_DATE,
    embargo_bars: int = 0,
    train_start: str | None = None,
) -> tuple[dict[str, CryptoDataset], list[str], StandardScaler]:
    if train_start is not None:
        df = df[df.index >= train_start]
    train_df, val_df, test_df = split_data(df, val_start, test_start)
    train_df = apply_embargo(train_df, embargo_bars)
    val_df = apply_embargo(val_df, embargo_bars)
    feature_cols = get_feature_columns(train_df)
    train_scaled, val_scaled, test_scaled, scaler = normalize_data(
        train_df, val_df, test_df, feature_cols
    )
    return (
        {
            "train": CryptoDataset(
                train_scaled, train_df[TARGET_COL].to_numpy(dtype=np.float32), seq_length
            ),
            "val": CryptoDataset(
                val_scaled, val_df[TARGET_COL].to_numpy(dtype=np.float32), seq_length
            ),
            "test": CryptoDataset(
                test_scaled, test_df[TARGET_COL].to_numpy(dtype=np.float32), seq_length
            ),
        },
        feature_cols,
        scaler,
    )


@dataclass(frozen=True)
class TabularSplit:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    train_index: pd.DatetimeIndex
    val_index: pd.DatetimeIndex
    feature_cols: list[str]


def create_tabular_split(
    df: pd.DataFrame,
    val_start: str,
    test_start: str,
    embargo_bars: int = 0,
    train_start: str | None = None,
) -> TabularSplit:
    if train_start is not None:
        df = df[df.index >= train_start]
    train_df, val_df, _ = split_data(df, val_start, test_start)
    train_df = apply_embargo(train_df, embargo_bars)
    val_df = apply_embargo(val_df, embargo_bars)
    feature_cols = get_feature_columns(train_df)
    return TabularSplit(
        train_x=train_df[feature_cols].to_numpy(dtype=np.float64),
        train_y=train_df[TARGET_COL].to_numpy(),
        val_x=val_df[feature_cols].to_numpy(dtype=np.float64),
        val_y=val_df[TARGET_COL].to_numpy(),
        train_index=train_df.index,
        val_index=val_df.index,
        feature_cols=feature_cols,
    )
