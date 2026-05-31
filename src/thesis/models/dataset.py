from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

FEATURES_DATA_DIR = Path("features")
TEST_START_DATE = "2024-01-01"
VAL_START_DATE = "2023-01-01"

SEQUENCE_LENGTH = 168
HORIZON = 1


def load_dataframes(features_data_dir: Path) -> dict[str, pd.DataFrame]:
    return {file.stem: pd.read_parquet(file) for file in features_data_dir.glob("*.parquet")}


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


def normalize_data(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)
    return train_scaled, val_scaled, test_scaled, scaler


class CryptoDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_length: int, horizon: int):
        self.data = torch.from_numpy(data).float()
        self.seq_length = seq_length
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.data) - self.seq_length - self.horizon + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.seq_length]
        curr_close = self.data[idx + self.seq_length - 1, 3]
        future_close = self.data[idx + self.seq_length + self.horizon - 1, 3]
        y = torch.tensor(1.0 if future_close > curr_close else 0.0)
        return x, y


def create_datasets(seq_length: int, horizon: int) -> dict[str, dict[str, CryptoDataset]]:
    dataframes = load_dataframes(FEATURES_DATA_DIR)
    datasets = {}
    for symbol, df in dataframes.items():
        train_df, val_df, test_df = split_data(df, VAL_START_DATE, TEST_START_DATE)
        train_scaled, val_scaled, test_scaled, scaler = normalize_data(train_df, val_df, test_df)
        datasets[symbol] = {
            "train": CryptoDataset(train_scaled, seq_length, horizon),
            "val": CryptoDataset(val_scaled, seq_length, horizon),
            "test": CryptoDataset(test_scaled, seq_length, horizon),
        }
        joblib.dump(scaler, f"{symbol}_scaler.joblib")
    return datasets


if __name__ == "__main__":
    datasets = create_datasets(seq_length=SEQUENCE_LENGTH, horizon=HORIZON)
    for symbol, splits in datasets.items():
        for split, ds in splits.items():
            print(f"{symbol} {split}: {len(ds)} samples")
