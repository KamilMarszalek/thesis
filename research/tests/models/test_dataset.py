import numpy as np
import pandas as pd
import pytest
import torch

from research.models.dataset import (
    CryptoDataset,
    get_feature_columns,
    normalize_data,
    split_data,
)


def _hourly_frame(start: str, periods: int, **cols) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="1h", tz="UTC")
    if not cols:
        cols = {"close": np.arange(periods, dtype=float)}
    return pd.DataFrame(cols, index=index)


def _split_frame(index: pd.DatetimeIndex, target_end_time) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "close": np.arange(len(index), dtype=float),
            "target_end_time": pd.DatetimeIndex(target_end_time),
        },
        index=index,
    )


class TestSplitData:
    def test_raises_when_target_end_time_missing(self):
        index = pd.date_range("2022-11-01", periods=10, freq="D", tz="UTC")
        df = pd.DataFrame({"close": np.arange(len(index), dtype=float)}, index=index)

        with pytest.raises(ValueError, match="target_end_time"):
            split_data(df, "2023-01-01", "2024-01-01")

    def test_boundaries_are_half_open(self):
        index = pd.date_range("2022-11-01", periods=200, freq="D", tz="UTC")
        df = _split_frame(index, index + pd.Timedelta(days=1))

        train, val, test = split_data(df, "2023-01-01", "2024-01-01")

        assert (train.index < pd.Timestamp("2023-01-01", tz="UTC")).all()
        assert (val.index >= pd.Timestamp("2023-01-01", tz="UTC")).all()
        assert (val.index < pd.Timestamp("2024-01-01", tz="UTC")).all()
        assert (test.index >= pd.Timestamp("2024-01-01", tz="UTC")).all()

    def test_splits_are_disjoint(self):
        index = pd.date_range("2022-11-01", periods=200, freq="D", tz="UTC")
        df = _split_frame(index, index + pd.Timedelta(days=1))

        train, val, test = split_data(df, "2023-01-01", "2024-01-01")

        combined = train.index.union(val.index).union(test.index)
        assert len(combined) == len(train) + len(val) + len(test)

    def test_purges_rows_whose_label_window_crosses_boundary(self):
        index = pd.DatetimeIndex(
            ["2022-12-30", "2022-12-31", "2023-01-01", "2023-12-31", "2024-01-01"],
            tz="UTC",
        )
        # 2022-12-31's label ends after val_start, and 2023-12-31's label ends
        # after test_start: both leak across a boundary and must be purged.
        target_end_time = pd.DatetimeIndex(
            ["2022-12-31", "2023-01-02", "2023-01-02", "2024-01-02", "2024-01-02"],
            tz="UTC",
        )
        df = _split_frame(index, target_end_time)

        train, val, test = split_data(df, "2023-01-01", "2024-01-01")

        assert train.index.tolist() == [pd.Timestamp("2022-12-30", tz="UTC")]
        assert val.index.tolist() == [pd.Timestamp("2023-01-01", tz="UTC")]
        assert test.index.tolist() == [pd.Timestamp("2024-01-01", tz="UTC")]

    def test_boundary_timestamp_goes_to_later_split(self):
        index = pd.DatetimeIndex(["2022-12-31", "2023-01-01", "2023-12-31", "2024-01-01"], tz="UTC")
        # Label windows close on the same bar, so nothing is purged and rows are
        # assigned purely by their own timestamp.
        df = _split_frame(index, index)

        train, val, test = split_data(df, "2023-01-01", "2024-01-01")

        assert train.index.tolist() == [pd.Timestamp("2022-12-31", tz="UTC")]
        assert val.index.tolist() == [
            pd.Timestamp("2023-01-01", tz="UTC"),
            pd.Timestamp("2023-12-31", tz="UTC"),
        ]
        assert test.index.tolist() == [pd.Timestamp("2024-01-01", tz="UTC")]


class TestGetFeatureColumns:
    def test_excludes_target_and_future_return(self):
        df = pd.DataFrame(columns=["target", "future_return", "rsi", "macd_pct"])

        feature_cols = get_feature_columns(df)

        assert "target" not in feature_cols
        assert "future_return" not in feature_cols

    def test_excludes_all_non_feature_columns(self):
        df = pd.DataFrame(
            columns=[
                "target",
                "future_return",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_volume",
                "trades_count",
                "taker_buy_base_vol",
                "taker_buy_quote_vol",
                "macd",
                "macd_signal",
                "macd_hist",
                "bb_upper",
                "bb_mid",
                "bb_lower",
                "atr",
                "rsi",
                "macd_pct",
                "bb_position",
                "taker_buy_ratio",
            ]
        )

        feature_cols = get_feature_columns(df)

        assert set(feature_cols) == {"rsi", "macd_pct", "bb_position", "taker_buy_ratio"}


class TestNormalizeData:
    def test_scaler_is_fit_on_train_only(self):
        feature_cols = ["f"]
        train_df = _hourly_frame("2022-01-01", 4, f=[0.0, 10.0, 0.0, 10.0])
        val_df = _hourly_frame("2022-02-01", 2, f=[100.0, 200.0])
        test_df = _hourly_frame("2022-03-01", 2, f=[-50.0, 50.0])

        train_scaled, val_scaled, test_scaled, scaler = normalize_data(
            train_df, val_df, test_df, feature_cols
        )

        assert scaler.mean_[0] == pytest.approx(5.0)
        assert scaler.scale_[0] == pytest.approx(5.0)

    def test_val_and_test_transformed_with_train_statistics(self):
        feature_cols = ["f"]
        train_df = _hourly_frame("2022-01-01", 4, f=[0.0, 10.0, 0.0, 10.0])
        val_df = _hourly_frame("2022-02-01", 2, f=[100.0, 200.0])
        test_df = _hourly_frame("2022-03-01", 2, f=[-50.0, 50.0])

        train_scaled, val_scaled, test_scaled, _ = normalize_data(
            train_df, val_df, test_df, feature_cols
        )

        np.testing.assert_allclose(train_scaled[:, 0], [-1.0, 1.0, -1.0, 1.0])
        np.testing.assert_allclose(val_scaled[:, 0], (np.array([100.0, 200.0]) - 5.0) / 5.0)
        np.testing.assert_allclose(test_scaled[:, 0], (np.array([-50.0, 50.0]) - 5.0) / 5.0)


class TestCryptoDataset:
    def _dataset(self, n=5, features_dim=2, seq_length=3):
        features = np.arange(n * features_dim, dtype=np.float32).reshape(n, features_dim)
        targets = np.arange(n, dtype=np.float32)
        return CryptoDataset(features, targets, seq_length), features, targets

    def test_length_is_number_of_windows(self):
        ds, _, _ = self._dataset(n=5, seq_length=3)
        assert len(ds) == 5 - 3 + 1

    def test_first_window_covers_leading_rows_with_last_step_label(self):
        ds, features, targets = self._dataset(n=5, seq_length=3)
        x, y = ds[0]
        np.testing.assert_array_equal(x.numpy(), features[0:3])
        assert y.item() == targets[2]

    def test_last_window_label_is_final_target(self):
        ds, features, targets = self._dataset(n=5, seq_length=3)
        last_idx = len(ds) - 1
        x, y = ds[last_idx]
        np.testing.assert_array_equal(x.numpy(), features[last_idx : last_idx + 3])
        assert y.item() == targets[-1]

    def test_returns_float_tensors(self):
        ds, _, _ = self._dataset()
        x, y = ds[0]
        assert isinstance(x, torch.Tensor) and x.dtype == torch.float32
        assert isinstance(y, torch.Tensor) and y.dtype == torch.float32

    def test_raises_on_length_mismatch(self):
        features = np.zeros((5, 2), dtype=np.float32)
        targets = np.zeros(4, dtype=np.float32)
        with pytest.raises(ValueError, match="same length"):
            CryptoDataset(features, targets, seq_length=3)

    def test_raises_when_shorter_than_sequence(self):
        features = np.zeros((2, 2), dtype=np.float32)
        targets = np.zeros(2, dtype=np.float32)
        with pytest.raises(ValueError, match="too short"):
            CryptoDataset(features, targets, seq_length=3)

    def test_single_window_when_length_equals_sequence(self):
        ds, features, targets = self._dataset(n=3, seq_length=3)
        assert len(ds) == 1
        x, y = ds[0]
        np.testing.assert_array_equal(x.numpy(), features)
        assert y.item() == targets[-1]
