import numpy as np
import pandas as pd
import pytest
import torch

from research.models.dataset import (
    CryptoDataset,
    create_datasets_for_symbol,
    create_tabular_split,
    get_feature_columns,
    normalize_data,
    split_data,
)


def _hourly_frame(start: str, periods: int, **cols) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="1h", tz="UTC")
    if not cols:
        cols = {"close": np.arange(periods, dtype=float)}
    return pd.DataFrame(cols, index=index)


class TestSplitData:
    def test_boundaries_are_half_open(self):
        index = pd.date_range("2022-11-01", periods=200, freq="D", tz="UTC")
        df = pd.DataFrame({"close": np.arange(len(index), dtype=float)}, index=index)

        train, val, test = split_data(df, "2023-01-01", "2024-01-01")

        assert (train.index < pd.Timestamp("2023-01-01", tz="UTC")).all()
        assert (val.index >= pd.Timestamp("2023-01-01", tz="UTC")).all()
        assert (val.index < pd.Timestamp("2024-01-01", tz="UTC")).all()
        assert (test.index >= pd.Timestamp("2024-01-01", tz="UTC")).all()

    def test_partition_is_complete_and_disjoint(self):
        index = pd.date_range("2022-11-01", periods=200, freq="D", tz="UTC")
        df = pd.DataFrame({"close": np.arange(len(index), dtype=float)}, index=index)

        train, val, test = split_data(df, "2023-01-01", "2024-01-01")

        assert len(train) + len(val) + len(test) == len(df)
        recombined = pd.concat([train, val, test]).sort_index()
        pd.testing.assert_frame_equal(recombined, df.sort_index())

    def test_boundary_timestamp_goes_to_later_split(self):
        index = pd.DatetimeIndex(["2022-12-31", "2023-01-01", "2023-12-31", "2024-01-01"], tz="UTC")
        df = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)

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

    def test_includes_derived_volume_profile_features_in_order(self):
        vp_columns = [
            "vp_24h_dist_poc_pct",
            "vp_24h_va_width_pct",
            "vp_24h_position",
        ]
        df = pd.DataFrame(columns=["close", "target", *vp_columns])

        feature_cols = get_feature_columns(df)

        assert feature_cols == vp_columns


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


class TestCreateDatasetsForSymbol:
    def _labeled_frame(self, periods: int) -> pd.DataFrame:
        index = pd.date_range("2022-01-01", periods=periods, freq="1h", tz="UTC")
        return pd.DataFrame(
            {
                "rsi": np.linspace(10.0, 90.0, periods),
                "close": np.linspace(100.0, 200.0, periods),
                "target": np.tile([0, 1], periods // 2).astype("int8"),
            },
            index=index,
        )

    def test_split_dates_are_honoured(self):
        frame = self._labeled_frame(24 * 400)

        splits, _, _ = create_datasets_for_symbol(
            frame, seq_length=8, val_start="2022-06-01", test_start="2022-09-01"
        )

        expected_train = int((frame.index < pd.Timestamp("2022-06-01", tz="UTC")).sum())
        assert len(splits["train"]) == expected_train - 8 + 1

    def test_embargo_shortens_train_and_val_but_not_test(self):
        frame = self._labeled_frame(24 * 400)
        kwargs = {"seq_length": 8, "val_start": "2022-06-01", "test_start": "2022-09-01"}

        plain, _, _ = create_datasets_for_symbol(frame, **kwargs)
        embargoed, _, _ = create_datasets_for_symbol(frame, embargo_bars=24, **kwargs)

        assert len(embargoed["train"]) == len(plain["train"]) - 24
        assert len(embargoed["val"]) == len(plain["val"]) - 24
        assert len(embargoed["test"]) == len(plain["test"])

    def test_the_scaler_never_sees_embargoed_rows(self):
        frame = self._labeled_frame(24 * 400)
        val_start = pd.Timestamp("2022-06-01", tz="UTC")
        n_train = int((frame.index < val_start).sum())
        frame.iloc[n_train - 1, frame.columns.get_loc("rsi")] = 1e6
        kwargs = {"seq_length": 8, "val_start": "2022-06-01", "test_start": "2022-09-01"}

        _, feature_cols, poisoned = create_datasets_for_symbol(frame, **kwargs)
        _, _, embargoed = create_datasets_for_symbol(frame, embargo_bars=24, **kwargs)

        rsi = feature_cols.index("rsi")
        assert poisoned.mean_[rsi] > 100.0, "the outlier has to land inside the plain scaler"
        assert embargoed.mean_[rsi] < 100.0, "the embargo must keep it out"

    def test_train_start_bounds_the_train_split(self):
        frame = self._labeled_frame(24 * 800)
        kwargs = {"seq_length": 8, "val_start": "2023-01-01", "test_start": "2024-01-01"}

        splits, _, _ = create_datasets_for_symbol(frame, train_start="2022-01-01", **kwargs)

        lower = pd.Timestamp("2022-01-01", tz="UTC")
        upper = pd.Timestamp("2023-01-01", tz="UTC")
        expected_train = int(((frame.index >= lower) & (frame.index < upper)).sum())
        assert len(splits["train"]) == expected_train - 8 + 1

    def test_omitting_train_start_reproduces_the_unbounded_train_span(self):
        frame = self._labeled_frame(24 * 800)
        kwargs = {"seq_length": 8, "val_start": "2023-01-01", "test_start": "2024-01-01"}

        explicit_none, _, _ = create_datasets_for_symbol(frame, train_start=None, **kwargs)
        omitted, _, _ = create_datasets_for_symbol(frame, **kwargs)

        assert len(explicit_none["train"]) == len(omitted["train"])

    def test_defaults_reproduce_the_frozen_phase_two_split(self):
        frame = self._labeled_frame(24 * 750)

        splits_explicit, _, _ = create_datasets_for_symbol(
            frame, seq_length=8, val_start="2023-01-01", test_start="2024-01-01"
        )
        splits_default, _, _ = create_datasets_for_symbol(frame, seq_length=8)

        assert len(splits_default["train"]) == len(splits_explicit["train"])


class TestCreateTabularSplit:
    def _labeled_frame(self, periods: int = 400) -> pd.DataFrame:
        index = pd.date_range("2022-12-01", periods=periods, freq="1h", tz="UTC")
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {
                "close": rng.normal(size=periods),
                "log_return_1h": rng.normal(size=periods),
                "rsi": rng.normal(size=periods),
                "target": rng.integers(0, 2, size=periods).astype("int8"),
                "future_return": rng.normal(size=periods),
            },
            index=index,
        )

    def test_the_embargo_removes_the_last_bars_of_the_training_span(self):
        df = self._labeled_frame()
        val_start = df.index[200].isoformat()
        test_start = df.index[300].isoformat()

        without = create_tabular_split(df, val_start, test_start, embargo_bars=0)
        with_embargo = create_tabular_split(df, val_start, test_start, embargo_bars=12)

        assert len(with_embargo.train_x) == len(without.train_x) - 12

    def test_no_training_row_survives_into_the_validation_span(self):
        df = self._labeled_frame()
        val_start = df.index[200]
        test_start = df.index[300]

        split = create_tabular_split(df, val_start.isoformat(), test_start.isoformat(), 12)

        assert split.train_index.max() < val_start
        assert split.val_index.min() >= val_start

    def test_the_columns_match_what_the_sequence_pipeline_feeds_the_network(self):
        df = self._labeled_frame()
        val_start = df.index[200].isoformat()
        test_start = df.index[300].isoformat()

        split = create_tabular_split(df, val_start, test_start, embargo_bars=0)

        assert split.feature_cols == get_feature_columns(df)
        assert split.train_x.shape[1] == len(split.feature_cols)

    def test_targets_line_up_with_their_own_rows(self):
        df = self._labeled_frame()
        val_start = df.index[200].isoformat()
        test_start = df.index[300].isoformat()

        split = create_tabular_split(df, val_start, test_start, embargo_bars=0)

        expected = df.loc[split.val_index, "target"].to_numpy()
        assert np.array_equal(split.val_y, expected)
