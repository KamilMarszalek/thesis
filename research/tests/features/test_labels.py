import numpy as np
import pandas as pd
import pytest

from research.features.labels import (
    FUTURE_RETURN_COL,
    TARGET_COL,
    TARGET_END_TIME_COL,
    add_cost_aware_target,
    add_executable_return,
    add_profitable_long_target,
)


def _build_frame(
    opens: list[float],
) -> pd.DataFrame:
    index = pd.date_range(
        "2024-01-01",
        periods=len(opens),
        freq="1h",
        tz="UTC",
    )

    return pd.DataFrame(
        {
            "open": opens,
            "high": opens,
            "low": opens,
            "close": opens,
        },
        index=index,
    )


def test_executable_return_uses_next_open() -> None:
    df = _build_frame([100.0, 101.0, 102.0, 104.0, 105.0])

    result = add_executable_return(
        df,
        horizon=2,
    )

    expected = np.log(104.0 / 101.0)

    assert result.iloc[0][FUTURE_RETURN_COL] == pytest.approx(expected)

    assert result.iloc[0][TARGET_END_TIME_COL] == df.index[3]


def test_profitable_long_target_labels_every_row() -> None:
    df = _build_frame(
        [
            100.0,
            100.0,
            101.0,
            99.0,
            102.0,
            103.0,
        ]
    )

    result = add_profitable_long_target(
        df,
        horizon=1,
        threshold=0.005,
    )

    assert not result[TARGET_COL].isna().any()
    assert set(result[TARGET_COL].unique()) <= {0, 1}


def test_threshold_cannot_be_negative() -> None:
    df = _build_frame([100.0, 101.0, 102.0])

    with pytest.raises(
        ValueError,
        match="threshold cannot be negative",
    ):
        add_profitable_long_target(
            df,
            horizon=1,
            threshold=-0.1,
        )


def _open_frame(values: list[float]) -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=len(values), freq="1h", tz="UTC")
    return pd.DataFrame({"open": values}, index=index)


class TestAddExecutableReturn:
    def test_matches_log_ratio_of_shifted_open(self):
        df = _open_frame([1.0, 2.0, 4.0, 8.0])

        result = add_executable_return(df, horizon=1)

        # entry = next open, exit = open one horizon later
        assert result["future_return"].iloc[0] == np.log(4.0 / 2.0)
        assert result["future_return"].iloc[1] == np.log(8.0 / 4.0)

    def test_last_horizon_plus_one_rows_are_nan(self):
        df = _open_frame([1.0, 2.0, 4.0, 8.0, 16.0])

        result = add_executable_return(df, horizon=2)

        assert result["future_return"].iloc[-3:].isna().all()
        assert result["future_return"].iloc[:-3].notna().all()

    def test_sets_target_end_time(self):
        df = _open_frame([1.0, 2.0, 4.0, 8.0])

        result = add_executable_return(df, horizon=1)

        assert result["target_end_time"].iloc[0] == df.index[2]
        assert pd.isna(result["target_end_time"].iloc[-1])

    def test_raises_for_non_positive_horizon(self):
        df = _open_frame([1.0, 2.0, 4.0])

        with pytest.raises(ValueError):
            add_executable_return(df, horizon=0)

    def test_does_not_mutate_input(self):
        df = _open_frame([1.0, 2.0, 4.0])

        add_executable_return(df, horizon=1)

        assert "future_return" not in df.columns
        assert "target_end_time" not in df.columns


class TestAddCostAwareTarget:
    def test_positive_future_return_is_one(self):
        df = _open_frame([1.0, 2.0, 3.0, 4.0])

        result = add_cost_aware_target(df, horizon=1, threshold=0.0)

        assert (result["target"] == 1).all()

    def test_non_positive_future_return_is_zero(self):
        df = _open_frame([8.0, 4.0, 2.0, 1.0])

        result = add_cost_aware_target(df, horizon=1, threshold=0.0)

        assert (result["target"] == 0).all()

    def test_return_exactly_at_threshold_is_zero(self):
        df = _open_frame([10.0, 10.0, 10.0, 10.0])

        result = add_cost_aware_target(df, horizon=1, threshold=0.0)

        assert (result["target"] == 0).all()

    def test_target_is_int8(self):
        df = _open_frame([1.0, 2.0, 3.0, 4.0])

        result = add_cost_aware_target(df, horizon=1, threshold=0.0)

        assert result["target"].dtype == np.int8

    def test_rows_without_future_return_are_dropped(self):
        df = _open_frame([1.0, 2.0, 4.0, 8.0, 16.0])

        result = add_cost_aware_target(df, horizon=2, threshold=0.0)

        assert len(result) == len(df) - 3
        assert result["target"].notna().all()

    def test_raises_for_negative_threshold(self):
        df = _open_frame([1.0, 2.0, 3.0, 4.0])

        with pytest.raises(ValueError):
            add_cost_aware_target(df, horizon=1, threshold=-0.1)
