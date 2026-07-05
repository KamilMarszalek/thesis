import numpy as np
import pandas as pd

from research.features.labels import add_binary_target, add_future_return


def _close_frame(values: list[float]) -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=len(values), freq="1h", tz="UTC")
    return pd.DataFrame({"close": values}, index=index)


class TestAddFutureReturn:
    def test_matches_log_ratio_of_shifted_close(self):
        df = _close_frame([1.0, 2.0, 4.0])

        result = add_future_return(df, horizon=1)

        assert result["future_return"].iloc[0] == np.log(2.0 / 1.0)
        assert result["future_return"].iloc[1] == np.log(4.0 / 2.0)

    def test_last_horizon_rows_are_nan(self):
        df = _close_frame([1.0, 2.0, 4.0, 8.0])

        result = add_future_return(df, horizon=2)

        assert result["future_return"].iloc[-2:].isna().all()
        assert result["future_return"].iloc[:-2].notna().all()

    def test_does_not_mutate_input(self):
        df = _close_frame([1.0, 2.0, 4.0])

        add_future_return(df, horizon=1)

        assert "future_return" not in df.columns


class TestAddBinaryTarget:
    def test_positive_future_return_is_one(self):
        df = _close_frame([1.0, 2.0, 3.0])

        result = add_binary_target(df, horizon=1, threshold=0.0)

        assert (result["target"] == 1).all()

    def test_non_positive_future_return_is_zero(self):
        df = _close_frame([4.0, 2.0, 1.0])

        result = add_binary_target(df, horizon=1, threshold=0.0)

        assert (result["target"] == 0).all()

    def test_return_exactly_at_threshold_is_zero(self):
        df = _close_frame([10.0, 10.0, 10.0])

        result = add_binary_target(df, horizon=1, threshold=0.0)

        assert (result["target"] == 0).all()

    def test_target_is_int8(self):
        df = _close_frame([1.0, 2.0, 3.0])

        result = add_binary_target(df, horizon=1, threshold=0.0)

        assert result["target"].dtype == np.int8

    def test_rows_without_future_return_are_dropped(self):
        df = _close_frame([1.0, 2.0, 4.0, 8.0])

        result = add_binary_target(df, horizon=2, threshold=0.0)

        assert len(result) == len(df) - 2
        assert result["target"].notna().all()
