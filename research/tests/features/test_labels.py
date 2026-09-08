import numpy as np
import pandas as pd
import pytest

from research.features.labels import (
    add_binary_target,
    add_future_return,
    add_realized_volatility_target,
    add_terminal_move_target,
    build_labels,
)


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


def _intraday(values: list[float], freq: str = "5min") -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.DataFrame({"close": values}, index=index)


class TestAddRealizedVolatilityTarget:
    """RV must describe the same future window the directional label describes.

    add_future_return uses log(close[t+h] / close[t]); close(t) is the price at the END of
    bar t, so the window is (end of t, end of t+h]. The volatility target has to cover exactly
    that span, or the two formulations would not be comparable.
    """

    def test_the_target_covers_the_same_window_as_the_directional_label(self):
        hourly = _close_frame([1.0] * 5)
        # one 5-minute bar per 5 minutes over 5 hours, constant except inside hour 2
        prices = [100.0] * 61
        for i in range(24, 36):
            prices[i] = 101.0
        intraday = _intraday(prices)

        out = add_realized_volatility_target(hourly, horizon=1, intraday=intraday)

        # the move sits inside hour 2, so only the bar whose future window is hour 2 sees it
        moved = out["realized_volatility"] > 0
        assert moved.sum() > 0
        assert not moved.iloc[0]

    def test_constant_prices_give_zero_volatility(self):
        hourly = _close_frame([1.0] * 5)
        intraday = _intraday([100.0] * 61)

        out = add_realized_volatility_target(hourly, horizon=2, intraday=intraday)

        assert (out["realized_volatility"].dropna() == 0.0).all()

    def test_it_is_the_root_of_summed_squared_intraday_returns(self):
        hourly = _close_frame([1.0] * 4)
        prices = [100.0] * 37
        prices[13] = 110.0  # one jump inside hour 1, then back
        intraday = _intraday(prices)

        out = add_realized_volatility_target(hourly, horizon=1, intraday=intraday)

        r = np.diff(np.log(prices[12:25]))
        assert out["realized_volatility"].iloc[0] == pytest.approx(np.sqrt((r**2).sum()))

    def test_rows_without_a_full_future_window_are_dropped(self):
        hourly = _close_frame([1.0] * 5)
        intraday = _intraday([100.0] * 61)

        out = add_realized_volatility_target(hourly, horizon=2, intraday=intraday)

        assert len(out) == 3

    def test_a_gap_in_the_intraday_series_is_refused_not_filled(self):
        hourly = _close_frame([1.0] * 5)
        intraday = _intraday([100.0] * 61).drop(index=pd.Timestamp("2022-01-01 01:05", tz="UTC"))

        with pytest.raises(ValueError, match="intraday"):
            add_realized_volatility_target(hourly, horizon=1, intraday=intraday)

    def test_the_target_column_is_excluded_from_features(self):
        from research.models.dataset import NON_FEATURE_COLS

        assert "realized_volatility" in NON_FEATURE_COLS


class TestBuildLabelsTargetModes:
    def _tree(self, tmp_path):
        features = tmp_path / "features"
        features.mkdir()
        index = pd.date_range("2022-01-01", periods=200, freq="1h", tz="UTC")
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(index))))
        pd.DataFrame({"close": close, "rsi": 50.0}, index=index).to_parquet(
            features / "BTCUSDT-1h.parquet"
        )
        intraday_dir = tmp_path / "intraday"
        intraday_dir.mkdir()
        fine = pd.date_range("2022-01-01", periods=200 * 12 + 1, freq="5min", tz="UTC")
        pd.DataFrame(
            {"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.0006, len(fine))))}, index=fine
        ).to_parquet(intraday_dir / "BTCUSDT-5m.parquet")
        return features, intraday_dir

    def test_direction_mode_still_produces_the_binary_target(self, tmp_path):
        features, _ = self._tree(tmp_path)
        out = tmp_path / "labeled"

        build_labels(features, out, horizon=4, threshold=0.0)

        saved = pd.read_parquet(out / "BTCUSDT-1h.parquet")
        assert "target" in saved.columns
        assert saved["target"].isin([0, 1]).all()

    def test_volatility_mode_produces_a_non_negative_continuous_target(self, tmp_path):
        features, intraday = self._tree(tmp_path)
        out = tmp_path / "labeled"

        build_labels(
            features, out, horizon=4, threshold=0.0, target="volatility", intraday_dir=intraday
        )

        saved = pd.read_parquet(out / "BTCUSDT-1h.parquet")
        assert "realized_volatility" in saved.columns
        assert (saved["realized_volatility"] >= 0).all()
        assert saved["realized_volatility"].nunique() > 10

    def test_volatility_mode_without_intraday_data_is_refused(self, tmp_path):
        features, _ = self._tree(tmp_path)

        with pytest.raises(ValueError, match="intraday"):
            build_labels(
                features,
                tmp_path / "out",
                horizon=4,
                threshold=0.0,
                target="volatility",
                intraday_dir=None,
            )

    def test_an_unknown_target_names_the_valid_ones(self, tmp_path):
        features, _ = self._tree(tmp_path)

        with pytest.raises(ValueError, match="direction"):
            build_labels(features, tmp_path / "out", horizon=4, threshold=0.0, target="sideways")


class TestAddTerminalMoveTarget:
    """What a hold-to-expiry straddle actually pays: displacement, not path length."""

    def test_it_is_the_absolute_future_log_return(self):
        df = _close_frame([1.0, 2.0, 1.0])

        out = add_terminal_move_target(df, horizon=1)

        assert out["terminal_move"].iloc[0] == pytest.approx(abs(np.log(2.0)))
        assert out["terminal_move"].iloc[1] == pytest.approx(abs(np.log(0.5)))

    def test_direction_does_not_matter(self):
        up = add_terminal_move_target(_close_frame([1.0, 2.0]), horizon=1)
        down = add_terminal_move_target(_close_frame([2.0, 1.0]), horizon=1)

        assert up["terminal_move"].iloc[0] == pytest.approx(down["terminal_move"].iloc[0])

    def test_it_covers_the_same_window_as_the_directional_label(self):
        df = _close_frame([1.0, 2.0, 4.0, 8.0])

        move = add_terminal_move_target(df, horizon=2)
        ret = add_future_return(df, horizon=2)

        assert move["terminal_move"].iloc[0] == pytest.approx(abs(ret["future_return"].iloc[0]))

    def test_rows_without_a_full_future_window_are_dropped(self):
        out = add_terminal_move_target(_close_frame([1.0] * 5), horizon=2)

        assert len(out) == 3

    def test_the_target_is_excluded_from_features(self):
        from research.models.dataset import NON_FEATURE_COLS

        assert "terminal_move" in NON_FEATURE_COLS
