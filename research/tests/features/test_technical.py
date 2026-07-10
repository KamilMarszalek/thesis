import numpy as np
import pandas as pd
import pytest

from research.features.technical import (
    add_candle_features,
    add_return_features,
    add_volatility_features,
    add_volume_features,
    enrich_technical_indicators,
)


def _frame(**cols) -> pd.DataFrame:
    length = len(next(iter(cols.values())))
    index = pd.date_range("2022-01-01", periods=length, freq="1h", tz="UTC")
    return pd.DataFrame(cols, index=index)


def _ohlcv_frame(periods: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 1, periods))
    close = np.abs(close) + 1.0
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    quote_volume = rng.uniform(1_000, 10_000, periods)
    taker_buy_quote_vol = quote_volume * rng.uniform(0.3, 0.7, periods)
    trades_count = rng.integers(10, 1_000, periods)
    return _frame(
        open=open_,
        high=high,
        low=low,
        close=close,
        quote_volume=quote_volume,
        taker_buy_quote_vol=taker_buy_quote_vol,
        trades_count=trades_count,
    )


class TestAddReturnFeatures:
    def test_log_return_matches_shifted_close(self):
        df = _frame(close=[1.0, 2.0, 4.0, 8.0])

        result = add_return_features(df)

        assert result["log_return_1h"].iloc[1] == pytest.approx(np.log(2.0))
        assert result["log_return_3h"].iloc[3] == pytest.approx(np.log(8.0 / 1.0))

    def test_leading_rows_are_nan(self):
        df = _frame(close=[1.0, 2.0, 4.0])

        result = add_return_features(df)

        assert np.isnan(result["log_return_1h"].iloc[0])


class TestAddCandleFeatures:
    def test_formulas_match_hand_computed_values(self):
        df = _frame(open=[10.0], high=[13.0], low=[9.0], close=[12.0])

        result = add_candle_features(df)

        assert result["hl_range"].iloc[0] == pytest.approx((13.0 - 9.0) / 12.0)
        assert result["oc_return"].iloc[0] == pytest.approx((12.0 - 10.0) / 10.0)
        assert result["upper_shadow"].iloc[0] == pytest.approx((13.0 - 12.0) / 12.0)
        assert result["lower_shadow"].iloc[0] == pytest.approx((10.0 - 9.0) / 12.0)


class TestAddVolatilityFeatures:
    def test_raises_when_log_return_missing(self):
        df = _frame(close=[1.0, 2.0, 3.0])

        with pytest.raises(ValueError, match="log_return_1h"):
            add_volatility_features(df)

    def test_adds_volatility_columns_when_log_return_present(self):
        df = _frame(close=np.arange(1, 200, dtype=float))
        df = add_return_features(df)

        result = add_volatility_features(df)

        assert "volatility_24h" in result.columns
        assert "volatility_168h" in result.columns


class TestTakerBuyRatio:
    def test_normal_ratio(self):
        df = _frame(taker_buy_quote_vol=[6.0], quote_volume=[10.0], trades_count=[5])

        result = add_volume_features(df)

        assert result["taker_buy_ratio"].iloc[0] == pytest.approx(0.6)

    def test_zero_quote_volume_yields_nan_not_inf(self):
        df = _frame(taker_buy_quote_vol=[5.0], quote_volume=[0.0], trades_count=[5])

        result = add_volume_features(df)

        assert np.isnan(result["taker_buy_ratio"].iloc[0])

    def test_ratio_is_clipped_to_unit_interval(self):
        df = _frame(taker_buy_quote_vol=[15.0], quote_volume=[10.0], trades_count=[5])

        result = add_volume_features(df)

        assert result["taker_buy_ratio"].iloc[0] == 1.0


class TestEnrichTechnicalIndicators:
    def test_output_has_no_missing_values(self):
        df = _ohlcv_frame(periods=400)

        result = enrich_technical_indicators(df)

        assert not result.empty
        assert not result.isna().any().any()

    def test_expected_feature_columns_present(self):
        df = _ohlcv_frame(periods=400)

        result = enrich_technical_indicators(df)

        for col in ["log_return_1h", "volatility_168h", "rsi", "macd_pct", "taker_buy_ratio"]:
            assert col in result.columns
