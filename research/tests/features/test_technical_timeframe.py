import numpy as np
import pandas as pd
import pytest

from research.features.technical import (
    RETURN_WINDOWS_MINUTES,
    bars_for_minutes,
    enrich_technical_indicators,
    window_label,
)
from research.models.dataset import get_feature_columns

FROZEN_COLUMNS = [
    "log_return_1h",
    "log_return_3h",
    "log_return_6h",
    "log_return_12h",
    "log_return_24h",
    "log_return_168h",
    "hl_range",
    "oc_return",
    "upper_shadow",
    "lower_shadow",
    "volatility_24h",
    "volatility_168h",
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",
    "rsi",
    "bb_width",
    "bb_position",
    "atr_pct",
    "taker_buy_ratio",
]


def _ohlcv(freq: str, periods: int) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=periods, freq=freq, tz="UTC")
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, periods)))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1.0,
            "quote_volume": 1.0,
            "trades_count": 1,
            "taker_buy_base_vol": 0.5,
            "taker_buy_quote_vol": 0.5,
            "is_missing_candle": False,
        },
        index=index,
    )


class TestWindowLabel:
    def test_whole_hours_keep_the_frozen_naming(self):
        assert window_label(60) == "1h"
        assert window_label(10080) == "168h"

    def test_sub_hourly_windows_are_named_in_minutes(self):
        assert window_label(5) == "5m"
        assert window_label(30) == "30m"


class TestBarsForMinutes:
    def test_an_hourly_frame_needs_one_bar_per_hour(self):
        assert bars_for_minutes(_ohlcv("1h", 10).index, 60) == 1
        assert bars_for_minutes(_ohlcv("1h", 10).index, 10080) == 168

    def test_a_five_minute_frame_needs_twelve_bars_per_hour(self):
        assert bars_for_minutes(_ohlcv("5min", 10).index, 60) == 12
        assert bars_for_minutes(_ohlcv("5min", 10).index, 10080) == 2016

    def test_a_window_shorter_than_one_bar_is_refused(self):
        with pytest.raises(ValueError, match="shorter than one bar"):
            bars_for_minutes(_ohlcv("1h", 10).index, 5)


class TestFrozenHourlyOutputIsUnchanged:
    """The engine pins a features_hash, so the hourly column set must not move."""

    def test_the_hourly_feature_columns_are_exactly_the_frozen_set(self):
        out = enrich_technical_indicators(_ohlcv("1h", 400))

        assert [c for c in out.columns if c in FROZEN_COLUMNS] == FROZEN_COLUMNS

    def test_no_extra_model_feature_appears_for_hourly_data(self):
        """get_feature_columns is what reaches the model, so that is what must not move."""
        out = enrich_technical_indicators(_ohlcv("1h", 400))

        assert get_feature_columns(out) == ["is_missing_candle"] + FROZEN_COLUMNS


class TestFinerResolutionAddsSubHourlyFeatures:
    def test_a_five_minute_frame_gains_the_sub_hourly_returns(self):
        out = enrich_technical_indicators(_ohlcv("5min", 3000), RETURN_WINDOWS_MINUTES)

        assert "log_return_5m" in out.columns
        assert "log_return_15m" in out.columns

    def test_the_same_time_spans_survive_the_finer_sampling(self):
        out = enrich_technical_indicators(_ohlcv("5min", 3000), RETURN_WINDOWS_MINUTES)

        assert "log_return_1h" in out.columns
        assert "log_return_24h" in out.columns
