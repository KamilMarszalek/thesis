import numpy as np
import pandas as pd
import pytest

from research.data.validation import (
    validate_datetime_index,
    validate_no_missing_values,
    validate_ohlcv_values,
    validate_processed_dataframe,
    validate_processed_file,
)

VOLUME_COLS = [
    "volume",
    "quote_volume",
    "trades_count",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
]


def _valid_frame(periods: int = 5) -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=periods, freq="1h", tz="UTC")
    data = {
        "open": np.full(periods, 10.0),
        "high": np.full(periods, 12.0),
        "low": np.full(periods, 9.0),
        "close": np.full(periods, 11.0),
    }
    for col in VOLUME_COLS:
        data[col] = np.full(periods, 1.0)
    return pd.DataFrame(data, index=index)


class TestValidateDatetimeIndex:
    def test_passes_on_valid_index(self):
        validate_datetime_index(_valid_frame())

    def test_raises_on_non_datetime_index(self):
        df = _valid_frame().reset_index(drop=True)
        with pytest.raises(ValueError, match="DatetimeIndex"):
            validate_datetime_index(df)

    def test_raises_on_unsorted_index(self):
        df = _valid_frame().iloc[::-1]
        with pytest.raises(ValueError, match="sorted"):
            validate_datetime_index(df)

    def test_raises_on_duplicate_index(self):
        df = _valid_frame(3)
        df = pd.concat([df, df.iloc[[0]]]).sort_index()
        with pytest.raises(ValueError, match="duplicates"):
            validate_datetime_index(df)

    def test_raises_on_timezone_naive_index(self):
        df = _valid_frame()
        df.index = df.index.tz_localize(None)
        with pytest.raises(ValueError, match="timezone-aware"):
            validate_datetime_index(df)


class TestValidateOhlcvValues:
    def test_passes_on_valid_values(self):
        validate_ohlcv_values(_valid_frame())

    def test_raises_when_high_below_low(self):
        df = _valid_frame()
        df.iloc[0, df.columns.get_loc("high")] = 1.0
        with pytest.raises(ValueError, match="high < low"):
            validate_ohlcv_values(df)

    def test_raises_on_non_positive_price(self):
        df = _valid_frame()
        df.iloc[0, df.columns.get_loc("open")] = 0.0
        with pytest.raises(ValueError, match="positive"):
            validate_ohlcv_values(df)

    def test_raises_on_negative_volume(self):
        df = _valid_frame()
        df.iloc[0, df.columns.get_loc("volume")] = -1.0
        with pytest.raises(ValueError, match="negative"):
            validate_ohlcv_values(df)


class TestValidateNoMissingValues:
    def test_passes_when_no_nan(self):
        validate_no_missing_values(_valid_frame())

    def test_raises_when_nan_present(self):
        df = _valid_frame()
        df.iloc[0, df.columns.get_loc("close")] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            validate_no_missing_values(df)


class TestValidateProcessedFile:
    def test_passes_on_valid_parquet(self, tmp_path):
        path = tmp_path / "BTCUSDT-1h.parquet"
        _valid_frame().to_parquet(path)
        validate_processed_file(path)

    def test_raises_on_invalid_parquet(self, tmp_path):
        df = _valid_frame()
        df.iloc[0, df.columns.get_loc("high")] = 1.0
        path = tmp_path / "BTCUSDT-1h.parquet"
        df.to_parquet(path)
        with pytest.raises(ValueError):
            validate_processed_file(path)

    def test_processed_dataframe_runs_all_checks(self):
        validate_processed_dataframe(_valid_frame())
