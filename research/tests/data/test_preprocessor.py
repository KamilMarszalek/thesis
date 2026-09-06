import pandas as pd
import pytest

from research.data.preprocessor import (
    KLINES_COLUMNS,
    frequency_for_symbol,
    get_symbol_from_filename,
    get_ts_unit,
    get_year_and_month_from_filename,
    preprocess,
)


class TestGetSymbolFromFilename:
    def test_joins_first_two_parts(self):
        assert get_symbol_from_filename("BTCUSDT-1h-2024-03") == "BTCUSDT-1h"


class TestGetYearAndMonthFromFilename:
    def test_parses_year_and_month(self):
        assert get_year_and_month_from_filename("BTCUSDT-1h-2024-03") == (2024, 3)


class TestGetTsUnit:
    def test_before_2025_is_milliseconds(self):
        assert get_ts_unit(2024, 12) == "ms"
        assert get_ts_unit(2019, 1) == "ms"

    def test_from_2025_january_is_microseconds(self):
        assert get_ts_unit(2025, 1) == "us"
        assert get_ts_unit(2025, 2) == "us"


def _raw_frame(open_times: list[str]) -> pd.DataFrame:
    rows = []
    for ts in open_times:
        rows.append(
            {
                "open_time": pd.Timestamp(ts, tz="UTC"),
                "open": 10.0,
                "high": 12.0,
                "low": 9.0,
                "close": 11.0,
                "volume": 5.0,
                "close_time": pd.Timestamp(ts, tz="UTC"),
                "quote_volume": 50.0,
                "trades_count": 3.0,
                "taker_buy_base_vol": 2.0,
                "taker_buy_quote_vol": 20.0,
                "ignore": 0,
            }
        )
    return pd.DataFrame(rows, columns=KLINES_COLUMNS)


class TestPreprocess:
    def test_drops_helper_columns_and_sets_time_index(self):
        df = _raw_frame(["2024-01-01 00:00", "2024-01-01 01:00"])

        result = preprocess(df)

        assert result.index.name == "open_time"
        assert "close_time" not in result.columns
        assert "ignore" not in result.columns

    def test_resampling_fills_gap_and_flags_missing_candle(self):
        df = _raw_frame(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 03:00"])

        result = preprocess(df)

        gap_ts = pd.Timestamp("2024-01-01 02:00", tz="UTC")
        assert len(result) == 4
        assert result.loc[gap_ts, "is_missing_candle"]
        assert not result.loc[pd.Timestamp("2024-01-01 01:00", tz="UTC"), "is_missing_candle"]

    def test_gap_prices_forward_filled_and_volumes_zeroed(self):
        df = _raw_frame(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 03:00"])

        result = preprocess(df)

        gap_ts = pd.Timestamp("2024-01-01 02:00", tz="UTC")
        assert result.loc[gap_ts, "close"] == 11.0
        assert result.loc[gap_ts, "volume"] == 0.0
        assert result.loc[gap_ts, "quote_volume"] == 0.0

    def test_no_nan_remaining_after_gap_fill(self):
        df = _raw_frame(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 03:00"])

        result = preprocess(df)

        assert not result.isna().any().any()


class TestGetTsUnitBoundaryOrdering:
    def test_december_2024_precedes_microsecond_switch(self):
        assert get_ts_unit(2024, 12) != get_ts_unit(2025, 1)


class TestFrequencyFollowsTheSymbol:
    """The raw filename encodes the interval, so nothing else should have to be told twice."""

    def _frame(self, freq: str, periods: int = 6) -> pd.DataFrame:
        index = pd.date_range("2020-01-01", periods=periods, freq=freq, tz="UTC")
        return pd.DataFrame(
            {
                "open_time": index,
                "close_time": index,
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 1.0,
                "quote_volume": 1.0,
                "trades_count": 1,
                "taker_buy_base_vol": 1.0,
                "taker_buy_quote_vol": 1.0,
                "ignore": 0,
            }
        )

    def test_a_five_minute_frame_keeps_five_minute_spacing(self):
        out = preprocess(self._frame("5min"), expected_frequency="5min")

        assert out.index.to_series().diff().dropna().unique() == pd.Timedelta(minutes=5)

    def test_hourly_stays_the_default(self):
        out = preprocess(self._frame("1h"))

        assert out.index.to_series().diff().dropna().unique() == pd.Timedelta(hours=1)

    def test_the_interval_is_read_off_the_symbol(self):
        assert frequency_for_symbol("BTCUSDT-5m") == "5min"
        assert frequency_for_symbol("BTCUSDT-1h") == "1h"

    def test_an_unknown_suffix_is_refused_rather_than_guessed(self):
        with pytest.raises(ValueError, match="7q"):
            frequency_for_symbol("BTCUSDT-7q")
