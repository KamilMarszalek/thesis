import pytest

from research.data.constants import DOMAIN, MAX_MONTH, MAX_YEAR, MIN_MONTH, MIN_YEAR
from research.data.schema import (
    AggTradesChunk,
    DataChunk,
    MarketDataType,
    MarketType,
    TimeAgg,
    Timeframe,
    TimeInterval,
    is_in_valid_range,
)


class TestIsInValidRange:
    def test_inclusive_bounds(self):
        assert is_in_valid_range(1, 1, 3)
        assert is_in_valid_range(3, 1, 3)

    def test_outside_range(self):
        assert not is_in_valid_range(0, 1, 3)
        assert not is_in_valid_range(4, 1, 3)

    def test_raises_when_min_greater_than_max(self):
        with pytest.raises(ValueError, match="min_val cannot be greater"):
            is_in_valid_range(2, 3, 1)


class TestTimeInterval:
    def test_str_without_day_is_zero_padded(self):
        assert str(TimeInterval(2024, 3)) == "2024-03"

    def test_str_with_day_is_zero_padded(self):
        assert str(TimeInterval(2024, 3, 7)) == "2024-03-07"

    def test_raises_on_year_out_of_range(self):
        with pytest.raises(ValueError, match="year"):
            TimeInterval(MIN_YEAR - 1, 1)

    def test_raises_on_month_out_of_range(self):
        with pytest.raises(ValueError, match="month"):
            TimeInterval(2024, MAX_MONTH + 1)

    def test_accepts_boundary_values(self):
        TimeInterval(MIN_YEAR, MIN_MONTH)
        TimeInterval(MAX_YEAR, MAX_MONTH)


class TestDataChunk:
    def _chunk(self) -> DataChunk:
        return DataChunk(
            symbol="BTCUSDT",
            market_type=MarketType.SPOT,
            time_agg=TimeAgg.MONTHLY,
            market_data_type=MarketDataType.KLINES,
            timeframe=Timeframe.H1,
            time_interval=TimeInterval(2024, 3),
        )

    def test_file_name(self):
        assert self._chunk().file_name == "BTCUSDT-1h-2024-03.zip"

    def test_str_builds_full_url(self):
        assert str(self._chunk()) == (
            f"{DOMAIN}/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-03.zip"
        )

    def test_checksum_url_appends_suffix(self):
        assert self._chunk().checksum_url == str(self._chunk()) + ".CHECKSUM"


class TestAggTradesChunk:
    def _chunk(self) -> AggTradesChunk:
        return AggTradesChunk(
            symbol="BTCUSDT",
            market_type=MarketType.SPOT,
            time_agg=TimeAgg.MONTHLY,
            time_interval=TimeInterval(2024, 3),
        )

    def test_file_name_has_no_timeframe(self):
        assert self._chunk().file_name == "BTCUSDT-aggTrades-2024-03.zip"

    def test_str_builds_spot_monthly_url_without_timeframe(self):
        assert str(self._chunk()) == (
            f"{DOMAIN}/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-03.zip"
        )
        assert "/1h/" not in str(self._chunk())

    def test_checksum_url_appends_suffix(self):
        assert self._chunk().checksum_url == str(self._chunk()) + ".CHECKSUM"

    def test_file_name_does_not_collide_with_kline(self):
        kline = DataChunk(
            symbol="BTCUSDT",
            market_type=MarketType.SPOT,
            time_agg=TimeAgg.MONTHLY,
            market_data_type=MarketDataType.KLINES,
            timeframe=Timeframe.H1,
            time_interval=TimeInterval(2024, 3),
        )
        assert self._chunk().file_name != kline.file_name
