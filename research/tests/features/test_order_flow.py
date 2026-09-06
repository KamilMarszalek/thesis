import numpy as np
import pandas as pd
import pytest

from research.features.order_flow import (
    ORDER_FLOW_COLUMNS,
    add_order_flow_features,
    aggregate_five_minute_flow,
)


def _trades(rows: list[tuple[str, float, float, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r[0] for r in rows], utc=True),
            "price": [r[1] for r in rows],
            "quantity": [r[2] for r in rows],
            "quote_volume": [r[1] * r[2] for r in rows],
            "is_buyer_maker": [r[3] for r in rows],
        }
    )


class TestAggregateFiveMinuteFlow:
    def test_a_maker_buyer_means_the_seller_was_the_aggressor(self):
        """Binance reports is_buyer_maker; the taker is the other side."""
        flow = aggregate_five_minute_flow(_trades([("2020-01-01 00:00:00", 100.0, 2.0, True)]))

        assert flow["sell_volume"].sum() == 2.0
        assert flow["buy_volume"].sum() == 0.0

    def test_a_maker_seller_means_the_buyer_was_the_aggressor(self):
        flow = aggregate_five_minute_flow(_trades([("2020-01-01 00:00:00", 100.0, 3.0, False)]))

        assert flow["buy_volume"].sum() == 3.0
        assert flow["sell_volume"].sum() == 0.0

    def test_trades_land_in_their_own_five_minute_bucket(self):
        flow = aggregate_five_minute_flow(
            _trades(
                [
                    ("2020-01-01 00:04:59", 100.0, 1.0, False),
                    ("2020-01-01 00:05:00", 100.0, 1.0, False),
                ]
            )
        )

        assert list(flow.index) == [
            pd.Timestamp("2020-01-01 00:00", tz="UTC"),
            pd.Timestamp("2020-01-01 00:05", tz="UTC"),
        ]

    def test_counts_are_kept_separately_per_side(self):
        flow = aggregate_five_minute_flow(
            _trades(
                [
                    ("2020-01-01 00:00:00", 100.0, 1.0, False),
                    ("2020-01-01 00:00:01", 100.0, 1.0, False),
                    ("2020-01-01 00:00:02", 100.0, 5.0, True),
                ]
            )
        )

        assert flow["buy_count"].sum() == 2
        assert flow["sell_count"].sum() == 1


def _hourly_frame(periods: int = 60) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=periods, freq="1h", tz="UTC")
    return pd.DataFrame({"close": np.linspace(100, 110, periods)}, index=index)


def _flow_frame(periods_hours: int = 60, buy: float = 1.0, sell: float = 1.0) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=periods_hours * 12, freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "buy_volume": buy,
            "sell_volume": sell,
            "buy_quote": buy * 100.0,
            "sell_quote": sell * 100.0,
            "buy_count": 10,
            "sell_count": 10,
        },
        index=index,
    )


class TestAddOrderFlowFeatures:
    def test_every_advertised_column_is_produced(self):
        out = add_order_flow_features(_hourly_frame(), _flow_frame())

        assert set(ORDER_FLOW_COLUMNS) <= set(out.columns)

    def test_balanced_flow_gives_zero_imbalance(self):
        out = add_order_flow_features(_hourly_frame(), _flow_frame(buy=1.0, sell=1.0))

        assert out["of_ofi_1h"].abs().max() == pytest.approx(0.0)

    def test_pure_buying_saturates_the_imbalance_at_one(self):
        out = add_order_flow_features(_hourly_frame(), _flow_frame(buy=1.0, sell=0.0))

        assert out["of_ofi_1h"].dropna().unique() == pytest.approx(1.0)

    def test_pure_selling_saturates_at_minus_one(self):
        out = add_order_flow_features(_hourly_frame(), _flow_frame(buy=0.0, sell=1.0))

        assert out["of_ofi_1h"].dropna().unique() == pytest.approx(-1.0)

    def test_an_hour_without_flow_data_is_refused_not_filled(self):
        flow = _flow_frame()
        with pytest.raises(ValueError, match="no order flow"):
            add_order_flow_features(_hourly_frame(periods=200), flow)

    def test_the_features_use_only_trades_inside_their_own_bar(self):
        """A burst in one hour must not move the single-hour imbalance of the previous one."""
        flow = _flow_frame(buy=1.0, sell=1.0)
        burst = pd.Timestamp("2020-01-01 05:00", tz="UTC")
        in_burst = (flow.index >= burst) & (flow.index < burst + pd.Timedelta(hours=1))
        flow.loc[in_burst, "buy_volume"] = 100.0

        out = add_order_flow_features(_hourly_frame(), flow)

        assert out.loc[burst - pd.Timedelta(hours=1), "of_ofi_1h"] == pytest.approx(0.0)
        assert out.loc[burst, "of_ofi_1h"] > 0.9


class TestBuildFeaturesMergesOrderFlow:
    def test_the_order_flow_columns_reach_the_saved_feature_set(self, tmp_path):
        from research.features.technical import build_features

        processed = tmp_path / "processed"
        processed.mkdir()
        index = pd.date_range("2020-01-01", periods=400, freq="1h", tz="UTC")
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(index))))
        pd.DataFrame(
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
        ).to_parquet(processed / "BTCUSDT-1h.parquet")

        flow_dir = tmp_path / "flow"
        flow_dir.mkdir()
        _flow_frame(periods_hours=len(index)).to_parquet(flow_dir / "BTCUSDT-1h.parquet")

        out = tmp_path / "features"
        build_features(processed, out, order_flow_dir=flow_dir)
        saved = pd.read_parquet(out / "BTCUSDT-1h.parquet")

        assert set(ORDER_FLOW_COLUMNS) <= set(saved.columns)

    def test_a_missing_order_flow_file_is_refused(self, tmp_path):
        from research.features.technical import build_features

        processed = tmp_path / "processed"
        processed.mkdir()
        index = pd.date_range("2020-01-01", periods=400, freq="1h", tz="UTC")
        pd.DataFrame(
            {
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 1.0,
                "quote_volume": 1.0,
                "trades_count": 1,
                "taker_buy_base_vol": 0.5,
                "taker_buy_quote_vol": 0.5,
                "is_missing_candle": False,
            },
            index=index,
        ).to_parquet(processed / "BTCUSDT-1h.parquet")

        with pytest.raises(FileNotFoundError, match="order flow"):
            build_features(processed, tmp_path / "out", order_flow_dir=tmp_path / "nowhere")
