import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta

from research.data.utils import load_dataframes

logger = logging.getLogger(__name__)


def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    for window in [1, 3, 6, 12, 24, 168]:
        df[f"log_return_{window}h"] = np.log(df["close"] / df["close"].shift(window))
    return df


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    candle_body_max = df[["open", "close"]].max(axis=1)
    candle_body_min = df[["open", "close"]].min(axis=1)

    df["hl_range"] = (df["high"] - df["low"]) / df["close"]
    df["oc_return"] = (df["close"] - df["open"]) / df["open"]
    df["upper_shadow"] = (df["high"] - candle_body_max) / df["close"]
    df["lower_shadow"] = (candle_body_min - df["low"]) / df["close"]
    return df


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    if "log_return_1h" not in df.columns:
        raise ValueError("log_return_1h must be computed before adding volatility features")
    df["volatility_24h"] = df["log_return_1h"].rolling(24).std()
    df["volatility_168h"] = df["log_return_1h"].rolling(168).std()
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    log_quote_volume = np.log1p(df["quote_volume"])
    log_trades_count = np.log1p(df["trades_count"])

    for window in [1, 6, 24]:
        df[f"log_quote_volume_change_{window}h"] = log_quote_volume - log_quote_volume.shift(window)

    df["quote_volume_zscore_24h"] = _rolling_zscore(
        log_quote_volume,
        window=24,
    )
    df["quote_volume_zscore_168h"] = _rolling_zscore(
        log_quote_volume,
        window=168,
    )
    df["trades_zscore_24h"] = _rolling_zscore(
        log_trades_count,
        window=24,
    )

    taker_ratio = df["taker_buy_quote_vol"] / df["quote_volume"].where(df["quote_volume"] != 0)

    df["taker_buy_ratio"] = taker_ratio.clip(0, 1)

    df["taker_buy_imbalance"] = 2.0 * df["taker_buy_ratio"] - 1.0

    df["taker_buy_ratio_change_1h"] = df["taker_buy_ratio"] - df["taker_buy_ratio"].shift(1)

    return df


def add_macd_features(df: pd.DataFrame) -> pd.DataFrame:
    macd = ta.trend.MACD(
        df["close"],
        window_slow=26,
        window_fast=12,
        window_sign=9,
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()
    df["macd_pct"] = df["macd"] / df["close"]
    df["macd_signal_pct"] = df["macd_signal"] / df["close"]
    df["macd_hist_pct"] = df["macd_hist"] / df["close"]
    return df


def add_rsi_features(df: pd.DataFrame) -> pd.DataFrame:
    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
    return df


def add_bollinger_bands_features(df: pd.DataFrame) -> pd.DataFrame:
    bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    return df


def add_atr_features(df: pd.DataFrame) -> pd.DataFrame:
    df["atr"] = ta.volatility.AverageTrueRange(
        df["high"], df["low"], df["close"], window=14
    ).average_true_range()
    df["atr_pct"] = df["atr"] / df["close"]
    return df


def add_relative_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    sma_24 = df["close"].rolling(24, min_periods=24).mean()
    sma_168 = df["close"].rolling(168, min_periods=168).mean()

    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()

    df["close_to_sma_24"] = df["close"] / sma_24 - 1.0
    df["close_to_sma_168"] = df["close"] / sma_168 - 1.0
    df["sma_24_to_168"] = sma_24 / sma_168 - 1.0
    df["ema_12_to_26"] = ema_12 / ema_26 - 1.0

    rolling_max_24 = df["close"].rolling(24, min_periods=24).max()
    rolling_max_168 = df["close"].rolling(168, min_periods=168).max()

    df["drawdown_24h"] = df["close"] / rolling_max_24 - 1.0
    df["drawdown_168h"] = df["close"] / rolling_max_168 - 1.0

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex")

    hour = df.index.hour
    day_of_week = df.index.dayofweek

    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    df["day_of_week_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    df["day_of_week_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)

    return df


def enrich_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result = add_return_features(result)
    result = add_candle_features(result)
    result = add_volatility_features(result)
    result = add_relative_trend_features(result)
    result = add_volume_features(result)
    result = add_calendar_features(result)

    result = add_macd_features(result)
    result = add_rsi_features(result)
    result = add_bollinger_bands_features(result)
    result = add_atr_features(result)

    before_drop = len(result)
    result = result.replace([np.inf, -np.inf], np.nan).dropna()

    logger.info(
        "Rows after dropna: %d (dropped %d)",
        len(result),
        before_drop - len(result),
    )

    return result


def build_features(input_path: Path, output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(input_path)
    if not dataframes:
        logger.warning("No processed Parquet files found in %s", input_path)
        return
    for symbol, df in dataframes.items():
        enriched_df = enrich_technical_indicators(df)
        enriched_df = enriched_df.sort_index()
        enriched_df.to_parquet(output_path / f"{symbol}.parquet")
        logger.info(
            "Saved features for %s: %d rows, %s - %s",
            symbol,
            len(enriched_df),
            enriched_df.index.min(),
            enriched_df.index.max(),
        )


def _rolling_zscore(
    series: pd.Series,
    window: int,
) -> pd.Series:
    rolling_mean = series.rolling(
        window=window,
        min_periods=window,
    ).mean()

    rolling_std = series.rolling(
        window=window,
        min_periods=window,
    ).std()

    return (series - rolling_mean) / rolling_std.replace(0, np.nan)
