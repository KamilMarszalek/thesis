import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta

from research.data.utils import load_dataframes
from research.features.order_flow import ORDER_FLOW_COLUMNS, add_order_flow_features
from research.features.volume_profile import add_volume_profile_features

logger = logging.getLogger(__name__)

# Windows are declared in minutes and converted to bars against the frame's own spacing, so a
# feature called log_return_24h means twenty-four hours whether the candles are hourly or
# five-minute. Counting in bars instead would silently rename the same numbers.
FROZEN_RETURN_WINDOWS_MINUTES = (60, 180, 360, 720, 1440, 10080)
SUB_HOURLY_WINDOWS_MINUTES = (5, 15, 30)
RETURN_WINDOWS_MINUTES = SUB_HOURLY_WINDOWS_MINUTES + FROZEN_RETURN_WINDOWS_MINUTES

VOLATILITY_WINDOWS_MINUTES = (1440, 10080)
MACD_SLOW_MINUTES, MACD_FAST_MINUTES, MACD_SIGN_MINUTES = 26 * 60, 12 * 60, 9 * 60
RSI_MINUTES = 14 * 60
BOLLINGER_MINUTES = 20 * 60
ATR_MINUTES = 14 * 60


def window_label(minutes: int) -> str:
    return f"{minutes}m" if minutes < 60 else f"{minutes // 60}h"


def bars_for_minutes(index: pd.DatetimeIndex, minutes: int) -> int:
    step = index.to_series().diff().dropna().mode()
    if step.empty:
        raise ValueError("Cannot infer bar spacing from fewer than two timestamps")
    step_minutes = int(step.iloc[0].total_seconds() // 60)
    if minutes < step_minutes:
        raise ValueError(
            f"Window of {minutes} minutes is shorter than one bar of {step_minutes} minutes"
        )
    return minutes // step_minutes


def add_return_features(
    df: pd.DataFrame,
    windows_minutes: tuple[int, ...] = FROZEN_RETURN_WINDOWS_MINUTES,
) -> pd.DataFrame:
    for minutes in windows_minutes:
        bars = bars_for_minutes(df.index, minutes)
        df[f"log_return_{window_label(minutes)}"] = np.log(df["close"] / df["close"].shift(bars))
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
    for minutes in VOLATILITY_WINDOWS_MINUTES:
        bars = bars_for_minutes(df.index, minutes)
        df[f"volatility_{window_label(minutes)}"] = df["log_return_1h"].rolling(bars).std()
    return df


def add_macd_features(df: pd.DataFrame) -> pd.DataFrame:
    macd = ta.trend.MACD(
        df["close"],
        window_slow=bars_for_minutes(df.index, MACD_SLOW_MINUTES),
        window_fast=bars_for_minutes(df.index, MACD_FAST_MINUTES),
        window_sign=bars_for_minutes(df.index, MACD_SIGN_MINUTES),
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()
    df["macd_pct"] = df["macd"] / df["close"]
    df["macd_signal_pct"] = df["macd_signal"] / df["close"]
    df["macd_hist_pct"] = df["macd_hist"] / df["close"]
    return df


def add_rsi_features(df: pd.DataFrame) -> pd.DataFrame:
    df["rsi"] = ta.momentum.RSIIndicator(
        df["close"], window=bars_for_minutes(df.index, RSI_MINUTES)
    ).rsi()
    return df


def add_bollinger_bands_features(df: pd.DataFrame) -> pd.DataFrame:
    bb = ta.volatility.BollingerBands(
        df["close"], window=bars_for_minutes(df.index, BOLLINGER_MINUTES), window_dev=2
    )
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    return df


def add_atr_features(df: pd.DataFrame) -> pd.DataFrame:
    df["atr"] = ta.volatility.AverageTrueRange(
        df["high"], df["low"], df["close"], window=bars_for_minutes(df.index, ATR_MINUTES)
    ).average_true_range()
    df["atr_pct"] = df["atr"] / df["close"]
    return df


def add_taker_buy_ratio(df: pd.DataFrame) -> pd.DataFrame:
    df["taker_buy_ratio"] = df["taker_buy_quote_vol"] / df["quote_volume"].where(
        df["quote_volume"] != 0
    )
    df["taker_buy_ratio"] = df["taker_buy_ratio"].clip(0, 1)

    return df


def enrich_technical_indicators(
    df: pd.DataFrame,
    return_windows_minutes: tuple[int, ...] = FROZEN_RETURN_WINDOWS_MINUTES,
) -> pd.DataFrame:
    df = add_return_features(df, return_windows_minutes)
    df = add_candle_features(df)
    df = add_volatility_features(df)
    df = add_macd_features(df)
    df = add_rsi_features(df)

    df = add_bollinger_bands_features(df)

    df = add_atr_features(df)
    df = add_taker_buy_ratio(df)

    result = df.dropna()
    logger.info("Rows after dropna: %d (dropped %d)", len(result), len(df) - len(result))
    return result


def build_features(
    input_path: Path,
    output_path: Path,
    volume_profile_dir: Path | None = None,
    order_flow_dir: Path | None = None,
    return_windows_minutes: tuple[int, ...] = FROZEN_RETURN_WINDOWS_MINUTES,
) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(input_path)
    if not dataframes:
        logger.warning("No processed Parquet files found in %s", input_path)
        return
    for symbol, df in dataframes.items():
        enriched_df = enrich_technical_indicators(df, return_windows_minutes)
        if volume_profile_dir is not None:
            profile_path = volume_profile_dir / f"{symbol}.parquet"
            if not profile_path.is_file():
                raise FileNotFoundError(f"Missing Volume Profile for {symbol}: {profile_path}")
            profiles = pd.read_parquet(profile_path)
            enriched_df = add_volume_profile_features(enriched_df, profiles)
        if order_flow_dir is not None:
            flow_path = order_flow_dir / f"{symbol}.parquet"
            if not flow_path.is_file():
                raise FileNotFoundError(f"Missing order flow for {symbol}: {flow_path}")
            enriched_df = add_order_flow_features(enriched_df, pd.read_parquet(flow_path))
            enriched_df = enriched_df.dropna(subset=ORDER_FLOW_COLUMNS)
        enriched_df = enriched_df.sort_index()
        enriched_df.to_parquet(output_path / f"{symbol}.parquet")
        logger.info(
            "Saved features for %s: %d rows, %s - %s",
            symbol,
            len(enriched_df),
            enriched_df.index.min(),
            enriched_df.index.max(),
        )
