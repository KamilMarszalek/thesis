import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta

from research.data.utils import load_dataframes
from research.features.volume_profile import add_volume_profile_features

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


def add_taker_buy_ratio(df: pd.DataFrame) -> pd.DataFrame:
    df["taker_buy_ratio"] = df["taker_buy_quote_vol"] / df["quote_volume"].where(
        df["quote_volume"] != 0
    )
    df["taker_buy_ratio"] = df["taker_buy_ratio"].clip(0, 1)

    return df


def enrich_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = add_return_features(df)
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
) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(input_path)
    if not dataframes:
        logger.warning("No processed Parquet files found in %s", input_path)
        return
    for symbol, df in dataframes.items():
        enriched_df = enrich_technical_indicators(df)
        if volume_profile_dir is not None:
            profile_path = volume_profile_dir / f"{symbol}.parquet"
            if not profile_path.is_file():
                raise FileNotFoundError(f"Missing Volume Profile for {symbol}: {profile_path}")
            profiles = pd.read_parquet(profile_path)
            enriched_df = add_volume_profile_features(enriched_df, profiles)
        enriched_df = enriched_df.sort_index()
        enriched_df.to_parquet(output_path / f"{symbol}.parquet")
        logger.info(
            "Saved features for %s: %d rows, %s - %s",
            symbol,
            len(enriched_df),
            enriched_df.index.min(),
            enriched_df.index.max(),
        )
