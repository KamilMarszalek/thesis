import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


def load_dataframes(processed_data_dir: Path) -> dict[str, pd.DataFrame]:
    return {file.stem: pd.read_parquet(file) for file in processed_data_dir.glob("*.parquet")}


def enrich_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
    macd = ta.trend.MACD(
        df["close"],
        window_slow=26,
        window_fast=12,
        window_sign=9,
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()

    df["atr"] = ta.volatility.AverageTrueRange(
        df["high"], df["low"], df["close"], window=14
    ).average_true_range()
    df["taker_buy_ratio"] = df["taker_buy_quote_vol"] / df["quote_volume"].replace(0, np.nan)
    df["taker_buy_ratio"] = df["taker_buy_ratio"].clip(0, 1)
    result = df.dropna()
    logger.info("Rows after dropna: %d (dropped %d)", len(result), len(df) - len(result))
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
