import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta

PROCESSED_DATA_DIR = Path("processed")
FEATURES_DATA_DIR = Path("features")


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
    logging.info(f"Rows after dropna: {len(result)} (dropped {len(df) - len(result)})")
    return result


def main() -> None:
    FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(PROCESSED_DATA_DIR)
    for symbol, df in dataframes.items():
        enriched_df = enrich_technical_indicators(df)
        enriched_df = enriched_df.sort_index()
        enriched_df.to_parquet(FEATURES_DATA_DIR / f"{symbol}.parquet")
        logging.info(
            f"Saved features for {symbol}: {len(enriched_df)} rows, {enriched_df.index.min()} — {enriched_df.index.max()}"
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    main()
