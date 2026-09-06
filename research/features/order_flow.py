import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FLOW_BUCKET = "5min"

ORDER_FLOW_COLUMNS = [
    "of_ofi_1h",
    "of_ofi_6h",
    "of_ofi_24h",
    "of_ofi_last5m",
    "of_ofi_asymmetry",
    "of_intensity",
    "of_size_ratio",
]

_AGGREGATE_COLUMNS = [
    "buy_volume",
    "sell_volume",
    "buy_quote",
    "sell_quote",
    "buy_count",
    "sell_count",
]


def aggregate_five_minute_flow(trades: pd.DataFrame) -> pd.DataFrame:
    """Split trade volume by which side crossed the spread.

    Binance reports is_buyer_maker, so the aggressor is the opposite side: a maker buyer means
    a seller lifted the book. Keeping the two sides apart is the whole point - the netted
    volume already in the klines throws the direction away.
    """
    taker_is_buyer = ~trades["is_buyer_maker"].to_numpy(dtype=bool)
    bucket = trades["timestamp"].dt.floor(FLOW_BUCKET)
    quantity = trades["quantity"].to_numpy(dtype=np.float64)
    quote = trades["quote_volume"].to_numpy(dtype=np.float64)

    frame = pd.DataFrame(
        {
            "bucket": bucket.to_numpy(),
            "buy_volume": np.where(taker_is_buyer, quantity, 0.0),
            "sell_volume": np.where(taker_is_buyer, 0.0, quantity),
            "buy_quote": np.where(taker_is_buyer, quote, 0.0),
            "sell_quote": np.where(taker_is_buyer, 0.0, quote),
            "buy_count": taker_is_buyer.astype(np.int64),
            "sell_count": (~taker_is_buyer).astype(np.int64),
        }
    )
    return frame.groupby("bucket", sort=True)[_AGGREGATE_COLUMNS].sum()


def _imbalance(buy: pd.Series, sell: pd.Series) -> pd.Series:
    total = buy + sell
    return ((buy - sell) / total.where(total != 0)).fillna(0.0)


def add_order_flow_features(df: pd.DataFrame, flow: pd.DataFrame) -> pd.DataFrame:
    if flow.empty:
        raise ValueError("Cannot build order flow features from an empty flow table")

    hourly = flow.resample("1h").sum()
    last_bucket = flow.resample("1h").last()

    missing = df.index.difference(hourly.index)
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} bars have no order flow data, first at {missing[0]}. "
            "Refusing to fill them - a fabricated imbalance is worse than a short dataset."
        )

    hourly = hourly.loc[df.index]
    last_bucket = last_bucket.loc[df.index]

    df = df.copy()
    df["of_ofi_1h"] = _imbalance(hourly["buy_volume"], hourly["sell_volume"]).to_numpy()
    for hours in (6, 24):
        rolled = hourly[["buy_volume", "sell_volume"]].rolling(hours).sum()
        df[f"of_ofi_{hours}h"] = _imbalance(rolled["buy_volume"], rolled["sell_volume"]).to_numpy()

    df["of_ofi_last5m"] = _imbalance(
        last_bucket["buy_volume"], last_bucket["sell_volume"]
    ).to_numpy()
    df["of_ofi_asymmetry"] = df["of_ofi_last5m"] - df["of_ofi_1h"]

    trades = hourly["buy_count"] + hourly["sell_count"]
    df["of_intensity"] = (trades / trades.rolling(24).mean()).to_numpy()

    mean_buy = hourly["buy_volume"] / hourly["buy_count"].where(hourly["buy_count"] != 0)
    mean_sell = hourly["sell_volume"] / hourly["sell_count"].where(hourly["sell_count"] != 0)
    df["of_size_ratio"] = np.log(mean_buy / mean_sell).replace([np.inf, -np.inf], np.nan).to_numpy()

    return df
