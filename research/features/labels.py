import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.utils import load_dataframes

logger = logging.getLogger(__name__)


def add_future_return(
    df: pd.DataFrame, horizon: int, price_col: str = "close", output_col: str = "future_return"
) -> pd.DataFrame:
    df = df.copy()
    df[output_col] = np.log(df[price_col].shift(-horizon) / df[price_col])
    return df


REALIZED_VOLATILITY_COL = "realized_volatility"


def add_realized_volatility_target(
    df: pd.DataFrame,
    horizon: int,
    intraday: pd.DataFrame,
    price_col: str = "close",
    output_col: str = REALIZED_VOLATILITY_COL,
) -> pd.DataFrame:
    """Sum squared intraday returns over the same future window the directional label uses.

    add_future_return compares close(t) with close(t+h), and close(t) is the price at the end
    of bar t, so its window is (end of t, end of t+h]. Realized volatility has to cover exactly
    that span or the two formulations are not comparable on the same bar.

    Estimating volatility from intraday returns rather than from one bar-to-bar move is the
    point of the exercise: the sum of many squared returns has far lower variance than a single
    absolute return, which is why realized volatility is estimable where direction is not.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be at least one bar, got {horizon}")
    if intraday.empty:
        raise ValueError("Cannot build a volatility target from an empty intraday frame")

    spacing = intraday.index.to_series().diff().dropna()
    if spacing.nunique() != 1:
        raise ValueError(
            "intraday series must be evenly spaced; found "
            f"{spacing.nunique()} distinct gaps between {spacing.min()} and {spacing.max()}"
        )

    squared = np.log(intraday[price_col] / intraday[price_col].shift(1)) ** 2
    per_bar = squared.resample(_bar_spacing(df.index)).sum()
    per_bar = per_bar.reindex(df.index)

    future_variance = per_bar.rolling(horizon).sum().shift(-horizon)
    df = df.copy()
    df[output_col] = np.sqrt(future_variance)
    return df.dropna(subset=[output_col])


def _bar_spacing(index: pd.DatetimeIndex) -> pd.Timedelta:
    spacing = index.to_series().diff().dropna().mode()
    if spacing.empty:
        raise ValueError("Cannot infer bar spacing from fewer than two timestamps")
    return spacing.iloc[0]


TERMINAL_MOVE_COL = "terminal_move"


def add_terminal_move_target(
    df: pd.DataFrame,
    horizon: int,
    price_col: str = "close",
    output_col: str = TERMINAL_MOVE_COL,
) -> pd.DataFrame:
    """Absolute displacement over the horizon - what a hold-to-expiry straddle pays.

    Realized volatility measures the length of the path; a straddle held to expiry settles on
    |S_T - K|, which is displacement. High-volatility stretches often move both ways and cancel,
    so the two quantities can rank periods differently.
    """
    df = add_future_return(df, horizon=horizon, price_col=price_col, output_col="_future_return")
    df[output_col] = df["_future_return"].abs()
    return df.drop(columns="_future_return").dropna(subset=[output_col])


def add_binary_target(
    df: pd.DataFrame,
    horizon: int,
    threshold: float = 0.0,
    price_col: str = "close",
    future_return_col: str = "future_return",
    target_col: str = "target",
) -> pd.DataFrame:
    df = add_future_return(
        df,
        horizon=horizon,
        price_col=price_col,
        output_col=future_return_col,
    )
    df = df.dropna(subset=[future_return_col])
    df[target_col] = (df[future_return_col] > threshold).astype("int8")
    return df


TARGETS = ("direction", "volatility", "terminal_move")


def _intraday_for(symbol: str, intraday_dir: Path) -> pd.DataFrame:
    """Match BTCUSDT-1h to its BTCUSDT-5m companion, whatever the fine interval is."""
    base = symbol.rsplit("-", 1)[0]
    matches = sorted(intraday_dir.glob(f"{base}-*.parquet"))
    if not matches:
        raise ValueError(f"No intraday parquet for {base} in {intraday_dir}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous intraday data for {base}: {', '.join(m.name for m in matches)}"
        )
    return pd.read_parquet(matches[0], columns=["close"]).sort_index()


def build_labels(
    input_path: Path,
    output_path: Path,
    horizon: int,
    threshold: float,
    target: str = "direction",
    intraday_dir: Path | None = None,
) -> None:
    if target not in TARGETS:
        raise ValueError(f"Unknown target '{target}'. Valid targets: {', '.join(TARGETS)}")
    if target == "volatility" and intraday_dir is None:
        raise ValueError("The volatility target needs intraday data; pass intraday_dir")

    output_path.mkdir(parents=True, exist_ok=True)
    dataframes = load_dataframes(input_path)
    if not dataframes:
        logger.warning("No feature Parquet files found in %s", input_path)
        return
    for symbol, df in dataframes.items():
        if target == "direction":
            labeled_df = add_binary_target(df, horizon=horizon, threshold=threshold)
            summary = labeled_df["target"].value_counts(normalize=True).sort_index()
        elif target == "volatility":
            labeled_df = add_realized_volatility_target(
                df, horizon=horizon, intraday=_intraday_for(symbol, intraday_dir)
            )
            summary = labeled_df[REALIZED_VOLATILITY_COL].describe()
        else:
            labeled_df = add_terminal_move_target(df, horizon=horizon)
            summary = labeled_df[TERMINAL_MOVE_COL].describe()
        labeled_df = labeled_df.sort_index()
        labeled_df.to_parquet(output_path / f"{symbol}.parquet")
        logger.info("Target summary for %s (%s):", symbol, target)
        logger.info("%s", summary)
        logger.info(
            "Saved labels for %s: %d rows, %s - %s",
            symbol,
            len(labeled_df),
            labeled_df.index.min(),
            labeled_df.index.max(),
        )
