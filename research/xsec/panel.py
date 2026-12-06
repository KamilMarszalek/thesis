"""Hourly cross-sectional panel: 13 frozen features, the forward return, and its censoring.

Timing follows the directional program exactly. The bar stamped t closes at t+1h, so the
decision that uses it is taken at t+1h, the label is log(close(t+12h) / close(t)), and the
label is not known until t+13h -- which is where the 13 hour purge comes from.

Everything is built in passes so a 467 symbol by 57 000 hour panel never has to exist as one
object: the first pass accumulates the cross-sectional sums the market factor needs, and the
second recomputes each symbol and emits only the rows where it is actually a member.
"""

import numpy as np
import pandas as pd

from research.xsec import contract

END = pd.Timestamp(contract.HOLDOUT_START, tz="UTC")
GRID_START = pd.Timestamp("2019-04-01", tz="UTC")
MIN_PERIODS = 0.5
RESET_LOG_STEP = np.log(10)
PRICE = ["open", "high", "low", "close"]
PAYLOAD = [*PRICE, "quote_volume", "trades_count"]


def load_hourly(symbol, dest):
    """Bars strictly before the holdout. The filter is applied before anything is computed."""
    frame = pd.read_parquet(dest / f"{symbol}.parquet")
    frame = frame[frame.index < END]
    if len(frame) and frame.index.max() >= END:
        raise ValueError(f"{symbol} reaches the holdout")
    return frame


def on_grid(bars, start=GRID_START, end=END):
    """Reindex onto the unbroken hourly clock; a missing or malformed bar stays missing."""
    bars = bars[(bars.index >= start) & (bars.index < end)]
    if bars.empty:
        return None
    grid = pd.date_range(bars.index.min(), bars.index.max(), freq="h", tz="UTC")
    wide = bars.reindex(grid)
    price = wide[PRICE]
    bad = (~np.isfinite(price) | (price <= 0)).any(axis=1)
    wide.loc[bad, PAYLOAD] = np.nan
    return wide


def raw_returns(wide):
    """Log returns over each frozen span. A span crossing a missing bar yields NaN."""
    close = wide.close
    return pd.DataFrame(
        {span: np.log(close / close.shift(span)) for span in contract.RETURN_SPANS},
        index=wide.index,
    )


def own_features(wide, returns):
    """Every feature that needs only this asset's own completed bars."""
    frame = pd.DataFrame(index=wide.index)
    for span in contract.RETURN_SPANS:
        frame[f"return_{span}h"] = returns[span]
    span = contract.VOLATILITY_WINDOW
    frame["volatility_24h"] = returns[1].rolling(span, min_periods=span // 2).std()
    for name, source in (
        ("log_quote_volume_z_720h", wide.quote_volume),
        ("trade_count_z_720h", wide.trades_count),
    ):
        span = contract.VOLUME_WINDOW
        logged = np.log1p(source.where(source >= 0))
        rolling = logged.rolling(span, min_periods=int(span * MIN_PERIODS))
        deviation = rolling.std()
        frame[name] = (logged - rolling.mean()) / deviation.where(deviation > 0)
    span = contract.HIGH_WINDOW
    peak = wide.close.rolling(span, min_periods=int(span * MIN_PERIODS)).max()
    frame["distance_from_high_168h"] = wide.close / peak - 1
    return frame


def leave_one_out(totals, counts, own, member):
    """Cross-sectional mean of the *other* members, aligned to this asset's index.

    An asset only contributes to the sums where it is both a member and has a usable value,
    so the same condition has to be removed here, or the correction would subtract a
    contribution that was never added.
    """
    contributing = member & own.notna()
    total = totals.reindex(own.index).fillna(0.0) - own.where(contributing, 0.0)
    others = counts.reindex(own.index).fillna(0) - contributing.astype(int)
    return total / others.where(others > 0)


def beta_and_residuals(returns, market):
    """Rolling market exposure and what is left of the asset once the market is removed.

    Beta comes from rolling moments rather than a rolling regression call because the two are
    algebraically identical and the moment form is elementwise, which matters at this size.
    """
    frame = pd.DataFrame(index=returns.index)
    own, factor = returns[1], market[1]
    span = contract.BETA_WINDOW
    kwargs = dict(window=span, min_periods=int(span * MIN_PERIODS))
    mean_own = own.rolling(**kwargs).mean()
    mean_factor = factor.rolling(**kwargs).mean()
    covariance = (own * factor).rolling(**kwargs).mean() - mean_own * mean_factor
    variance = (factor**2).rolling(**kwargs).mean() - mean_factor**2
    beta = covariance / variance.where(variance > 0)
    frame["market_beta_720h"] = beta
    for span in contract.RESIDUAL_SPANS:
        frame[f"residual_return_{span}h"] = returns[span] - beta * market[span]
    span = contract.IDIOSYNCRATIC_WINDOW
    frame["idiosyncratic_volatility_168h"] = (own - beta * factor).rolling(
        span, min_periods=int(span * MIN_PERIODS)
    ).std()
    return frame


def forward_return(wide, horizon=contract.HORIZON_HOURS):
    return np.log(wide.close.shift(-horizon) / wide.close)


def censoring(wide, member, horizon=contract.HORIZON_HOURS):
    """Why a member timestamp has no outcome, decided without reading a single return value.

    The four buckets are mechanical: no price to act on, the asset never prints again, the
    price resumes at a level that says the ticker changed hands, or a plain hole in the feed.
    """
    close = wide.close
    reason = pd.Series("", index=close.index, dtype=object)
    if not member.any():
        return reason
    last_valid = close.last_valid_index()
    future = close.shift(-horizon)
    missing = member & close.notna() & future.isna()
    reason[member & close.isna()] = "no_close_at_decision"
    if not missing.any():
        return reason
    reason[missing] = "halt_or_missing_bar"
    reason[missing & (close.index > last_valid - pd.Timedelta(hours=horizon))] = "delisting"
    # A gap the price walks out of at a different order of magnitude is a reused ticker, not
    # a halt: the series before and after describes a different instrument.
    filled = close.ffill()
    step = np.log(close.bfill() / filled.shift(1))
    reset = step.abs() > RESET_LOG_STEP
    window = reset[::-1].rolling(horizon + 1, min_periods=1).max()[::-1].fillna(0).astype(bool)
    reason[missing & window & (reason != "delisting")] = "ticker_reset"
    return reason
