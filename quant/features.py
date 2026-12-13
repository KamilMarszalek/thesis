"""Causal feature engineering for the cross-sectional TCN ranking model.

Builds 22 hourly features per asset and packs 24-hour causal windows `[batch, 22, 24]` (float32):
  - 13 spot cross-sectional rank features (hourly percentile ranks across active universe members):
    returns (1h/6h/24h/168h), beta-adjusted residual returns (24h/168h), 720h market beta,
    idiosyncratic & realized volatility, quote-volume and trade-count z-scores, 30d turnover,
    and distance from 168h high.
  - 9 BTC/ETH market-regime features (open interest log changes, retail & top-trader long/short
    z-scores, sentiment divergence, taker ratio), lagged by 48h to match daily archive delivery.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.nat import not_nat

HOUR = not_nat(pd.Timedelta(hours=1))
DAY = not_nat(pd.Timedelta(days=1))
WARMUP_HOURS = 910
SEQUENCE_LENGTH = 24
MACRO_LAG_HOURS = 48
FIELDS = ["open", "high", "low", "close", "quote_volume", "trades_count"]
SPANS = (1, 6, 24, 168)

SPOT_CHANNELS = [
    "return_1h_rank",
    "return_6h_rank",
    "return_24h_rank",
    "return_168h_rank",
    "residual_return_24h_rank",
    "residual_return_168h_rank",
    "market_beta_720h_rank",
    "idiosyncratic_volatility_168h_rank",
    "volatility_24h_rank",
    "log_quote_volume_z_720h_rank",
    "turnover_rank",
    "distance_from_high_168h_rank",
    "trade_count_z_720h_rank",
]
CHANNELS = SPOT_CHANNELS

MACRO_CHANNELS = (
    "btc_oi_log_diff_24h",
    "btc_oi_log_diff_168h",
    "btc_retail_ratio_z_168h",
    "btc_top_trader_ratio_z_168h",
    "btc_sentiment_divergence_z",
    "btc_taker_ratio_24h",
    "eth_oi_log_diff_24h",
    "eth_retail_ratio_z_168h",
    "metrics_available",
)
FEATURES = (*SPOT_CHANNELS, *MACRO_CHANNELS)

INTEREST = "sum_open_interest_value"
RETAIL = "count_long_short_ratio"
TOP = "sum_toptrader_long_short_ratio"
TAKER = "sum_taker_long_short_vol_ratio"
MACRO_FIELDS = ((INTEREST, RETAIL, TOP, TAKER), (INTEREST, RETAIL))


def _utc_timestamp(value: pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is None:
        raise ValueError("Expected a timezone-aware timestamp")
    return stamp.tz_convert("UTC")


def hourly_grid(bars: pd.DataFrame) -> pd.DataFrame:
    """Reindex spot bars onto a contiguous hourly grid and blank out malformed OHLC rows."""
    if bars.empty:
        return bars.copy()
    index = pd.date_range(bars.index[0], bars.index[-1], freq="h")
    wide = bars.reindex(index)
    prices = wide[FIELDS[:4]].to_numpy()
    invalid = (~np.isfinite(prices) | (prices <= 0)).any(axis=1)
    wide.loc[invalid, FIELDS] = np.nan
    return wide


def endpoint_returns(wide: pd.DataFrame) -> pd.DataFrame:
    """Multi-horizon log returns over `SPANS` hours."""
    close = wide["close"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return pd.DataFrame({span: np.log(close / close.shift(span)) for span in SPANS})


def add_peers(
    totals: np.ndarray, counts: np.ndarray, returns: np.ndarray, member: np.ndarray
) -> None:
    """Accumulate cross-sectional return sums and counts across universe members."""
    included = member[:, None] & ~np.isnan(returns)
    has_total = ~np.isnan(totals)
    with np.errstate(invalid="ignore"):
        np.add(totals, returns, out=totals, where=has_total & included)
    np.copyto(totals, returns, where=~has_total & included)
    counts += included


def other_peers(
    totals: np.ndarray, counts: np.ndarray, returns: np.ndarray, member: np.ndarray
) -> np.ndarray:
    """Leave-one-out equal-weighted market factor across peer members."""
    own_included = member[:, None] & ~np.isnan(returns)
    remaining = counts - own_included
    with np.errstate(divide="ignore", invalid="ignore"):
        sums = np.where(np.isnan(totals), 0.0, totals) - np.where(own_included, returns, 0.0)
        return np.divide(sums, remaining, out=np.full_like(sums, np.nan), where=remaining > 0)


def rolling_beta(
    own: pd.Series, factor: pd.Series, window: int = 720, minimum: int = 360
) -> pd.Series:
    """Rolling OLS slope of `own` on `factor`."""

    def average(series: pd.Series) -> pd.Series:
        return series.rolling(window, min_periods=minimum).mean()

    factor_average = average(factor)
    covariance = average(own * factor) - average(own) * factor_average
    denominator = average(factor**2) - factor_average**2
    return covariance / denominator.where(denominator > 0)


def turnover_on_days(volumes: pd.Series, decision_days: pd.DatetimeIndex) -> np.ndarray:
    """30-day trailing median daily quote volume stamped on each decision day (1-day lag)."""
    if volumes.empty or len(decision_days) == 0:
        return np.full(len(decision_days), np.nan)
    last = min(decision_days.max() - DAY, volumes.index.max() + 2 * DAY)
    if last < volumes.index.min():
        return np.full(len(decision_days), np.nan)
    grid = pd.date_range(volumes.index.min(), last, freq="D")
    median = volumes.reindex(grid).rolling(30, min_periods=1).median()
    median.index += DAY
    return median.reindex(decision_days).to_numpy()


def spot_values(
    wide: pd.DataFrame, returns: pd.DataFrame, factors: pd.DataFrame, turnover: np.ndarray
) -> pd.DataFrame:
    """Compute raw (pre-rank) spot feature values for a single symbol."""
    beta = rolling_beta(returns[1], factors[1])
    residual = returns[1] - beta * factors[1]

    def volume_z(source: str) -> pd.Series:
        volume = wide[source]
        logged = np.log1p(volume.where(volume >= 0))
        window = logged.rolling(720, min_periods=360)
        deviation = window.std(ddof=1)
        return (logged - window.mean()) / deviation.where(deviation > 0)

    data = {
        "return_1h_rank": returns[1],
        "return_6h_rank": returns[6],
        "return_24h_rank": returns[24],
        "return_168h_rank": returns[168],
        "residual_return_24h_rank": returns[24] - beta * factors[24],
        "residual_return_168h_rank": returns[168] - beta * factors[168],
        "market_beta_720h_rank": beta,
        "idiosyncratic_volatility_168h_rank": residual.rolling(168, min_periods=84).std(ddof=1),
        "volatility_24h_rank": returns[1].rolling(24, min_periods=12).std(ddof=1),
        "log_quote_volume_z_720h_rank": volume_z("quote_volume"),
        "turnover_rank": turnover,
        "distance_from_high_168h_rank": wide.close / wide.close.rolling(168, min_periods=84).max()
        - 1,
        "trade_count_z_720h_rank": volume_z("trades_count"),
    }
    return pd.DataFrame(data, index=wide.index)


def rank_features(precursors: pd.DataFrame) -> pd.DataFrame:
    """Convert raw spot features to per-hour percentile ranks (float32) and keep complete rows."""
    ranks = precursors[["timestamp", "symbol"]].copy()
    for channel in SPOT_CHANNELS:
        ranks[channel] = (
            precursors.groupby("timestamp", sort=False)[channel]
            .rank(method="average", pct=True)
            .astype("<f4")
        )
    complete = np.isfinite(ranks[SPOT_CHANNELS].to_numpy()).all(axis=1)
    return ranks.loc[complete].reset_index(drop=True)


def oi_change(observations: pd.Series, hours: int, bound: float) -> pd.Series:
    """Clipped log change of open interest over `hours`."""
    valid = observations.astype("float64").where(observations != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = np.log(valid / valid.shift(hours))
    return change.where(np.isfinite(change), 0.0).clip(-bound, bound)


def sentiment(observations: pd.Series) -> pd.Series:
    """Clipped 168h rolling z-score of a long/short ratio series."""
    values = observations.astype("float64")
    rolling = values.rolling(window=168, min_periods=24)
    deviation = rolling.std(ddof=1)
    return ((values - rolling.mean()) / deviation.where(deviation != 0)).fillna(0.0).clip(-3.0, 3.0)


def macro_features(btc: pd.DataFrame, eth: pd.DataFrame) -> pd.DataFrame:
    """Build the 9 BTC/ETH derivatives regime features aligned to BTC's hourly index."""
    aligned_eth = eth.reindex(btc.index)
    retail = sentiment(btc[RETAIL])
    top = sentiment(btc[TOP])
    taker_mean = btc[TAKER].astype("float64").rolling(window=24, min_periods=6).mean()
    return pd.DataFrame(
        dict(
            zip(
                MACRO_CHANNELS,
                (
                    oi_change(btc[INTEREST], 24, 2.0),
                    oi_change(btc[INTEREST], 168, 3.0),
                    retail,
                    top,
                    retail - top,
                    taker_mean.fillna(1.0).clip(0.5, 2.0),
                    oi_change(aligned_eth[INTEREST], 24, 2.0),
                    sentiment(aligned_eth[RETAIL]),
                    1.0,
                ),
                strict=True,
            )
        ),
        index=btc.index,
    )


@dataclass(frozen=True, slots=True)
class TCNFrames:
    """Point-in-time market data inputs required to compute features for a block of hours.

    Attributes:
        rosters: Daily UTC universe membership tuples covering warm-up through last origin.
        spot: Hourly spot OHLCV+trades DataFrames (`FIELDS`) keyed by symbol.
        daily_volume: Daily spot quote-volume Series keyed by symbol.
        btc: Hourly BTC derivatives metrics (`MACRO_FIELDS[0]`).
        eth: Hourly ETH derivatives metrics (`MACRO_FIELDS[1]`).
    """

    rosters: Mapping[pd.Timestamp, tuple[str, ...]]
    spot: Mapping[str, pd.DataFrame]
    daily_volume: Mapping[str, pd.Series]
    btc: pd.DataFrame
    eth: pd.DataFrame


@dataclass(frozen=True, slots=True)
class TCNWindows:
    """Packed `[n_symbols, 22, 24]` float32 feature tensor for one decision hour."""

    origin: pd.Timestamp
    members: tuple[str, ...]
    symbols: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class TCNFeatures:
    """Packed windows per decision hour alongside the complete 13-channel spot rank table."""

    windows: tuple[TCNWindows, ...]
    ranks: pd.DataFrame


@dataclass(frozen=True, slots=True)
class FeatureSpan:
    """Exact time ranges of hourly spot, daily volume, rosters, and lagged macro metrics needed."""

    start: pd.Timestamp
    end: pd.Timestamp
    hourly: pd.DatetimeIndex
    days: pd.DatetimeIndex
    roster_days: pd.DatetimeIndex
    macro_hours: pd.DatetimeIndex


def _validate_origins(origins: tuple[pd.Timestamp, ...]) -> tuple[pd.Timestamp, ...]:
    parsed = tuple(map(_utc_timestamp, origins))
    if (
        not parsed
        or parsed != tuple(sorted(set(parsed)))
        or any(stamp != stamp.floor("h") for stamp in parsed)
    ):
        raise ValueError("Expected strictly increasing UTC hour origins")
    return parsed


def feature_span(origins: tuple[pd.Timestamp, ...]) -> FeatureSpan:
    """Return the exact input time spans required to compute features for `origins`."""
    validated = _validate_origins(origins)
    start = validated[0] - WARMUP_HOURS * HOUR
    end = validated[-1]
    return FeatureSpan(
        start,
        end,
        pd.date_range(start, end, freq="h"),
        pd.date_range(start.floor("D") - 30 * DAY, end.floor("D"), freq="D")[:-1],
        pd.date_range(start.floor("D"), end.floor("D"), freq="D"),
        pd.date_range(start - 216 * HOUR, end - MACRO_LAG_HOURS * HOUR, freq="h"),
    )


def compute_tcn_features(frames: TCNFrames, origins: tuple[pd.Timestamp, ...]) -> TCNFeatures:
    """Compute causal 22-channel features and pack 24h sequence windows for each origin hour."""
    validated = _validate_origins(origins)
    span = feature_span(validated)
    hourly = span.hourly
    day_rosters = {}
    for stamp in span.roster_days:
        roster = frames.rosters.get(stamp)
        if not isinstance(roster, tuple):
            raise ValueError("Missing or invalid as-of UTC membership roster")
        day_rosters[stamp] = roster
    names = tuple(sorted(set(frames.spot).union(*day_rosters.values())))

    members = {
        name: np.array([name in day_rosters[stamp.floor("D")] for stamp in hourly])
        for name in names
    }
    empty = pd.DataFrame(index=hourly, columns=FIELDS, dtype="float64")
    wide = {
        name: hourly_grid(
            frames.spot[name].reindex(index=hourly, columns=FIELDS).astype("float64")
            if name in frames.spot
            else empty
        )
        for name in names
    }
    returns = {name: endpoint_returns(wide[name]) for name in names}
    totals = np.full((len(hourly), len(SPANS)), np.nan)
    counts = np.zeros(totals.shape, dtype=np.int32)
    for name in names:
        add_peers(totals, counts, returns[name].to_numpy(), members[name])

    decision_days = pd.DatetimeIndex([stamp.floor("D") for stamp in hourly])
    precursors = []
    for name in names:
        factors = pd.DataFrame(
            other_peers(totals, counts, returns[name].to_numpy(), members[name]),
            index=hourly,
            columns=list(SPANS),
        )
        daily = frames.daily_volume.get(name, pd.Series(dtype="float64"))
        daily = daily.astype("float64").reindex(span.days)
        # Existing daily bars only, so turnover becomes NaN 3 days after a symbol's last bar.
        turnover = turnover_on_days(daily.dropna(), decision_days)
        values = spot_values(wide[name], returns[name], factors, turnover)
        values = values.loc[members[name] & wide[name]["close"].notna()]
        precursors.append(values.assign(timestamp=values.index, symbol=name))

    ranks = rank_features(
        pd.concat(precursors, ignore_index=True).sort_values(["timestamp", "symbol"])
    )
    if not len(ranks):
        raise ValueError("No complete 13-channel spot ranks")

    btc = frames.btc.reindex(index=span.macro_hours, columns=list(MACRO_FIELDS[0]))
    eth = frames.eth.reindex(index=span.macro_hours, columns=list(MACRO_FIELDS[1]))
    macro = macro_features(btc.astype("float64"), eth.astype("float64"))
    lagged_keys = pd.DatetimeIndex(ranks["timestamp"]) - MACRO_LAG_HOURS * HOUR
    data = np.concatenate(
        [ranks[SPOT_CHANNELS].to_numpy(), macro.reindex(lagged_keys).to_numpy()], axis=1
    )
    rows = {
        (stamp, name): i
        for i, (stamp, name) in enumerate(zip(ranks["timestamp"], ranks["symbol"], strict=True))
    }

    result = []
    for origin in validated:
        slots = pd.date_range(origin - (SEQUENCE_LENGTH - 1) * HOUR, origin, freq="h")
        selected = []
        tensors = []
        current_members = day_rosters[origin.floor("D")]
        for symbol in current_members:
            indices = [rows.get((stamp, symbol), -1) for stamp in slots]
            if -1 in indices or not np.isfinite(data[indices]).all():
                continue
            selected.append(symbol)
            tensors.append(data[indices].T)
        batch = np.ascontiguousarray(
            np.asarray(tensors).reshape(-1, len(FEATURES), SEQUENCE_LENGTH), dtype="<f4"
        )
        batch.setflags(write=False)
        result.append(TCNWindows(origin, current_members, tuple(selected), batch))
    return TCNFeatures(tuple(result), ranks)
