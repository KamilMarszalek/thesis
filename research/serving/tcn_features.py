"""Synthetic authenticated SP550 observation-to-tensor preparation.

Numerical kernels adapted from W9.2C sealed spot_reconstruct.py and macro_producer.py.
The fixed slot-vintage policy admits observations by their event-specific ingest deadline.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

from crypto_quant.provenance.observations import (
    MeasurementKind,
    ObservationKey,
    ObservationStatus,
    provenance_id,
    require_identifier,
    utc_timestamp,
)
from crypto_quant.provenance.receipt_ledger import LedgerSnapshot

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
ONE_DAY = DAY
WARMUP_HOURS = 910
SEQUENCE_LENGTH = 24
FIELDS = ["open", "high", "low", "close", "quote_volume", "trades_count"]
SPANS = (1, 6, 24, 168)
CHANNELS = [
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
FEATURES = (*CHANNELS, *MACRO_CHANNELS)
INTEREST = "sum_open_interest_value"
RETAIL = "count_long_short_ratio"
TOP = "sum_toptrader_long_short_ratio"
TAKER = "sum_taker_long_short_vol_ratio"
MACRO_FIELDS = ((INTEREST, RETAIL, TOP, TAKER), (INTEREST, RETAIL))


def hourly_grid(bars):
    if bars.empty:
        return bars.copy()
    index = pd.date_range(bars.index[0], bars.index[-1], freq="h")
    wide = bars.reindex(index)
    prices = wide[FIELDS[:4]].to_numpy()
    invalid = (~np.isfinite(prices) | (prices <= 0)).any(axis=1)
    wide.loc[invalid, FIELDS] = np.nan
    return wide


def endpoint_returns(wide):
    close = wide["close"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return pd.DataFrame({span: np.log(close / close.shift(span)) for span in SPANS})


def add_peers(totals, counts, returns, member):
    included = member[:, None] & ~np.isnan(returns)
    has_total = ~np.isnan(totals)
    with np.errstate(invalid="ignore"):
        np.add(totals, returns, out=totals, where=has_total & included)
    np.copyto(totals, returns, where=~has_total & included)
    counts += included


def other_peers(totals, counts, returns, member):
    own_included = member[:, None] & ~np.isnan(returns)
    remaining = counts - own_included
    with np.errstate(divide="ignore", invalid="ignore"):
        sums = np.where(np.isnan(totals), 0.0, totals) - np.where(own_included, returns, 0.0)
        return np.divide(sums, remaining, out=np.full_like(sums, np.nan), where=remaining > 0)


def rolling_beta(own, factor, window=720, minimum=360):
    def average(series):
        return series.rolling(window, min_periods=minimum).mean()

    factor_average = average(factor)
    covariance = average(own * factor) - average(own) * factor_average
    denominator = average(factor**2) - factor_average**2
    return covariance / denominator.where(denominator > 0)


def turnover_on_days(volumes, decision_days):
    if volumes.empty or len(decision_days) == 0:
        return np.full(len(decision_days), np.nan)
    last = min(decision_days.max() - ONE_DAY, volumes.index.max() + 2 * ONE_DAY)
    if last < volumes.index.min():
        return np.full(len(decision_days), np.nan)
    grid = pd.date_range(volumes.index.min(), last, freq="D")
    median = volumes.reindex(grid).rolling(30, min_periods=1).median()
    median.index += ONE_DAY
    return median.reindex(decision_days).to_numpy()


def spot_values(wide, returns, factors, turnover):
    beta = rolling_beta(returns[1], factors[1])
    residual = returns[1] - beta * factors[1]

    def volume_z(source):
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


def rank_features(precursors):
    """Match W9.2C average-tie population ranks and complete-13 filtering."""
    ranks = precursors[["timestamp", "symbol"]].copy()
    for channel in CHANNELS:
        ranks[channel] = (
            precursors.groupby("timestamp", sort=False)[channel]
            .rank(method="average", pct=True)
            .astype("<f4")
        )
    complete = np.isfinite(ranks[CHANNELS].to_numpy()).all(axis=1)
    return ranks.loc[complete].reset_index(drop=True)


def oi_change(observations, hours, bound):
    valid = observations.astype("float64").where(observations != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = np.log(valid / valid.shift(hours))
    return change.where(np.isfinite(change), 0.0).clip(-bound, bound)


def sentiment(observations):
    values = observations.astype("float64")
    rolling = values.rolling(window=168, min_periods=24)
    deviation = rolling.std(ddof=1)
    return ((values - rolling.mean()) / deviation.where(deviation != 0)).fillna(0.0).clip(-3.0, 3.0)


def macro_features(btc, eth):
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
class TCNFeatureSources:
    spot: str
    daily_spot: str
    membership: str
    membership_scope: str
    macro: str
    macro_btc: str
    macro_eth: str
    slot_grace_ns: int

    def __post_init__(self) -> None:
        for name in (
            "spot",
            "daily_spot",
            "membership",
            "membership_scope",
            "macro",
            "macro_btc",
            "macro_eth",
        ):
            require_identifier(getattr(self, name))
        if type(self.slot_grace_ns) is not int or not 0 <= self.slot_grace_ns < HOUR.value:
            raise ValueError("Invalid source slot grace")
        if (
            len({self.spot, self.daily_spot, self.membership, self.macro}) != 4
            or self.macro_btc == self.macro_eth
        ):
            raise ValueError("Ambiguous TCN feature feed identities")

    @property
    def source_id(self) -> str:
        return provenance_id(
            {
                "schema": "SP550_SYNTHETIC_SLOT_VINTAGE_V1",
                "warmup_hours": WARMUP_HOURS,
                "columns": FEATURES,
                "macro_lag_hours": 48,
                **{name: getattr(self, name) for name in self.__slots__},
            }
        )


@dataclass(frozen=True, slots=True)
class TCNInput:
    origin: pd.Timestamp
    cutoff: pd.Timestamp
    members: tuple[str, ...]
    symbols: tuple[str, ...]
    values: np.ndarray
    evidence_id: str

    @property
    def tensor_id(self) -> str:
        return provenance_id(
            {
                "schema": "SP550_TCN_INPUT_V1",
                "origin": self.origin.value,
                "cutoff": self.cutoff.value,
                "evidence": self.evidence_id,
                "members": self.members,
                "symbols": self.symbols,
                "features": FEATURES,
                "values": sha256(self.values.tobytes()).hexdigest(),
            }
        )


@dataclass(frozen=True, slots=True)
class TCNFrames:
    """Observations already admitted for a block of origins, keyed by symbol.

    rosters: as-of UTC membership for every day from the first warm-up day to the last origin.
    spot: hourly bars (FIELDS) by candle open. daily_volume: daily quote volume by UTC day.
    btc, eth: hourly last-valid Binance metrics projections (MACRO_FIELDS) by hour label.
    The caller admits only observations closed by each origin's cutoff; absent rows are missing.
    """

    rosters: Mapping[pd.Timestamp, tuple[str, ...]]
    spot: Mapping[str, pd.DataFrame]
    daily_volume: Mapping[str, pd.Series]
    btc: pd.DataFrame
    eth: pd.DataFrame


@dataclass(frozen=True, slots=True)
class TCNWindows:
    origin: pd.Timestamp
    members: tuple[str, ...]
    symbols: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class TCNFeatures:
    """Packed windows per origin and the complete 13-channel spot ranks they were cut from."""

    windows: tuple[TCNWindows, ...]
    ranks: pd.DataFrame


@dataclass(frozen=True, slots=True)
class FeatureSpan:
    start: pd.Timestamp
    end: pd.Timestamp
    hourly: pd.DatetimeIndex
    days: pd.DatetimeIndex
    roster_days: pd.DatetimeIndex
    macro_hours: pd.DatetimeIndex


def _origins(origins: tuple[pd.Timestamp, ...]) -> tuple[pd.Timestamp, ...]:
    origins = tuple(map(utc_timestamp, origins))
    if (
        not origins
        or origins != tuple(sorted(set(origins)))
        or any(stamp != stamp.floor("h") for stamp in origins)
    ):
        raise ValueError("Expected strictly increasing UTC hour origins")
    return origins


def feature_span(origins: tuple[pd.Timestamp, ...]) -> FeatureSpan:
    """Every slot the features of `origins` read: hourly spot, daily volume, rosters, metrics."""
    origins = _origins(origins)
    start = origins[0] - WARMUP_HOURS * HOUR
    end = origins[-1]
    return FeatureSpan(
        start,
        end,
        pd.date_range(start, end, freq="h"),
        pd.date_range(start.floor("D") - 30 * DAY, end.floor("D"), freq="D")[:-1],
        pd.date_range(start.floor("D"), end.floor("D"), freq="D"),
        pd.date_range(start - 216 * HOUR, end - 48 * HOUR, freq="h"),
    )


def compute_tcn_features(frames: TCNFrames, origins: tuple[pd.Timestamp, ...]) -> TCNFeatures:
    """Compute one causal feature prefix, and pack valid same-symbol hour sequences."""
    origins = _origins(origins)
    span = feature_span(origins)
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
        # W9.2C passes only existing daily bars, so turnover is NaN from last bar + 3 days.
        turnover = turnover_on_days(daily.dropna(), decision_days)
        values = spot_values(wide[name], returns[name], factors, turnover)
        values = values.loc[members[name] & wide[name]["close"].notna()]
        precursors.append(values.assign(timestamp=values.index, symbol=name))
    ranks = rank_features(
        pd.concat(precursors, ignore_index=True).sort_values(["timestamp", "symbol"])
    )
    if not len(ranks):
        raise ValueError("No complete 13-channel spot ranks")

    # As in W9.2C, a missing macro slot is reindexed onto the hourly grid and takes the structural
    # values of the feature definitions (OI change 0, sentiment 0, taker mean, available 1).
    btc = frames.btc.reindex(index=span.macro_hours, columns=list(MACRO_FIELDS[0]))
    eth = frames.eth.reindex(index=span.macro_hours, columns=list(MACRO_FIELDS[1]))
    macro = macro_features(btc.astype("float64"), eth.astype("float64"))
    lagged_keys = pd.DatetimeIndex(ranks["timestamp"]) - 48 * HOUR
    data = np.concatenate(
        [ranks[CHANNELS].to_numpy(), macro.reindex(lagged_keys).to_numpy()], axis=1
    )
    rows = {
        (stamp, name): i
        for i, (stamp, name) in enumerate(zip(ranks["timestamp"], ranks["symbol"], strict=True))
    }
    result = []
    for origin in origins:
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


def prepare_tcn_inputs(
    snapshot: LedgerSnapshot,
    sources: TCNFeatureSources,
    origins: tuple[pd.Timestamp, ...],
    instruments: Mapping[str, str],
) -> tuple[TCNInput, ...]:
    """Admit ledger observations by slot vintage, then compute and bind the feature windows."""
    origins = _origins(origins)
    names = tuple(sorted(instruments))
    if not names or len(set(instruments.values())) != len(names):
        raise ValueError("Expected unambiguous TCN signal roster")
    grace = pd.Timedelta(sources.slot_grace_ns, unit="ns")
    span = feature_span(origins)
    snapshot.require_coverage(span.end + HOUR + grace)
    evidence: list[tuple[int, str]] = []

    def select(source, instrument, stamp, deadline, period=None):
        key = ObservationKey(source, instrument, stamp)
        selection = snapshot.select(key, deadline)
        row = selection.observation
        if selection.status is not ObservationStatus.AVAILABLE or row is None:
            return None
        if period is not None and (
            row.measurement_kind is not MeasurementKind.COMPLETED_PERIOD
            or row.period_start != stamp
            or row.period_end != stamp + period
        ):
            raise ValueError("Feature receipt does not match its completed source period")
        evidence.append((deadline.value, row.binding_id))
        return row

    def numbers(source, instrument, index, fields, period, *, use_grace=True):
        selected = []
        for stamp in index:
            row = select(
                source,
                instrument,
                stamp,
                stamp + period + (grace if use_grace else pd.Timedelta(0)),
                period,
            )
            if row is None:
                selected.append([np.nan] * len(fields))
                continue
            numeric = snapshot.numeric_fields(row)
            if set(numeric) != set(fields):
                raise ValueError("Unexpected TCN source observation columns")
            selected.append([numeric[field] for field in fields])
        return pd.DataFrame(selected, index=index, columns=fields, dtype="float64")

    day_rosters = {}
    for stamp in span.roster_days:
        row = select(sources.membership, sources.membership_scope, stamp, stamp)
        value = None if row is None else row.value
        if (
            not isinstance(value, tuple)
            or not set(value) <= set(names)
            or row is None
            or row.measurement_kind is not MeasurementKind.POINT
        ):
            raise ValueError("Missing or invalid as-of UTC membership roster")
        day_rosters[stamp] = value

    # The synthetic source supplies one authenticated hourly last-valid projection per macro feed.
    frames = TCNFrames(
        rosters=day_rosters,
        spot={
            name: numbers(sources.spot, instruments[name], span.hourly, FIELDS, HOUR)
            for name in names
        },
        daily_volume={
            name: numbers(
                sources.daily_spot,
                instruments[name],
                span.days,
                ("quote_volume",),
                DAY,
                use_grace=False,
            )["quote_volume"]
            for name in names
        },
        btc=numbers(sources.macro, sources.macro_btc, span.macro_hours, MACRO_FIELDS[0], HOUR),
        eth=numbers(sources.macro, sources.macro_eth, span.macro_hours, MACRO_FIELDS[1], HOUR),
    )
    features = compute_tcn_features(frames, origins)

    ordered_evidence = iter(sorted(evidence))
    next_receipt = next(ordered_evidence, None)
    running = sha256(sources.source_id.encode())
    result = []
    for windows in features.windows:
        cutoff = windows.origin + HOUR + grace
        while next_receipt is not None and next_receipt[0] <= cutoff.value:
            running.update(f"{next_receipt[0]}:{next_receipt[1]}\n".encode())
            next_receipt = next(ordered_evidence, None)
        result.append(
            TCNInput(
                windows.origin,
                cutoff,
                windows.members,
                windows.symbols,
                windows.values,
                running.hexdigest(),
            )
        )
    return tuple(result)
