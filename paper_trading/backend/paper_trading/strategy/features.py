"""Feature Pipeline and Universe Manager: production feature code, application-side data plumbing.

  universe   crypto_quant.universe.membership (daily bars <= D-1, leveraged pairs dated causally)
  inputs     research.serving.tcn_features.compute_tcn_features: 13 cross-sectional spot ranks and
             9 Binance-metrics regime features (row u - 48 h), 24 consecutive hourly rows per origin
  ready      complete window and >= min_cross_section complete windows in the hour

This module only gathers the frames those functions read: hourly and daily spot bars from the
configured sources, the as-of rosters, and the hourly last-valid metrics projection. Every read
is bounded by the decision instant, and the market layer's as-of guard refuses anything later.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from crypto_quant.universe.membership import membership
from paper_trading.market.bars import load_daily, read_bars
from paper_trading.market.sources import metrics_hourly
from paper_trading.model.contract import ModelContractError
from research.serving import tcn_features as tf

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
PIPELINE = ("sp550_tcn_inputs", "1.0")
FEATURES = list(tf.FEATURES)
SEQUENCE_LENGTH = tf.SEQUENCE_LENGTH
MACRO_LAG_HOURS = 48
METRICS = {"btc": ("BTCUSDT", tf.MACRO_FIELDS[0]), "eth": ("ETHUSDT", tf.MACRO_FIELDS[1])}


class MetricsNotAvailable(RuntimeError):
    """Binance metrics do not reach the lagged hour of the last origin yet."""


@dataclass
class FeatureBatch:
    """Inputs for a block of decision hours. Rows of `origins` align with `ready` and `x`."""

    hours: pd.DatetimeIndex
    origins: pd.DataFrame  # timestamp, symbol, reason, ready: the members of each hour's day
    x: np.ndarray  # [n_ready, L, F] float32, rows = origins[ready] in (timestamp, symbol) order
    ranks: pd.DataFrame  # timestamp, symbol, return_168h_rank of the complete spot rows of the hours
    stats: dict = field(default_factory=dict)

    @property
    def ready_keys(self):
        return self.origins.loc[self.origins.ready, ["timestamp", "symbol"]].reset_index(drop=True)


class FeaturePipeline:
    def __init__(self, market, manifest):
        if (manifest.feature_pipeline.name, manifest.feature_pipeline.version) != PIPELINE:
            raise ModelContractError(
                f"Package needs pipeline {manifest.feature_pipeline.name}@{manifest.feature_pipeline.version}, "
                f"this application provides {PIPELINE[0]}@{PIPELINE[1]}"
            )
        if list(manifest.features) != FEATURES:
            unknown = [f for f in manifest.features if f not in FEATURES]
            missing = [f for f in FEATURES if f not in manifest.features]
            raise ModelContractError(
                f"Package features must be the pipeline's {len(FEATURES)} features in order "
                f"(unknown: {unknown or 'none'}; missing: {missing or 'none'})"
            )
        if manifest.sequence_length != SEQUENCE_LENGTH:
            raise ModelContractError(f"Package sequence length {manifest.sequence_length} != pipeline {SEQUENCE_LENGTH}")
        if manifest.preprocessing.regime_lag_hours != MACRO_LAG_HOURS:
            raise ModelContractError(f"Package regime lag {manifest.preprocessing.regime_lag_hours} h != pipeline 48 h")
        self.market = market
        self.features = FEATURES
        self.length = SEQUENCE_LENGTH
        self.min_cross_section = manifest.preprocessing.min_cross_section
        self._membership_cache = {}
        self._daily_cache = {}

    # ------------------------------------------------------------------ universe
    def daily(self, end_day):
        """Daily spot bars (all symbols) with date < end_day."""
        end_day = pd.Timestamp(end_day).floor("D")
        if end_day not in self._daily_cache:
            self.market.guard(end_day)
            self._daily_cache = {end_day: load_daily(self.market.daily_dirs(), end_day)}
        return self._daily_cache[end_day]

    def membership(self, decision_day):
        """Point-in-time members for every day through `decision_day` (inclusive), from bars < it."""
        decision_day = pd.Timestamp(decision_day).floor("D")
        if decision_day not in self._membership_cache:
            self._membership_cache = {decision_day: membership(self.daily(decision_day), decision_day)}
        return self._membership_cache[decision_day]

    def universe(self, decision_day):
        members = self.membership(decision_day)
        return members.loc[members.date == pd.Timestamp(decision_day).floor("D")].reset_index(drop=True)

    # ------------------------------------------------------------------ frames
    def frames(self, hours):
        """The observations `compute_tcn_features` reads for decision hours `hours`."""
        span = tf.feature_span(tuple(hours))
        end = hours[-1] + HOUR
        members = self.membership(hours[-1].floor("D"))
        by_day = {day: tuple(part.symbol) for day, part in members.groupby("date", sort=True)}
        rosters = {day: by_day.get(day, ()) for day in span.roster_days}
        names = sorted(set().union(*rosters.values()))
        spot = {}
        for name in names:
            bars = read_bars(self.market.spot_hourly_dirs(), name, tf.FIELDS, end, start=span.start)
            if not bars.empty:
                bars.index = bars.index.as_unit("ns")
                spot[name] = bars
        daily = self.daily(hours[-1].floor("D"))
        daily = daily.loc[daily.symbol.isin(names)]
        volume = {
            name: pd.Series(part.quote_volume.to_numpy(dtype=float), index=pd.DatetimeIndex(part.date).as_unit("ns"))
            for name, part in daily.groupby("symbol", sort=False)
        }
        macro = {}
        for key, (symbol, fields) in METRICS.items():
            snapshots = self.market.metrics_snapshots(symbol, span.macro_hours[0], span.macro_hours[-1] + HOUR)
            hourly = pd.DataFrame(columns=list(fields), dtype=float) if snapshots is None else metrics_hourly(snapshots)
            if not len(hourly) or hourly.index.max() < span.macro_hours[-1]:
                raise MetricsNotAvailable(f"{symbol} metrics end before {span.macro_hours[-1]}")
            macro[key] = hourly[list(fields)].astype(float)
        return tf.TCNFrames(rosters=rosters, spot=spot, daily_volume=volume, btc=macro["btc"], eth=macro["eth"])

    # ------------------------------------------------------------------ inputs
    def build(self, hours):
        """Model inputs for decision hours `hours` (feature timestamps; decision at hour + 1h).

        Reads only bars with open_time < hours[-1] + 1h, metrics snapshots taken before the lagged
        hour closes, and daily bars of earlier days.
        """
        hours = pd.DatetimeIndex(hours).tz_convert("UTC").as_unit("ns")
        self.market.guard(hours[-1] + HOUR)
        frames = self.frames(hours)
        features = tf.compute_tcn_features(frames, tuple(hours))
        origins, tensors = [], []
        for windows in features.windows:
            complete = set(windows.symbols)
            ready = len(complete) >= self.min_cross_section
            for symbol in windows.members:
                reason = "VALID" if symbol in complete else (
                    "INCOMPLETE_WINDOW" if symbol in frames.spot else "NO_SPOT_HISTORY")
                origins.append((windows.origin, symbol, reason, ready and symbol in complete))
            if ready and len(windows.symbols):
                tensors.append(np.ascontiguousarray(windows.values.transpose(0, 2, 1)))
        origins = pd.DataFrame(origins, columns=["timestamp", "symbol", "reason", "ready"])
        origins["timestamp"] = pd.to_datetime(origins.timestamp, utc=True).dt.as_unit("ns")
        origins["ready"] = origins.ready.astype(bool)
        x = np.concatenate(tensors) if tensors else np.zeros((0, self.length, len(self.features)), dtype=np.float32)
        ranks = features.ranks.loc[features.ranks.timestamp.isin(hours), ["timestamp", "symbol", "return_168h_rank"]]
        ranks = ranks.assign(timestamp=pd.to_datetime(ranks.timestamp, utc=True).dt.as_unit("ns")).reset_index(drop=True)
        stats = dict(
            symbols=len(frames.spot),
            origins=int(len(origins)),
            valid=int((origins.reason == "VALID").sum()),
            ready=int(origins.ready.sum()),
            macro_last=str(min(frames.btc.index.max(), frames.eth.index.max())),
            reasons=origins.reason.value_counts().astype(int).to_dict(),
        )
        return FeatureBatch(hours, origins, x, ranks, stats)
