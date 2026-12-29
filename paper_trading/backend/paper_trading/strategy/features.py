"""Application-side data plumbing for the `quant.universe` and `quant.features` pipeline.

Reads hourly/daily spot bars and lagged BTC/ETH Binance metrics under the market as-of guard,
then delegates universe selection to `quant.universe.membership` and feature/window packing
to `quant.features.compute_tcn_features`.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from paper_trading.market.bars import load_daily, read_bars
from paper_trading.market.sources import DirectoryMarketData, metrics_hourly
from paper_trading.model.contract import ModelContractError, ModelManifest
from quant import features as qf
from quant.nat import not_nat
from quant.universe import membership

HOUR = not_nat(pd.Timedelta(hours=1))
DAY = not_nat(pd.Timedelta(days=1))
PIPELINE = ("tcn_cross_sectional", "1.0")
FEATURES = list(qf.FEATURES)
SEQUENCE_LENGTH = qf.SEQUENCE_LENGTH
MACRO_LAG_HOURS = qf.MACRO_LAG_HOURS
METRICS = {"btc": ("BTCUSDT", qf.MACRO_FIELDS[0]), "eth": ("ETHUSDT", qf.MACRO_FIELDS[1])}


class MetricsNotAvailable(RuntimeError):
    """Binance derivatives metrics do not yet cover the lagged hour of the last origin."""


@dataclass
class FeatureBatch:
    """Inputs for a block of decision hours. Rows of `origins` align with `ready` and `x`."""

    hours: pd.DatetimeIndex
    origins: pd.DataFrame  # timestamp, symbol, reason, ready
    x: np.ndarray  # [n_ready, L, F] float32, rows = origins[ready] in (timestamp, symbol) order
    ranks: pd.DataFrame  # timestamp, symbol, return_168h_rank
    stats: dict = field(default_factory=dict)

    @property
    def ready_keys(self) -> pd.DataFrame:
        return self.origins.loc[self.origins.ready, ["timestamp", "symbol"]].reset_index(drop=True)


def verify_inputs(manifest: ModelManifest) -> None:
    """Raise `ModelContractError` unless this pipeline provides exactly the inputs of the model."""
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
        raise ModelContractError(
            f"Package sequence length {manifest.sequence_length} != pipeline {SEQUENCE_LENGTH}"
        )
    if manifest.preprocessing.regime_lag_hours != MACRO_LAG_HOURS:
        raise ModelContractError(
            f"Package regime lag {manifest.preprocessing.regime_lag_hours} h != pipeline {MACRO_LAG_HOURS} h"
        )


class FeaturePipeline:
    def __init__(self, market: DirectoryMarketData, manifest: ModelManifest) -> None:
        verify_inputs(manifest)
        self.market = market
        self.features = FEATURES
        self.length = SEQUENCE_LENGTH
        self.min_cross_section = manifest.preprocessing.min_cross_section
        self._membership_cache = {}
        self._daily_cache = {}

    # ------------------------------------------------------------------ universe
    def reload_daily(self) -> None:
        """Forget the cached daily bars and membership, because more daily candles were stored."""
        self._daily_cache = {}
        self._membership_cache = {}

    def daily(self, end_day: pd.Timestamp) -> pd.DataFrame:
        """Daily spot bars (all symbols) with `date < end_day`."""
        end_day = not_nat(pd.Timestamp(end_day)).floor("D")
        if end_day not in self._daily_cache:
            self.market.guard(end_day)
            self._daily_cache = {end_day: load_daily(self.market.daily_dirs(), end_day)}
        return self._daily_cache[end_day]

    def membership(self, decision_day: pd.Timestamp) -> pd.DataFrame:
        """Point-in-time members for every day through `decision_day` (inclusive), from bars < it."""
        decision_day = not_nat(pd.Timestamp(decision_day)).floor("D")
        if decision_day not in self._membership_cache:
            self._membership_cache = {
                decision_day: membership(self.daily(decision_day), decision_day)
            }
        return self._membership_cache[decision_day]

    def universe(self, decision_day: pd.Timestamp) -> pd.DataFrame:
        members = self.membership(decision_day)
        return members.loc[
            members.date == not_nat(pd.Timestamp(decision_day)).floor("D")
        ].reset_index(drop=True)

    # ------------------------------------------------------------------ frames
    def frames(self, hours: pd.DatetimeIndex) -> qf.TCNFrames:
        """Gather point-in-time spot, daily volume, roster, and macro frames for `hours`."""
        span = qf.feature_span(tuple(hours))
        end = hours[-1] + HOUR
        members = self.membership(hours[-1].floor("D"))
        by_day = {day: tuple(part.symbol) for day, part in members.groupby("date", sort=True)}
        rosters = {day: by_day.get(day, ()) for day in span.roster_days}
        names = sorted(set().union(*rosters.values()))
        spot = {}
        for name in names:
            bars = read_bars(self.market.spot_hourly_dirs(), name, qf.FIELDS, end, start=span.start)
            if not bars.empty:
                bars.index = pd.DatetimeIndex(bars.index).as_unit("ns")
                spot[name] = bars
        daily = self.daily(hours[-1].floor("D"))
        daily = daily.loc[daily.symbol.isin(names)]
        volume = {
            name: pd.Series(
                part.quote_volume.to_numpy(dtype=float),
                index=pd.DatetimeIndex(part.date).as_unit("ns"),
            )
            for name, part in daily.groupby("symbol", sort=False)
        }
        macro = {}
        for key, (symbol, fields) in METRICS.items():
            snapshots = self.market.metrics_snapshots(
                symbol, span.macro_hours[0], span.macro_hours[-1] + HOUR
            )
            hourly = (
                pd.DataFrame(columns=list(fields), dtype=float)
                if snapshots is None
                else metrics_hourly(snapshots)
            )
            if not len(hourly) or hourly.index.max() < span.macro_hours[-1]:
                raise MetricsNotAvailable(f"{symbol} metrics end before {span.macro_hours[-1]}")
            macro[key] = hourly[list(fields)].astype(float)
        return qf.TCNFrames(
            rosters=rosters, spot=spot, daily_volume=volume, btc=macro["btc"], eth=macro["eth"]
        )

    # ------------------------------------------------------------------ inputs
    def build(self, hours: pd.DatetimeIndex) -> FeatureBatch:
        """Build causal model inputs `[n_ready, L, F]` for decision hours `hours`."""
        hours = pd.DatetimeIndex(hours).tz_convert("UTC").as_unit("ns")
        self.market.guard(hours[-1] + HOUR)
        frames = self.frames(hours)
        features = qf.compute_tcn_features(frames, tuple(hours))
        origins, tensors = [], []
        for windows in features.windows:
            complete = set(windows.symbols)
            ready = len(complete) >= self.min_cross_section
            for symbol in windows.members:
                reason = (
                    "VALID"
                    if symbol in complete
                    else ("INCOMPLETE_WINDOW" if symbol in frames.spot else "NO_SPOT_HISTORY")
                )
                origins.append((windows.origin, symbol, reason, ready and symbol in complete))
            if ready and len(windows.symbols):
                tensors.append(np.ascontiguousarray(windows.values.transpose(0, 2, 1)))
        origins = pd.DataFrame(origins, columns=["timestamp", "symbol", "reason", "ready"])
        origins["timestamp"] = pd.to_datetime(origins.timestamp, utc=True).dt.as_unit("ns")
        origins["ready"] = origins.ready.astype(bool)
        x = (
            np.concatenate(tensors)
            if tensors
            else np.zeros((0, self.length, len(self.features)), dtype=np.float32)
        )
        ranks = features.ranks.loc[
            features.ranks.timestamp.isin(hours), ["timestamp", "symbol", "return_168h_rank"]
        ]
        ranks = ranks.assign(
            timestamp=pd.to_datetime(ranks.timestamp, utc=True).dt.as_unit("ns")
        ).reset_index(drop=True)
        stats = dict(
            symbols=len(frames.spot),
            origins=int(len(origins)),
            valid=int((origins.reason == "VALID").sum()),
            ready=int(origins.ready.sum()),
            macro_last=str(min(frames.btc.index.max(), frames.eth.index.max())),
            reasons=origins.reason.value_counts().astype(int).to_dict(),
        )
        return FeatureBatch(hours, origins, x, ranks, stats)
