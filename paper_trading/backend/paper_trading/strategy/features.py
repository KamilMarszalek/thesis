"""Feature Pipeline and Universe Manager: shared research functions, application-side data plumbing.

The construction is the one verified by `research/tcn_l24_final_2026/audit_full_causality.py`
(tensors bit-identical to the archived TCN inputs):

  universe   causal_universe.membership   (daily bars <= D-1, leveraged pairs dated causally)
  base 13    holdout.build_panel          (spot 1h, 1464 h warm-up, cross-sectional ranks)
  regime 9   regime.hourly + regime.engineer (Binance metrics), row u - lag, no fill
  windows    sequences.build_windows      (L consecutive same-asset rows, available_at <= decision)
  ready      VALID and >= min_cross_section origins in the hour

Only the reading of bars is redirected (to in-memory frames from the configured sources), exactly
as the audit did with `patch.object`; the computations are the shared functions unchanged.
"""

from dataclasses import dataclass, field
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.tcn_l24_final_2026 import causal_universe, regime
from research.xsec import contract, holdout

from paper_trading import vendor
from paper_trading.model.contract import ModelContractError

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
CLOSE = pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
PANEL_WARMUP_HOURS = 1464  # FORWARD-1 / audit warm-up of the spot panel
METRICS_LEAD = pd.Timedelta(days=30)  # engineered metrics need 168 h of rolling context
SPOT_FIELDS = ["open", "high", "low", "close", "quote_volume", "trades_count"]
BASE_FEATURES = list(holdout.RANKED)
REGIME_FEATURES = list(regime.REGIME)
CATALOG = BASE_FEATURES + REGIME_FEATURES
PIPELINE = ("xsec13_regime9", "1.0")


def build_windows(source, origins, features, length):
    """`sequences.build_windows` for its verified length 24; the same rule parameterised otherwise.

    The parameterised version is tested to reproduce the vendored builder exactly at L = 24.
    """
    if length == 24:
        return vendor.sequences().build_windows(source, origins, features)
    return build_windows_general(source, origins, features, length)


def build_windows_general(source, origins, features, length):
    seq = vendor.sequences()
    hour = seq.HOUR
    times = seq.ns(source.timestamp)
    decisions = seq.ns(origins.timestamp)
    n = len(origins)
    required = decisions[:, None] - np.arange(length - 1, -1, -1, dtype=np.int64)[None, :] * hour
    indices = np.full((n, length), -1, dtype=np.int64)
    reasons = np.full(n, "VALID", dtype="U40")
    symbols = source.symbol.to_numpy()
    want = origins.symbol.to_numpy()
    feature_ok = np.isfinite(source[features].to_numpy(dtype=np.float32)).all(axis=1)
    if "source_valid" in source:
        feature_ok &= source.source_valid.fillna(False).to_numpy(dtype=bool)
    minimum = np.iinfo(np.int64).min
    availability = seq.ns(source.available_at) if "available_at" in source else np.full(len(source), minimum)
    for symbol in pd.unique(want):
        out = np.flatnonzero(want == symbol)
        ids = np.flatnonzero(symbols == symbol)
        if not len(ids):
            reasons[out] = "MISSING_ASSET_HISTORY"
            continue
        ids = ids[np.argsort(times[ids], kind="stable")]
        stamps = times[ids]
        req = required[out]
        pos = np.searchsorted(stamps, req)
        clipped = pos.clip(max=len(stamps) - 1)
        hit = (pos < len(stamps)) & (stamps[clipped] == req)
        selected = ids[clipped]
        duplicate_times = pd.Index(stamps)[pd.Index(stamps).duplicated(keep=False)].unique().to_numpy()
        duplicated = np.isin(req, duplicate_times).any(axis=1)
        nonhour = (decisions[out] % hour != 0) | (decisions[out] == minimum)
        badstamps = stamps[stamps % hour != 0]
        if len(badstamps):
            nonhour |= ((badstamps[None, :] >= req[:, 0, None]) & (badstamps[None, :] <= req[:, -1, None])).any(axis=1)
        local = np.full(len(out), "VALID", dtype="U40")
        ok_time = (availability[selected] != minimum) & (availability[selected] <= decisions[out, None] + hour - 1_000_000)
        local[~ok_time.all(axis=1)] = "UNAVAILABLE_CAUSAL_FEATURE"
        local[~feature_ok[selected].all(axis=1)] = "INVALID_SOURCE_MASK"
        local[~hit.all(axis=1)] = "MISSING_HOURLY_RECORD"
        local[req[:, 0] < stamps[0]] = "MISSING_ASSET_HISTORY"
        local[duplicated] = "DUPLICATE_TIMESTAMP"
        local[nonhour] = "INVALID_CHRONOLOGY"
        good = local == "VALID"
        indices[out[good]] = selected[good]
        reasons[out] = local
    return seq.WindowPlan(indices, required, reasons)


@dataclass
class FeatureBatch:
    """Inputs for a block of decision hours. Rows of `origins` align with `ready` and `x`."""

    hours: pd.DatetimeIndex
    origins: pd.DataFrame  # timestamp, symbol, reason, valid, ready
    x: np.ndarray  # [n_ready, L, F] float32, rows = origins[ready] in (timestamp, symbol) order
    panel: pd.DataFrame  # spot feature rows (timestamp, symbol, ranked features) for the hours
    macro: pd.DataFrame  # engineered regime rows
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
        unknown = [f for f in manifest.features if f not in CATALOG]
        if unknown:
            raise ModelContractError(f"Features not produced by the pipeline: {unknown}")
        self.market = market
        self.features = list(manifest.features)
        self.length = manifest.sequence_length
        self.lag = pd.Timedelta(hours=manifest.preprocessing.regime_lag_hours)
        self.min_cross_section = manifest.preprocessing.min_cross_section
        self._membership_cache = {}
        self._daily_cache = {}

    # ------------------------------------------------------------------ universe
    def daily(self, end_day):
        """Daily spot bars (all symbols) with date < end_day, as `causal_universe.load_daily`."""
        end_day = pd.Timestamp(end_day).floor("D")
        if end_day not in self._daily_cache:
            self.market.guard(end_day)
            self._daily_cache = {end_day: causal_universe.load_daily(self.market.daily_dirs(), end_day)}
        return self._daily_cache[end_day]

    def membership(self, decision_day):
        """Point-in-time members for every day through `decision_day` (inclusive), from bars < it."""
        decision_day = pd.Timestamp(decision_day).floor("D")
        if decision_day not in self._membership_cache:
            daily = self.daily(decision_day)
            members = causal_universe.membership(daily, decision_day)
            self._membership_cache = {decision_day: members}
        return self._membership_cache[decision_day]

    def universe(self, decision_day):
        members = self.membership(decision_day)
        return members.loc[members.date == pd.Timestamp(decision_day).floor("D")].reset_index(drop=True)

    # ------------------------------------------------------------------ base panel
    def base_panel(self, members, start, end):
        names = sorted(members.loc[members.date >= start.floor("D"), "symbol"].unique())
        dirs = self.market.spot_hourly_dirs()
        raw = {}
        for name in names:
            bars = causal_universe.read_bars(dirs, name, SPOT_FIELDS, end, start=start)
            if not bars.empty:
                raw[name] = bars
        names = sorted(raw)
        if not names:
            return pd.DataFrame(columns=["timestamp", "symbol", *BASE_FEATURES]), {"symbols": 0}
        window = members.loc[members.symbol.isin(names)]
        membership = {n: set(p.date) for n, p in window.groupby("symbol")}
        liquidity = {
            n: dict(zip(p.date, p.median_quote_volume_30d, strict=True)) for n, p in window.groupby("symbol")
        }

        def reader(symbol, _sources, stop):
            return raw[symbol].loc[raw[symbol].index < stop]

        with patch.object(holdout, "load_hourly_until", reader):
            rows, stats = holdout.build_panel(names, membership, liquidity, None, start, end)
        rows = rows.reset_index().sort_values(["timestamp", "symbol"], ignore_index=True)
        stats["symbols"] = len(names)
        return rows, stats

    # ------------------------------------------------------------------ regime
    def regime(self, start, end):
        frames = {s: self.market.metrics_snapshots(s, start, end) for s in regime.SYMBOLS}
        if any(f is None or f.empty for f in frames.values()):
            return pd.DataFrame(columns=["timestamp", *REGIME_FEATURES])
        with patch.object(regime, "read_zip", frames.__getitem__):
            btc, eth = [regime.hourly(s, [s]) for s in regime.SYMBOLS]
        engineered = regime.engineer(btc, eth)
        # A row describes snapshots taken inside [h, h+1h): only rows closed before `end` exist.
        return engineered.loc[engineered.timestamp + HOUR <= end].reset_index(drop=True)

    # ------------------------------------------------------------------ inputs
    def source_rows(self, panel, macro):
        rows = panel[["timestamp", "symbol", *BASE_FEATURES]].copy()
        rows["timestamp"] = pd.to_datetime(rows.timestamp, utc=True).dt.as_unit("ns")
        lagged = pd.DataFrame({"timestamp": rows.timestamp - self.lag})
        macro = macro.assign(timestamp=pd.to_datetime(macro.timestamp, utc=True).dt.as_unit("ns"))
        joined = lagged.merge(macro, on="timestamp", how="left", validate="many_to_one")
        for name in REGIME_FEATURES:
            rows[name] = joined[name].to_numpy(dtype=np.float32)
        rows["available_at"] = rows.timestamp + CLOSE
        rows["source_valid"] = np.isfinite(rows[self.features].to_numpy(dtype=np.float32)).all(axis=1)
        return rows

    def scheduled_origins(self, members, hours):
        days = members.loc[members.date.isin(hours.floor("D").unique())]
        out = []
        for hour in hours:
            todays = days.loc[days.date == hour.floor("D"), "symbol"]
            out.append(pd.DataFrame({"timestamp": hour, "symbol": todays.to_numpy()}))
        frame = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["timestamp", "symbol"])
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True).dt.as_unit("ns")
        return frame.sort_values(["timestamp", "symbol"], ignore_index=True)

    def build(self, hours):
        """Model inputs for decision hours `hours` (feature timestamps; decision at hour + 1h).

        Reads only bars with open_time < hours[-1] + 1h, metrics snapshots taken before that
        instant and daily bars of earlier days.
        """
        hours = pd.DatetimeIndex(hours).tz_convert("UTC").as_unit("ns")
        end = hours[-1] + HOUR
        self.market.guard(end)
        first_slot = hours[0] - (self.length - 1) * HOUR
        members = self.membership(hours[-1].floor("D"))
        spot_start = first_slot - PANEL_WARMUP_HOURS * HOUR
        panel, stats = self.base_panel(members, spot_start, end)
        panel = panel.loc[panel.timestamp >= first_slot].reset_index(drop=True)
        macro = self.regime(first_slot - self.lag - METRICS_LEAD, end)
        source = self.source_rows(panel, macro)
        origins = self.scheduled_origins(members, hours)
        plan = build_windows(source, origins, self.features, self.length)
        origins = origins.assign(reason=plan.reasons, valid=plan.eligible)
        origins["ready"] = origins.valid & (
            origins.groupby("timestamp").valid.transform("sum") >= self.min_cross_section
        )
        values = np.ascontiguousarray(source[self.features].to_numpy(dtype=np.float32))
        x = values[plan.indices[origins.ready.to_numpy()]]
        stats.update(
            origins=int(len(origins)),
            valid=int(origins.valid.sum()),
            ready=int(origins.ready.sum()),
            macro_last=str(macro.timestamp.max()) if len(macro) else None,
            reasons=origins.reason.value_counts().astype(int).to_dict(),
        )
        return FeatureBatch(hours, origins, x, panel.loc[panel.timestamp >= hours[0]], macro, stats)
