"""Startup verification of `strategy.json` against the imported `quant` strategy code.

Named constants are compared directly; rules encoded as arithmetic (quintile legs, tranche
offsets, blend ratio, no-trade band) are verified by probing `quant` on minimal inputs. Any
mismatch raises `ModelContractError`.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from paper_trading.model.contract import ModelContractError
from quant.execution import HOURLY_TURNOVER_CAP, ONE_WAY_FEE
from quant.nat import not_nat
from quant.no_trade_band import (
    NO_TRADE_BAND_K,
    VOL_BAND_LAG_HOURS,
    VOL_BAND_MIN_PERIODS,
    VOL_BAND_WINDOW_HOURS,
    band_gap,
)
from quant.signals import persistence, trend
from quant.signals.cross_sectional import TargetWeights, blend_weights, desired_book
from quant.signals.sizing import size_target

EXECUTION_VARIANT = "hourly_vol_band_turnover_capped_observed_funding"


@dataclass(frozen=True)
class StrategyConfig:
    raw: dict[str, Any]  # parsed strategy.json

    @property
    def w_a(self) -> float:
        return float(self.raw["product"]["w_A"])

    @property
    def w_b(self) -> float:
        return float(self.raw["product"]["w_B"])

    @property
    def halt_level(self) -> float:
        return float(self.raw["product"]["risk_halt_additive_drawdown"])

    @property
    def trend_history_start(self) -> str:
        return self.raw["sleeve_b"]["history_start"]

    @property
    def cost_one_way(self) -> float:
        return float(self.raw["sleeve_a"]["cost_one_way"])

    @property
    def decision_frequency_hours(self) -> int:
        return int(self.raw["decision_frequency_hours"])


def _quintile_legs() -> tuple[float, float]:
    """Probe `(quantile, leg_gross)` of `size_target` on 20 distinct scores."""
    names = [f"S{i:02d}" for i in range(20)]
    weights = size_target(pd.Series(np.arange(20.0), index=names))
    longs = weights[weights > 0]
    return len(longs) / 20, float(longs.sum())


def _tranches() -> tuple[int, int, int]:
    """Probe `(entry_offset, exit_offset, sleeves)` of `desired_book` from one unit target."""
    start = not_nat(pd.Timestamp("2026-01-01", tz="UTC"))
    schedule = persistence.HourlySchedule(start, start + 24 * persistence.HOUR)
    index = pd.MultiIndex.from_tuples([(start, "S")], names=["timestamp", "symbol"])
    desired = desired_book(
        TargetWeights(schedule, "tcn+momentum", pd.Series([1.0], index=index)),
        schedule.end_exclusive,
    )
    active = np.flatnonzero(desired["S"].to_numpy() != 0)
    return int(active[0]) - 1, int(active[-1]), int(round(1 / desired["S"].iloc[active[0]]))


def _blend_ratio() -> float:
    """Probe TCN share `r` of `blend_weights`: TCN=1 and momentum=3 blend to `r + 3 * (1 - r)`."""
    start = not_nat(pd.Timestamp("2026-01-01", tz="UTC"))
    schedule = persistence.HourlySchedule(start, start + persistence.HOUR)
    index = pd.MultiIndex.from_tuples([(start, "S")], names=["timestamp", "symbol"])
    blended = blend_weights(
        TargetWeights(schedule, "tcn", pd.Series([1.0], index=index)),
        TargetWeights(schedule, "momentum", pd.Series([3.0], index=index)),
    )
    return (3.0 - float(blended.weights.iloc[0])) / 2.0


def _no_trade_band_k() -> float:
    """Probe half-band multiplier `k` of `band_gap` on a unit target and exit invariance."""
    band, _ = band_gap(
        np.array([0.0, 0.5]),
        np.array([1.0, 0.0]),
        np.array([True, True]),
        np.array([1.0, 10.0]),
    )
    if float(band[1]) != 0.0:
        raise ModelContractError("Execution band must be zero on full exits (target == 0)")
    return float(band[0])


def shared_constants() -> dict[tuple[str, ...], Any]:
    quantile, leg_gross = _quintile_legs()
    entry, exit_, sleeves = _tranches()
    return {
        ("sleeve_a", "persistence_window_hours"): persistence.WINDOW_HOURS,
        ("sleeve_a", "min_cross_section"): persistence.MIN_NAMES,
        ("sleeve_a", "min_executable"): persistence.MIN_NAMES,
        ("sleeve_a", "quantile"): quantile,
        ("sleeve_a", "leg_gross"): leg_gross,
        ("sleeve_a", "momentum_anchor"): ["return_168h", 1.0],
        ("sleeve_a", "blend_ratio"): _blend_ratio(),
        ("sleeve_a", "sleeves"): sleeves,
        ("sleeve_a", "entry_offset_hours"): entry,
        ("sleeve_a", "exit_offset_hours"): exit_,
        ("sleeve_a", "annual_turnover"): HOURLY_TURNOVER_CAP * 8760,
        ("sleeve_a", "no_trade_band_k"): _no_trade_band_k(),
        ("sleeve_a", "vol_band_window_hours"): VOL_BAND_WINDOW_HOURS,
        ("sleeve_a", "vol_band_min_periods"): VOL_BAND_MIN_PERIODS,
        ("sleeve_a", "vol_band_lag_hours"): VOL_BAND_LAG_HOURS,
        ("sleeve_a", "cost_one_way"): ONE_WAY_FEE,
        ("sleeve_b", "params"): dict(trend.TREND_PARAMETERS),
        ("product", "w_A"): trend.TCN_SLEEVE_WEIGHT,
        ("product", "w_B"): trend.TREND_SLEEVE_WEIGHT,
        ("execution_variant",): EXECUTION_VARIANT,
    }


def verify_strategy(raw: dict[str, Any]) -> StrategyConfig:
    """Return `StrategyConfig`, or raise `ModelContractError` listing every mismatch."""
    problems = []
    if abs(_no_trade_band_k() - NO_TRADE_BAND_K) > 1e-12:
        problems.append("band_gap default multiplier disagrees with NO_TRADE_BAND_K")
    for key, expected in shared_constants().items():
        recorded = raw.get(key[0]) if len(key) == 1 else raw.get(key[0], {}).get(key[1])
        same = recorded == expected
        if isinstance(expected, float) and isinstance(recorded, (int, float)):
            same = abs(recorded - expected) <= 1e-12
        if not same:
            problems.append(f"{'.'.join(key)}: package {recorded!r} != shared code {expected!r}")
    if raw.get("decision_frequency_hours") != 1:
        problems.append("only an hourly decision clock is implemented by the shared code")
    if problems:
        raise ModelContractError("Strategy configuration mismatch: " + "; ".join(problems))
    return StrategyConfig(raw)
