"""Startup verification of `strategy.json` against the imported `quant` strategy code.

Named constants are compared directly; rules encoded as arithmetic (quintile legs, tranche
offsets, blend ratio) are verified by probing `quant` on minimal inputs. Any mismatch raises
`ModelContractError`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from paper_trading.model.contract import ModelContractError
from quant.execution import HOURLY_TURNOVER_CAP, ONE_WAY_FEE
from quant.signals import persistence, trend
from quant.signals.cross_sectional import TargetWeights, blend_weights, desired_book
from quant.signals.sizing import size_target

EXECUTION_VARIANT = "hourly_turnover_capped_observed_funding"


@dataclass(frozen=True)
class StrategyConfig:
    raw: dict

    @property
    def w_a(self):
        return float(self.raw["product"]["w_A"])

    @property
    def w_b(self):
        return float(self.raw["product"]["w_B"])

    @property
    def halt_level(self):
        return float(self.raw["product"]["risk_halt_additive_drawdown"])

    @property
    def trend_history_start(self):
        return self.raw["sleeve_b"]["history_start"]

    @property
    def cost_one_way(self):
        return float(self.raw["sleeve_a"]["cost_one_way"])

    @property
    def decision_frequency_hours(self):
        return int(self.raw["decision_frequency_hours"])


def _quintile_legs():
    """Probe `(quantile, leg_gross)` of `size_target` on 20 distinct scores."""
    names = [f"S{i:02d}" for i in range(20)]
    weights = size_target(pd.Series(np.arange(20.0), index=names))
    longs = weights[weights > 0]
    return len(longs) / 20, float(longs.sum())


def _tranches():
    """Probe `(entry_offset, exit_offset, sleeves)` of `desired_book` from one unit target."""
    start = pd.Timestamp("2026-01-01", tz="UTC")
    schedule = persistence.HourlySchedule(start, start + 24 * persistence.HOUR)
    index = pd.MultiIndex.from_tuples([(start, "S")], names=["timestamp", "symbol"])
    desired = desired_book(
        TargetWeights(schedule, "tcn+momentum", pd.Series([1.0], index=index)),
        schedule.end_exclusive,
    )
    active = np.flatnonzero(desired["S"].to_numpy() != 0)
    return int(active[0]) - 1, int(active[-1]), int(round(1 / desired["S"].iloc[active[0]]))


def _blend_ratio():
    """Probe TCN share `r` of `blend_weights`: TCN=1 and momentum=3 blend to `r + 3 * (1 - r)`."""
    start = pd.Timestamp("2026-01-01", tz="UTC")
    schedule = persistence.HourlySchedule(start, start + persistence.HOUR)
    index = pd.MultiIndex.from_tuples([(start, "S")], names=["timestamp", "symbol"])
    blended = blend_weights(
        TargetWeights(schedule, "tcn", pd.Series([1.0], index=index)),
        TargetWeights(schedule, "momentum", pd.Series([3.0], index=index)),
    )
    return (3.0 - float(blended.weights.iloc[0])) / 2.0


def shared_constants():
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
        ("sleeve_a", "cost_one_way"): ONE_WAY_FEE,
        ("sleeve_b", "params"): dict(trend.TREND_PARAMETERS),
        ("product", "w_A"): trend.TCN_SLEEVE_WEIGHT,
        ("product", "w_B"): trend.TREND_SLEEVE_WEIGHT,
        ("execution_variant",): EXECUTION_VARIANT,
    }


def verify_strategy(raw):
    """Return `StrategyConfig`, or raise `ModelContractError` listing every mismatch."""
    problems = []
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
