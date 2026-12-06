"""The approved strategy configuration, checked against the shared research constants.

The strategy is defined by the frozen research modules. The package's strategy.json records
the values it was approved with; this check makes sure the code the application imports still
implements exactly that configuration. A mismatch is a refusal, never an adaptation.
"""

from dataclasses import dataclass

from research.xsec import blend, economics, persistence, sizing, slow, tracking

from paper_trading import vendor
from paper_trading.model.contract import ModelContractError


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


def shared_constants():
    trend = vendor.trend()
    params = trend.TrendParams()
    return {
        ("sleeve_a", "persistence_window_hours"): persistence.WINDOW_HOURS,
        ("sleeve_a", "min_cross_section"): persistence.MIN_CROSS_SECTION,
        ("sleeve_a", "min_executable"): economics.MIN_EXECUTABLE,
        ("sleeve_a", "quantile"): economics.QUANTILE,
        ("sleeve_a", "leg_gross"): economics.LEG_GROSS,
        ("sleeve_a", "b3_anchor"): list(slow.ANCHORS["B3_WEEKLY"]),
        ("sleeve_a", "blend_ratio"): blend.RATIO,
        ("sleeve_a", "sleeves"): tracking.SLEEVES,
        ("sleeve_a", "entry_offset_hours"): tracking.ENTRY_OFFSET_HOURS,
        ("sleeve_a", "exit_offset_hours"): tracking.EXIT_OFFSET_HOURS,
        ("sleeve_a", "annual_turnover"): tracking.PRIMARY_ANNUAL_TURNOVER,
        ("sleeve_a", "cost_one_way"): tracking.COST_ONE_WAY,
        ("sleeve_a", "sizing_leg_gross"): sizing.LEG_GROSS,
        ("sleeve_b", "params"): {
            "top_n": params.top_n,
            "volume_days": params.volume_days,
            "min_history": params.min_history,
            "recent_days": params.recent_days,
            "lookbacks": list(params.lookbacks),
            "target_vol": params.target_vol,
            "vol_days": params.vol_days,
            "band": params.band,
            "cost": params.cost,
        },
    }


def verify_strategy(raw):
    """Return the StrategyConfig, or raise ModelContractError listing every mismatch."""
    problems = []
    for (section, key), expected in shared_constants().items():
        if key == "sizing_leg_gross":
            recorded = raw.get("sleeve_a", {}).get("leg_gross")
        else:
            recorded = raw.get(section, {}).get(key)
        if recorded != expected:
            problems.append(f"{section}.{key}: package {recorded!r} != shared code {expected!r}")
    product = raw.get("product", {})
    if abs(product.get("w_A", 0) + product.get("w_B", 0) - 1.0) > 1e-12:
        problems.append("product weights do not sum to one")
    if raw.get("decision_frequency_hours") != 1:
        problems.append("only an hourly decision clock is implemented by the shared code")
    if problems:
        raise ModelContractError("Strategy configuration mismatch: " + "; ".join(problems))
    return StrategyConfig(raw)
