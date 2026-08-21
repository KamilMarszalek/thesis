import numpy as np
import pandas as pd
import pytest

from research.analysis.regimes import (
    label_regimes,
    regime_edge,
    regime_metrics,
)

BARS_PER_YEAR = 8760.0


def _close(monthly_returns: list[float]) -> pd.Series:
    """One year of hourly closes whose month-over-month returns are exactly as given."""
    values, level = [], 100.0
    index = []
    for month, monthly_return in enumerate(monthly_returns, start=1):
        start = pd.Timestamp(f"2024-{month:02d}-01", tz="UTC")
        hours = pd.date_range(start, periods=24 * 28, freq="1h", tz="UTC")
        step = (1.0 + monthly_return) ** (1.0 / (len(hours) - 1))
        values.extend(level * step ** np.arange(len(hours)))
        index.extend(hours)
        level = values[-1]
    return pd.Series(values, index=pd.DatetimeIndex(index), name="close")


def _curve(bar_returns: list[float], positions: list[float]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(bar_returns), freq="1h", tz="UTC")
    equity = 1000.0 * np.cumprod(1.0 + np.array(bar_returns))
    return pd.DataFrame(
        {"position": positions, "bar_return": bar_returns, "equity": equity}, index=index
    )


class TestLabelRegimes:
    def test_a_flat_market_is_all_consolidation(self):
        labels = label_regimes(_close([0.0] * 12))

        assert set(labels.by_block) == {"konsolidacja"}

    def test_strong_months_are_bull_and_weak_months_are_bear(self):
        returns = [0.5, 0.0, 0.0, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        labels = label_regimes(_close(returns))

        assert labels.by_block.iloc[0] == "hossa"
        assert labels.by_block.iloc[4] == "bessa"
        assert labels.by_block.iloc[1] == "konsolidacja"

    def test_the_threshold_is_the_sample_standard_deviation(self):
        returns = [0.5, 0.0, 0.0, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        labels = label_regimes(_close(returns))

        assert labels.threshold == pytest.approx(np.std(returns, ddof=1), rel=1e-6)

    def test_every_block_gets_exactly_one_label(self):
        labels = label_regimes(_close([0.1, -0.1] * 6))

        assert len(labels.by_block) == 12
        assert labels.by_block.notna().all()


class TestRegimeMetrics:
    def test_a_single_regime_reproduces_the_whole_curve(self):
        """The invariant that keeps this module from becoming a second metrics implementation."""
        bar_returns = list(np.linspace(-0.01, 0.02, 24 * 28 * 12))
        curve = _curve(bar_returns, [1.0] * len(bar_returns))
        labels = label_regimes(_close([0.0] * 12))

        result = regime_metrics(curve, labels)

        assert list(result.index) == ["konsolidacja"]
        expected_sharpe = (
            np.mean(bar_returns) / np.std(bar_returns, ddof=1) * np.sqrt(BARS_PER_YEAR)
        )
        assert result.loc["konsolidacja", "sharpe"] == pytest.approx(expected_sharpe, rel=1e-9)
        assert result.loc["konsolidacja", "n_bars"] == len(bar_returns)

    def test_exposure_counts_only_bars_in_the_market(self):
        bar_returns = [0.01, 0.0, 0.01, 0.0]
        curve = _curve(bar_returns, [1.0, 0.0, 1.0, 0.0])
        labels = label_regimes(_close([0.0] * 12))

        result = regime_metrics(curve, labels)

        assert result.loc["konsolidacja", "exposure"] == pytest.approx(0.5)

    def test_drawdown_and_cagr_are_absent_by_design(self):
        curve = _curve([0.01] * 10, [1.0] * 10)
        labels = label_regimes(_close([0.0] * 12))

        result = regime_metrics(curve, labels)

        assert "max_drawdown" not in result.columns
        assert "cagr" not in result.columns


class TestRegimeEdge:
    def test_a_strategy_matching_its_benchmark_has_zero_edge(self):
        bar_returns = [0.01, -0.005] * 100
        curve = _curve(bar_returns, [1.0] * len(bar_returns))
        labels = label_regimes(_close([0.0] * 12))

        edge = regime_edge(curve, curve, labels)

        assert edge.loc["konsolidacja", "annualized_return"] == pytest.approx(0.0, abs=1e-12)
        assert edge.loc["konsolidacja", "sharpe"] == pytest.approx(0.0, abs=1e-12)

    def test_a_flat_strategy_gives_up_the_whole_benchmark_return(self):
        benchmark = _curve([0.001] * 200, [1.0] * 200)
        strategy = _curve([0.0] * 200, [0.0] * 200)
        labels = label_regimes(_close([0.0] * 12))

        edge = regime_edge(strategy, benchmark, labels)

        assert edge.loc["konsolidacja", "annualized_return"] < 0.0
        assert edge.loc["konsolidacja", "exposure"] == pytest.approx(-1.0)
