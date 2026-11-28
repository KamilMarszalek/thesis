from dataclasses import replace
from fractions import Fraction
from typing import Any

import pandas as pd
import pytest

from crypto_quant.evaluation.account_equity import EquitySample, summarize_account_equity
from research.scripts.w9_5a_execution_demo import Scenario, at


def _sample(timestamp, equity, gross=0, leverage=0):
    return EquitySample(
        timestamp,
        None if equity is None else Fraction(equity),
        None if gross is None else Fraction(gross),
        None if leverage is None else Fraction(leverage),
    )


def _summarize(samples, **overrides):
    inputs: dict[str, Any] = {
        "fills": (),
        "orders": (),
        "observed_funding": Fraction(0),
        "funding_complete": True,
        "terminal_cash": Fraction(97),
    }
    return summarize_account_equity(samples, **(inputs | overrides))


def test_known_marked_path_has_exact_returns_drawdown_and_sample_statistics():
    # +25%, -20%, +25% at one year per return. Sample variance is 0.0675.
    result = _summarize(
        _sample(at(0) + pd.Timedelta(days=365 * index), equity, gross, leverage)
        for index, (equity, gross, leverage) in enumerate(
            [(100, 10, "0.1"), (125, 25, "0.2"), (100, 90, "0.9"), (125, 25, "0.2")]
        )
    )

    assert (result.initial_equity, result.final_equity, result.terminal_cash) == (100, 125, 97)
    assert result.periodic_returns == (Fraction(1, 4), -Fraction(1, 5), Fraction(1, 4))
    assert result.total_return == Fraction(1, 4)
    assert result.cagr == pytest.approx(0.07721734501594186)
    assert result.max_drawdown == -Fraction(1, 5)
    assert result.annualized_volatility == pytest.approx(0.2598076211353316)
    assert result.sharpe == pytest.approx(0.3849001794597505)
    assert (result.terminal_gross, result.max_gross) == (25, 90)
    assert (result.terminal_leverage, result.max_leverage) == (Fraction("0.2"), Fraction("0.9"))
    assert result.fill_ratio is None
    assert result.unresolved_orders == 0


def test_irregular_dates_use_elapsed_time_without_annualized_return_dispersion():
    start = at(0)
    result = _summarize(
        [
            _sample(start, 100),
            _sample(start + pd.Timedelta(days=100), 90),
            _sample(start + pd.Timedelta(days=730), 121),
        ]
    )

    assert result.cagr == pytest.approx(0.1)
    assert result.max_drawdown == -Fraction(1, 10)
    assert result.annualized_volatility is None
    assert result.sharpe is None


def test_regular_subannual_grid_scales_volatility_and_sharpe():
    start = at(0)
    result = _summarize(
        _sample(start + pd.Timedelta(hours=4380 * index), equity)
        for index, equity in enumerate([100, 125, 100, 125])
    )

    assert result.cagr == pytest.approx(0.1603972084031947)
    assert result.annualized_volatility == pytest.approx(0.3674234614174767)
    assert result.sharpe == pytest.approx(0.5443310539518174)


def test_zero_variance_yields_zero_volatility_and_undefined_sharpe():
    result = _summarize(_sample(at(index), equity) for index, equity in enumerate([100, 200, 400]))

    assert result.annualized_volatility == 0.0
    assert result.sharpe is None
    assert result.max_drawdown == 0


@pytest.mark.parametrize(
    "middle,admissible,funding_complete",
    [(None, True, True), (0, True, True), (-5, True, True), (110, False, True), (110, True, False)],
)
def test_unresolved_or_inadmissible_paths_preserve_known_cash_and_exposure(
    middle, admissible, funding_complete
):
    result = _summarize(
        [_sample(at(0), 100), _sample(at(1), middle, None, None), _sample(at(2), 120, 30, "0.25")],
        observed_funding=-Fraction(3, 8),
        funding_complete=funding_complete,
        admissible=admissible,
    )

    assert (result.initial_equity, result.final_equity, result.terminal_cash) == (100, 120, 97)
    assert result.observed_funding == -Fraction(3, 8)
    assert result.complete_funding == (-Fraction(3, 8) if funding_complete else None)
    assert (result.terminal_gross, result.terminal_leverage) == (30, Fraction(1, 4))
    assert result.max_gross is None
    assert result.max_leverage is None
    assert result.periodic_returns is None
    assert result.total_return is None
    assert result.cagr is None
    assert result.max_drawdown is None
    assert result.annualized_volatility is None
    assert result.sharpe is None


def test_missing_terminal_mark_does_not_promote_prior_equity_or_cash():
    result = _summarize([_sample(at(0), 100), _sample(at(1), None, None, None)])

    assert result.initial_equity == 100
    assert result.final_equity is None
    assert result.terminal_gross is None
    assert result.terminal_leverage is None
    assert result.terminal_cash == 97


def test_insufficient_samples_allow_defined_endpoints_and_no_dispersion():
    empty = _summarize(())
    single = _summarize([_sample(at(0), 100)])
    two = _summarize([_sample(at(0), 100), _sample(at(1), 100)])

    assert empty.initial_equity is empty.final_equity is empty.periodic_returns is None
    assert single.initial_equity == single.final_equity == 100
    assert single.periodic_returns == ()
    assert single.cagr is single.total_return is single.max_drawdown is None
    assert two.periodic_returns == (Fraction(0),)
    assert two.cagr == two.max_drawdown == 0
    assert two.annualized_volatility is two.sharpe is None


@pytest.mark.parametrize(
    "terminal_equity,compound_return", [(101, Fraction(1, 100)), (99, -Fraction(1, 100))]
)
def test_unrepresentable_cagr_preserves_valid_exact_returns(terminal_equity, compound_return):
    result = _summarize(
        [
            _sample(at(0), 100),
            _sample(at(0) + pd.Timedelta(nanoseconds=1), terminal_equity),
        ]
    )

    assert result.total_return == compound_return
    assert result.cagr is None


def test_actual_execution_costs_and_fill_ratio_survive_missing_account_equity(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5, ask_size="1.39")
    replay = scenario.run(
        [
            scenario.target("rounded", 3, "9.99"),
            scenario.target("unchanged", 9, "1.25"),
            scenario.target("unavailable", 14, "2.25"),
        ]
    )
    result = _summarize(
        [_sample(at(0), 100), _sample(at(20), None, None, None)],
        fills=iter(replay.fills),
        orders=iter(replay.orders),
        extra_unresolved_orders=2,
        observed_funding=Fraction(1, 8),
        funding_complete=False,
    )

    assert result.turnover_notional == Fraction("128.75")
    assert result.fees == Fraction("0.12875")
    assert result.observed_funding == Fraction(1, 8)
    assert result.complete_funding is None
    assert result.fill_ratio == Fraction(125, 1099)
    assert result.unresolved_orders == 4
    assert result.final_equity is None


@pytest.mark.parametrize("duplicate", ["fills", "orders"])
def test_duplicate_execution_population_fails_closed(tmp_path, duplicate):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    replay = scenario.run([scenario.target("buy", 3, "2")])
    inputs = {"fills": replay.fills, "orders": replay.orders}
    inputs[duplicate] *= 2

    with pytest.raises(ValueError, match="Duplicate"):
        _summarize([_sample(at(0), 100), _sample(at(20), 100)], **inputs)


def test_fill_without_a_matching_order_fails_closed(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    replay = scenario.run([scenario.target("buy", 3, "2")])

    with pytest.raises(ValueError, match="matching order"):
        _summarize([_sample(at(0), 100), _sample(at(20), 100)], fills=replay.fills)


def test_order_chronology_must_agree_with_its_fill(tmp_path):
    scenario = Scenario(tmp_path)
    scenario.quote(5, 5)
    replay = scenario.run([scenario.target("buy", 3, "2")])
    early = replace(replay.orders[0], completed_at=at(6))

    with pytest.raises(ValueError, match="chronology"):
        _summarize([_sample(at(0), 100), _sample(at(20), 100)], fills=replay.fills, orders=[early])


@pytest.mark.parametrize("timestamps", [(at(0), at(0)), (at(1), at(0))])
def test_equity_sample_timestamps_must_be_strictly_increasing(timestamps):
    with pytest.raises(ValueError, match="strictly increasing"):
        _summarize(_sample(timestamp, 100) for timestamp in timestamps)
