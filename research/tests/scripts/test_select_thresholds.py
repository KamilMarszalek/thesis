import json

import pytest

from research.scripts.select_thresholds import select_threshold


def _metrics(sharpe: float, n_trades: int, exposure: float) -> dict:
    return {
        "total_return": sharpe / 10.0,
        "cagr": 0.0,
        "annualized_volatility": 0.1,
        "sharpe": sharpe,
        "sortino": None,
        "max_drawdown": -0.1,
        "calmar": None,
        "win_rate": None,
        "profit_factor": None,
        "turnover": 10.0,
        "n_trades": n_trades,
        "avg_holding_bars": None,
        "exposure": exposure,
        "n_bars": 4000,
        "sharpe_in_market": sharpe,
    }


def _sweep(tmp_path, points):
    path = tmp_path / "sweep.json"
    path.write_text(
        json.dumps(
            {
                "symbol": "BTCUSDT-1h",
                "config": {
                    "commission_bps": 10.0,
                    "slippage_bps": 5.0,
                    "test_start": "2022-07-01",
                    "test_end": "2023-01-01",
                    "features_hash": "f9c02031",
                },
                "baselines": [],
                "grid": points,
                "n_time_gaps": 0,
            }
        ),
        encoding="utf-8",
    )
    return path


class TestSelectThreshold:
    def test_it_picks_the_best_admissible_point(self, tmp_path):
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.45, "p_hi": 0.55, "metrics": _metrics(0.8, 40, 0.7), "admissible": True},
                {"p_lo": 0.40, "p_hi": 0.60, "metrics": _metrics(1.2, 20, 0.4), "admissible": True},
            ],
        )

        assert select_threshold(path) == (0.40, 0.60)

    def test_an_inadmissible_point_never_wins_however_good_it_looks(self, tmp_path):
        """p_hi=0.65 posted Sharpe 1.712 on two trades. That is the whole reason for the filter."""
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.45, "p_hi": 0.55, "metrics": _metrics(0.8, 40, 0.7), "admissible": True},
                {
                    "p_lo": 0.50,
                    "p_hi": 0.65,
                    "metrics": _metrics(1.712, 2, 0.01),
                    "admissible": False,
                },
            ],
        )

        assert select_threshold(path) == (0.45, 0.55)

    def test_ties_are_broken_by_the_lower_p_hi(self, tmp_path):
        """Equal sharpe: the key's second component (-p_hi) must decide, favouring p_hi=0.55."""
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.45, "p_hi": 0.55, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
                {"p_lo": 0.40, "p_hi": 0.60, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
            ],
        )

        assert select_threshold(path) == (0.45, 0.55)

    def test_ties_are_broken_by_the_lower_p_lo_when_p_hi_also_ties(self, tmp_path):
        """Equal sharpe AND equal p_hi: only the key's third component (-p_lo) can decide.

        The winning point (p_lo=0.30) is listed second, so a rule that drops the third key
        (and falls back to file order via Python's stable max) would wrongly keep the first
        point instead.
        """
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.45, "p_hi": 0.55, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
                {"p_lo": 0.30, "p_hi": 0.55, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
            ],
        )

        assert select_threshold(path) == (0.30, 0.55)

    def test_a_point_without_a_sharpe_is_skipped(self, tmp_path):
        """The null point would win if None were read as 0.0 - every rival is negative.

        A correct implementation filters the null point out and falls back to the best
        (least negative) admissible rival. A buggy one that substitutes 0.0 for None would
        instead keep the null point, since 0.0 beats every negative sharpe here.
        """
        no_sharpe = _metrics(0.0, 40, 0.7) | {"sharpe": None}
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.30, "p_hi": 0.50, "metrics": no_sharpe, "admissible": True},
                {
                    "p_lo": 0.45,
                    "p_hi": 0.55,
                    "metrics": _metrics(-0.3, 40, 0.7),
                    "admissible": True,
                },
                {
                    "p_lo": 0.40,
                    "p_hi": 0.60,
                    "metrics": _metrics(-0.6, 40, 0.7),
                    "admissible": True,
                },
            ],
        )

        assert select_threshold(path) == (0.45, 0.55)

    def test_a_sweep_with_nothing_admissible_is_an_error(self, tmp_path):
        path = _sweep(
            tmp_path,
            [{"p_lo": 0.50, "p_hi": 0.65, "metrics": _metrics(1.7, 2, 0.01), "admissible": False}],
        )

        with pytest.raises(ValueError, match="admissible"):
            select_threshold(path)
