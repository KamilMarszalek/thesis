import json

import pytest

from research.scripts.select_thresholds import remove_stale_selected_reports, select_threshold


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
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.45, "p_hi": 0.55, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
                {"p_lo": 0.40, "p_hi": 0.60, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
            ],
        )

        assert select_threshold(path) == (0.45, 0.55)

    def test_ties_are_broken_by_the_lower_p_lo_when_p_hi_also_ties(self, tmp_path):
        path = _sweep(
            tmp_path,
            [
                {"p_lo": 0.45, "p_hi": 0.55, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
                {"p_lo": 0.30, "p_hi": 0.55, "metrics": _metrics(1.0, 40, 0.7), "admissible": True},
            ],
        )

        assert select_threshold(path) == (0.30, 0.55)

    def test_a_point_without_a_sharpe_is_skipped(self, tmp_path):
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


def test_stale_selected_reports_are_removed_without_touching_frozen_or_baselines(tmp_path):
    names = [
        "lstm_0.45_0.55.json",
        "lstm_0.45_0.55_equity.csv",
        "lstm_0.4_0.6.json",
        "lstm_0.4_0.6_equity.csv",
        "buy_and_hold.json",
    ]
    for name in names:
        (tmp_path / name).write_text("stale", encoding="utf-8")

    remove_stale_selected_reports(tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "buy_and_hold.json",
        "lstm_0.45_0.55.json",
        "lstm_0.45_0.55_equity.csv",
    ]


class TestMainSurvivesWindowsWithNothingAdmissible:
    def _tree(self, tmp_path, admissible_windows):
        import pandas as pd

        labeled = tmp_path / "labeled"
        labeled.mkdir()
        index = pd.DatetimeIndex(["2019-01-08", "2025-12-30 23:00"], tz="UTC")
        pd.DataFrame({"close": [1.0, 2.0]}, index=index).to_parquet(labeled / "BTCUSDT-1h.parquet")

        out = tmp_path / "wf"
        for window_id in [
            "w1_2023H1",
            "w2_2023H2",
            "w3_2024H1",
            "w4_2024H2",
            "w5_2025H1",
            "w6_2025H2",
        ]:
            directory = out / "backtests" / window_id / "BTCUSDT-1h"
            directory.mkdir(parents=True)
            good = window_id in admissible_windows
            _sweep(
                directory.parent,
                [
                    {
                        "p_lo": 0.45,
                        "p_hi": 0.55,
                        "metrics": _metrics(0.8, 40 if good else 2, 0.7 if good else 0.01),
                        "admissible": good,
                    }
                ],
            )
            (directory.parent / "sweep.json").replace(directory / "sweep.json")
        return labeled, out

    def _run(self, tmp_path, monkeypatch, admissible_windows):
        import argparse

        from research.scripts import select_thresholds

        calls = []
        monkeypatch.setattr(
            select_thresholds.subprocess, "run", lambda command, **kw: calls.append(command)
        )
        labeled, out = self._tree(tmp_path, admissible_windows)
        code = select_thresholds.main(
            argparse.Namespace(labeled_dir=labeled, out=out, symbols=["BTCUSDT-1h"])
        )
        return code, calls

    def test_a_window_without_an_admissible_point_does_not_stop_the_others(
        self, tmp_path, monkeypatch
    ):
        code, calls = self._run(tmp_path, monkeypatch, {"w3_2024H1", "w5_2025H1"})

        assert code == 0
        assert len(calls) == 2

    def test_no_admissible_point_anywhere_still_returns_cleanly(self, tmp_path, monkeypatch):
        code, calls = self._run(tmp_path, monkeypatch, set())

        assert code == 0
        assert calls == []

    def test_the_skipped_windows_are_reported(self, tmp_path, monkeypatch, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._run(tmp_path, monkeypatch, {"w1_2023H1"})

        assert "No admissible configuration in 5 of 6" in caplog.text
