import subprocess
import sys
from pathlib import Path

import pandas as pd

from research.analysis.windows import generate_windows
from research.scripts.walkforward import WalkforwardPaths, is_complete, parse_args, plan_commands

WINDOW = generate_windows(
    pd.Timestamp("2019-01-08", tz="UTC"), pd.Timestamp("2025-12-30 23:00", tz="UTC")
)[0]


def test_parent_cli_help_runs_from_repository_root():
    result = subprocess.run(
        [sys.executable, "research/scripts/walkforward.py", "--help"],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--from-window" in result.stdout
    assert "--symbols" in result.stdout


def test_parent_parses_valid_arguments(monkeypatch, tmp_path):
    labeled = tmp_path / "labeled"
    out = tmp_path / "walkforward"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "walkforward.py",
            "--labeled-dir",
            str(labeled),
            "--out",
            str(out),
            "--symbols",
            "synthetic",
            "--from-window",
            "2",
            "--force",
        ],
    )

    args = parse_args()

    assert (args.labeled_dir, args.out) == (labeled, out)
    assert args.symbols == ["synthetic"]
    assert args.from_window == 2
    assert args.force is True


class TestWalkforwardPaths:
    def test_every_artefact_lands_under_its_window(self):
        paths = WalkforwardPaths(root=Path("artifacts/walkforward"))

        assert paths.bundles("w1_2023H1") == Path("artifacts/walkforward/bundles/w1_2023H1")
        assert paths.backtests("w1_2023H1") == Path("artifacts/walkforward/backtests/w1_2023H1")

    def test_two_windows_never_share_a_directory(self):
        paths = WalkforwardPaths(root=Path("artifacts/walkforward"))

        assert paths.bundles("w1_2023H1") != paths.bundles("w2_2023H2")
        assert paths.backtests("w1_2023H1") != paths.backtests("w2_2023H2")


class TestPlanCommands:
    def _commands(self) -> list[list[str]]:
        return plan_commands(
            WINDOW, "BTCUSDT-1h", WalkforwardPaths(root=Path("wf")), Path("data/labeled")
        )

    def test_it_trains_then_exports_then_backtests_then_sweeps(self):
        commands = self._commands()

        assert commands[0][1].endswith("train_lstm.py")
        assert commands[1][1].endswith("export_onnx.py")
        assert commands[2][commands[2].index("--") + 1] == "backtest"
        assert commands[3][commands[3].index("--") + 1] == "sweep"
        assert len(commands) == 4

    def test_training_uses_the_window_dates_and_the_embargo(self):
        train = self._commands()[0]

        assert "--val-start" in train
        assert train[train.index("--val-start") + 1] == "2022-07-01"
        assert train[train.index("--test-start") + 1] == "2023-01-01"
        assert train[train.index("--embargo-bars") + 1] == "24"

    def test_training_is_bound_to_the_window_train_start(self):
        train = self._commands()[0]

        assert "--train-start" in train
        assert train[train.index("--train-start") + 1] == "2019-07-01"

    def test_the_backtest_is_bounded_on_both_ends(self):
        backtest = self._commands()[2]

        assert backtest[backtest.index("--test-start") + 1] == "2023-01-01"
        assert backtest[backtest.index("--test-end") + 1] == "2023-07-01"

    def test_the_backtest_uses_the_frozen_thresholds(self):
        backtest = self._commands()[2]

        assert backtest[backtest.index("--p-hi") + 1] == "0.55"
        assert backtest[backtest.index("--p-lo") + 1] == "0.45"

    def test_the_sweep_runs_on_the_validation_span_not_the_test_span(self):
        sweep = self._commands()[3]

        assert sweep[sweep.index("--test-start") + 1] == "2022-07-01"
        assert sweep[sweep.index("--test-end") + 1] == "2023-01-01"

    def test_training_and_export_write_into_the_window_directories(self):
        train, export = self._commands()[0], self._commands()[1]

        assert train[train.index("--models-dir") + 1] == str(Path("wf/models/w1_2023H1"))
        assert export[export.index("--bundles-dir") + 1] == str(Path("wf/bundles/w1_2023H1"))


class TestIsComplete:
    def test_a_window_without_a_report_is_incomplete(self, tmp_path):
        assert not is_complete(WINDOW, "BTCUSDT-1h", WalkforwardPaths(root=tmp_path))

    def test_a_window_with_partial_reports_is_incomplete(self, tmp_path):
        paths = WalkforwardPaths(root=tmp_path)
        reports = paths.backtests(WINDOW.window_id) / "BTCUSDT-1h"
        reports.mkdir(parents=True)
        for name in [
            "buy_and_hold.json",
            "lstm_0.45_0.55.json",
            "rsi_30_70.json",
            "sma_crossover_24_168.json",
        ]:
            (reports / name).write_text("{}", encoding="utf-8")

        assert not is_complete(WINDOW, "BTCUSDT-1h", paths)

    def test_a_window_is_complete_once_every_report_exists(self, tmp_path):
        paths = WalkforwardPaths(root=tmp_path)
        reports = paths.backtests(WINDOW.window_id) / "BTCUSDT-1h"
        reports.mkdir(parents=True)
        for name in [
            "buy_and_hold.json",
            "lstm_0.45_0.55.json",
            "rsi_30_70.json",
            "sma_crossover_24_168.json",
            "sweep.json",
        ]:
            (reports / name).write_text("{}", encoding="utf-8")

        assert is_complete(WINDOW, "BTCUSDT-1h", paths)
