from pathlib import Path

import pandas as pd

from research.analysis.windows import EMBARGO_BARS, generate_windows
from research.scripts.walkforward import WalkforwardPaths, is_complete, plan_commands

WINDOW = generate_windows(
    pd.Timestamp("2019-01-08", tz="UTC"), pd.Timestamp("2025-12-30 23:00", tz="UTC")
)[0]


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
        assert train[train.index("--embargo-bars") + 1] == str(EMBARGO_BARS)
        assert train[train.index("--seed") + 1] == "0"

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


class TestTrainingHyperparameters:
    def _train_command(self, **kwargs) -> list[str]:
        return plan_commands(
            WINDOW,
            "BTCUSDT-1h",
            WalkforwardPaths(root=Path("wf")),
            Path("data/labeled"),
            **kwargs,
        )[0]

    def test_the_frozen_configuration_passes_no_overrides(self):
        train = self._train_command()

        assert "--learning-rate" not in train
        assert "--patience" not in train

    def test_an_override_reaches_the_training_command(self):
        train = self._train_command(learning_rate=1e-4, patience=20)

        assert train[train.index("--learning-rate") + 1] == "0.0001"
        assert train[train.index("--patience") + 1] == "20"

    def test_each_override_travels_independently(self):
        only_rate = self._train_command(learning_rate=3e-5)
        only_patience = self._train_command(patience=30)

        assert "--learning-rate" in only_rate and "--patience" not in only_rate
        assert "--patience" in only_patience and "--learning-rate" not in only_patience

    def test_the_device_defaults_to_auto(self):
        train = self._train_command()

        assert train[train.index("--device") + 1] == "auto"

    def test_demanding_cuda_reaches_the_training_command(self):
        train = self._train_command(device="cuda")

        assert train[train.index("--device") + 1] == "cuda"
