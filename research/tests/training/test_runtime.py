import os
import subprocess
import sys
import textwrap

import pytest


def run_python(source: str) -> None:
    env = os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(source)],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip("CUDA is unavailable")
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_does_not_change_runtime():
    run_python("""
        import os
        import random
        import numpy as np
        import torch

        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state())

        import research.training.runtime

        assert not torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.deterministic
        assert torch.backends.cudnn.benchmark
        assert not torch.cuda.is_initialized()
        assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
        assert random.getstate() == before[0]
        np.testing.assert_equal(list(np.random.get_state()), list(before[1]))
        assert torch.equal(torch.get_rng_state(), before[2])
    """)


def test_cpu_default_seed_effective_settings_and_receipt():
    run_python("""
        import json
        import os
        import random
        from unittest.mock import patch

        import numpy as np
        import torch
        from research.models.lstm_config import LSTMTrainingConfig
        from research.training.runtime import TrainingRuntime

        assert LSTMTrainingConfig().seed == 0
        assert LSTMTrainingConfig().device == "auto"
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        expected_cpu_rng = torch.Generator(device="cpu").manual_seed(42).get_state()

        with patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
             patch.object(torch.cuda, "init", side_effect=AssertionError), \
             patch.object(torch.cuda, "manual_seed_all", side_effect=AssertionError):
            runtime = TrainingRuntime(seed=42, device="cpu")
            with patch.object(torch.version, "cuda", None):
                assert TrainingRuntime().device.type == "cpu"

        runtime = TrainingRuntime(seed=42, device="cpu")
        assert torch.equal(torch.get_rng_state(), expected_cpu_rng)
        assert random.random() == random.Random(42).random()
        assert np.random.random() == np.random.RandomState(42).random_sample()
        assert not torch.cuda.is_initialized()
        assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ

        receipt = json.loads(json.dumps(runtime.receipt(), allow_nan=False))
        assert receipt["requested_mode"] == receipt["effective_mode"] == "deterministic"
        assert receipt["seed"] == 42
        assert receipt["device"]["torch_device"] == "cpu"
        assert receipt["cuda_driver_version"] is None
        assert receipt["cudnn_version"] is None
        assert receipt["settings"]["deterministic_algorithms"] is True
        assert receipt["settings"]["warn_only"] is False
        assert receipt["settings"]["cudnn_deterministic"] is True
        assert receipt["settings"]["cudnn_benchmark"] is False
        assert receipt["settings"]["float32_matmul_precision"] == "high"

        for seed in (-1, 2**32, True, 1.5):
            try:
                TrainingRuntime(seed=seed, device="cpu")
            except ValueError as exc:
                assert "seed" in str(exc)
            else:
                raise AssertionError("Invalid seed was accepted")

        try:
            TrainingRuntime(device="mps")
        except ValueError as exc:
            assert "device" in str(exc)
        else:
            raise AssertionError("Unsupported device was accepted")
    """)


def test_unsupported_operation_and_runtime_drift_fail():
    run_python("""
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        from research.training.runtime import TrainingRuntime
        from research.training.train import train_model

        runtime = TrainingRuntime(device="cpu")
        loader = DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2)))

        class UnsupportedModel(nn.Linear):
            def forward(self, x):
                torch.zeros(2).put_(torch.tensor([0, 0]), torch.tensor([1., 2.]))
                return super().forward(x).squeeze(-1)

        model = UnsupportedModel(1, 1)
        try:
            train_model(model, loader, loader, 1, 0.01, runtime=runtime)
        except RuntimeError as exc:
            assert "put_" in str(exc) and "deterministic implementation" in str(exc)
        else:
            raise AssertionError("Unsupported operation executed")

        for change, restore, key in (
            (lambda: torch.use_deterministic_algorithms(True, warn_only=True),
             lambda: torch.use_deterministic_algorithms(True), "warn_only"),
            (lambda: setattr(torch.backends.cudnn, "benchmark", True),
             lambda: setattr(torch.backends.cudnn, "benchmark", False), "cudnn_benchmark"),
            (lambda: torch.set_float32_matmul_precision("medium"),
             lambda: torch.set_float32_matmul_precision("highest"), "float32_matmul_precision"),
        ):
            change()
            try:
                train_model(model, loader, loader, 1, 0.01, runtime=runtime)
            except RuntimeError as exc:
                assert key in str(exc)
            else:
                raise AssertionError("Training accepted settings drift")
            finally:
                restore()
    """)


def test_cuda_environment_order_and_effective_workspace():
    run_python("""
        import os
        from unittest.mock import patch

        import torch
        from research.training.runtime import TrainingRuntime

        if torch.version.cuda is None:
            raise SystemExit(77)
        is_available, init = torch.cuda.is_available, torch.cuda.init
        calls = []

        def availability():
            calls.append("available")
            assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            if not is_available():
                raise SystemExit(77)
            return True

        def start():
            calls.append("init")
            assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            assert not torch.cuda.is_initialized()
            init()

        with patch.object(torch.cuda, "is_available", availability), \
             patch.object(torch.cuda, "init", start):
            runtime = TrainingRuntime(seed=42, device="cuda")

        assert calls == ["available", "init"]
        assert runtime.device.type == "cuda"
        assert torch.cuda.is_initialized()
        assert torch.equal(
            torch.cuda.get_rng_state(runtime.device),
            torch.Generator(device=runtime.device).manual_seed(42).get_state(),
        )
        assert runtime.receipt()["settings"]["cublas_workspace_bytes"] == 33554432
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}):
            try:
                runtime.validate()
            except RuntimeError as exc:
                assert "CUBLAS_WORKSPACE_CONFIG" in str(exc)
            else:
                raise AssertionError("Changed cuBLAS environment was accepted")
        for inherited in (":4096:8", ""):
            with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": inherited}):
                try:
                    TrainingRuntime(device="cuda")
                except RuntimeError as exc:
                    assert "already initialized" in str(exc)
                else:
                    raise AssertionError("Late configuration was accepted")
    """)


def test_conflicting_or_overridden_cuda_workspace_fails():
    run_python("""
        import os
        from unittest.mock import patch

        import torch
        from research.training.runtime import TrainingRuntime

        if torch.version.cuda is None:
            raise SystemExit(77)
        with (
            patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}),
            patch.object(torch.cuda, "is_available", side_effect=AssertionError),
        ):
            try:
                TrainingRuntime(device="auto")
            except RuntimeError as exc:
                assert "CUBLAS_WORKSPACE_CONFIG" in str(exc)
            else:
                raise AssertionError("Conflicting cuBLAS setting was accepted")
        assert not torch.cuda.is_initialized()

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if not torch.cuda.is_available():
            raise SystemExit(77)
        torch.backends.cuda.cublas_workspace_size(1)
        try:
            TrainingRuntime(device="cuda")
        except RuntimeError as exc:
            assert "workspace size" in str(exc)
        else:
            raise AssertionError("Effective cuBLAS override was accepted")
    """)


def test_runtime_receipt_rejects_seed_replaced_by_another_initialization():
    run_python("""
        from research.training.runtime import TrainingRuntime

        old = TrainingRuntime(seed=1, device="cpu")
        current = TrainingRuntime(seed=2, device="cpu")
        assert current.receipt()["seed"] == 2
        try:
            old.receipt()
        except RuntimeError as exc:
            assert "superseded" in str(exc)
        else:
            raise AssertionError("Receipt accepted a superseded seed")
    """)
