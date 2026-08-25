import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

ALWAYS_AVAILABLE = [
    "research/build_features.py",
    "research/scripts/aggregate_results.py",
    "research/scripts/align_feature_sets.py",
    "research/scripts/build_labels.py",
    "research/scripts/build_volume_profiles.py",
    "research/scripts/crosscheck_backtest.py",
    "research/scripts/export_onnx.py",
    "research/scripts/select_thresholds.py",
    "research/scripts/train_lstm.py",
    "research/scripts/train_trees.py",
    "research/scripts/walkforward.py",
]

NEEDS_PLOTS_GROUP = {"research/scripts/plot_results.py": "matplotlib"}

ENTRY_POINTS = ALWAYS_AVAILABLE + list(NEEDS_PLOTS_GROUP)


def run_help(script: str) -> subprocess.CompletedProcess[str]:
    optional_module = NEEDS_PLOTS_GROUP.get(script)
    if optional_module and importlib.util.find_spec(optional_module) is None:
        pytest.skip(f"{script} needs the optional '{optional_module}' dependency group")
    return subprocess.run(
        [sys.executable, script, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_the_script_starts_and_prints_its_usage(script: str) -> None:
    completed = run_help(script)

    assert completed.returncode == 0, (
        f"{script} --help exited {completed.returncode}\n{completed.stderr}"
    )
    assert "usage:" in completed.stdout


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_the_script_has_a_help_description(script: str) -> None:
    completed = run_help(script)
    body = completed.stdout.split("usage:", 1)[-1]

    assert len(body.strip().splitlines()) > 1, f"{script} shows a usage line but no description"
