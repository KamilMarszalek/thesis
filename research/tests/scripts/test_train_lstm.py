import json
import os
import subprocess

import numpy as np
import pandas as pd
import torch

from research.analysis.windows import Window
from research.scripts.walkforward import WalkforwardPaths, plan_commands
from research.serving.export import load_checkpoint
from research.training.provenance import configuration_id


def test_walkforward_training_command_writes_default_deterministic_checkpoint(tmp_path):
    labeled = tmp_path / "labeled"
    labeled.mkdir()
    days = pd.date_range("2025-01-01", periods=4, tz="UTC")
    index = days[0] + pd.to_timedelta(np.arange(3 * 240), unit="min")
    index += pd.to_timedelta(np.repeat(np.arange(3), 240) * (1440 - 240), unit="min")
    row = np.arange(len(index))
    pd.DataFrame({"feature": (row % 17) / 16, "target": row % 2}, index=index).to_parquet(
        labeled / "synthetic.parquet"
    )
    window = Window(1, "synthetic", days[0], days[1], days[1], days[2], days[2], days[3])
    paths = WalkforwardPaths(tmp_path / "walkforward")
    command = plan_commands(window, "synthetic", paths, labeled)[0]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    result = subprocess.run(
        command, check=False, env=env, timeout=120, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr

    path = paths.models("synthetic") / "synthetic_lstm.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    provenance = payload["training_provenance"]
    json.dumps(provenance, allow_nan=False)
    assert provenance["runtime"]["seed"] == 0
    assert provenance["runtime"]["requested_device"] == "auto"
    assert provenance["runtime"]["device"]["torch_device"] == "cpu"
    assert provenance["runtime"]["effective_mode"] == "deterministic"
    assert provenance["runtime"]["settings"]["warn_only"] is False
    assert provenance["config_sha256"] == configuration_id(provenance["config"])
    assert set(provenance["inputs"]) == {"train", "val"}
    assert provenance["inputs"]["train"]["features"]["shape"] == [216, 1]
    order = provenance["batch_order"]
    assert len(order["train_epoch_sha256"]) == len(order["val_epoch_sha256"]) > 0
    assert len(set(order["val_epoch_sha256"])) == 1

    arch, state = load_checkpoint(path)
    assert arch.hidden_size == payload["arch_config"]["hidden_size"]
    assert list(state) == list(payload["state_dict"])
