import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from research.models.lstm_config import LSTMArchConfig
from research.models.lstm_model import LSTMModel
from research.serving import export as export_mod
from research.serving.export import (
    ScalerBundle,
    apply_scaler,
    export_symbol,
    features_hash,
    load_checkpoint,
    select_parity_window,
)

SYMBOL = "BTCUSDT-1h"
SEQ_LENGTH = 16
N_FEATURES = 4
HORIZON = 24
FEATURE_COLS = [f"feat_{i}" for i in range(N_FEATURES)]


def _make_inputs(root: Path) -> dict:
    models_dir = root / "models"
    scalers_dir = root / "scalers"
    bundles_dir = root / "bundles"
    for d in (models_dir, scalers_dir, bundles_dir):
        d.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    arch = LSTMArchConfig()
    model = LSTMModel(
        input_size=N_FEATURES,
        hidden_size=arch.hidden_size,
        num_layers=arch.num_layers,
        dropout=arch.dropout,
        output_size=arch.output_size,
    ).eval()
    torch.save(
        {"state_dict": model.state_dict(), "arch_config": asdict(arch)},
        models_dir / f"{SYMBOL}_lstm.pt",
    )

    scaler = StandardScaler().fit(np.random.default_rng(1).normal(size=(200, N_FEATURES)))
    joblib.dump(
        {"scaler": scaler, "feature_cols": FEATURE_COLS},
        scalers_dir / f"{SYMBOL}_scaler.joblib",
    )

    df = pd.DataFrame(
        np.random.default_rng(2).normal(size=(50, N_FEATURES)).astype(np.float32),
        columns=FEATURE_COLS,
    )
    df["target"] = 0
    df["future_return"] = 0.0

    return {
        "df": df,
        "models_dir": models_dir,
        "scalers_dir": scalers_dir,
        "bundles_dir": bundles_dir,
    }


def _run_export(inp: dict) -> Path:
    return export_symbol(
        SYMBOL,
        inp["df"],
        models_dir=inp["models_dir"],
        scalers_dir=inp["scalers_dir"],
        bundles_dir=inp["bundles_dir"],
        seq_length=SEQ_LENGTH,
        horizon=HORIZON,
    )


def _staging_leftovers(bundles_dir: Path) -> list[str]:
    return [p.name for p in bundles_dir.glob(".*staging*")]


@pytest.fixture(scope="session")
def exported_bundle(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("export_ok")
    inp = _make_inputs(root)
    return _run_export(inp)


@pytest.fixture
def fresh_inputs(tmp_path) -> dict:
    return _make_inputs(tmp_path)


def test_export_creates_complete_bundle(exported_bundle: Path):
    assert exported_bundle.name == SYMBOL
    assert sorted(os.listdir(exported_bundle)) == [
        "model.onnx",
        "model_card.json",
        "parity_case.json",
        "scaler.json",
    ]


def test_export_leaves_no_staging(exported_bundle: Path):
    assert _staging_leftovers(exported_bundle.parent) == []


def test_scaler_json_contract(exported_bundle: Path):
    data = json.loads((exported_bundle / "scaler.json").read_text())
    assert data["feature_cols"] == FEATURE_COLS
    assert len(data["mean"]) == N_FEATURES
    assert len(data["scale"]) == N_FEATURES


def test_model_card_contract(exported_bundle: Path):
    card = json.loads((exported_bundle / "model_card.json").read_text())
    assert card["symbol"] == SYMBOL
    assert card["seq_length"] == SEQ_LENGTH
    assert card["horizon"] == HORIZON
    assert card["opset"] == 18
    assert card["feature_cols"] == FEATURE_COLS
    assert card["features_hash"] == features_hash(FEATURE_COLS)


def test_parity_case_contract(exported_bundle: Path):
    case = json.loads((exported_bundle / "parity_case.json").read_text())
    assert set(case) == {"raw_window", "expected_logit", "atol"}
    assert len(case["raw_window"]) == SEQ_LENGTH
    assert len(case["raw_window"][0]) == N_FEATURES
    assert isinstance(case["expected_logit"], float)


def test_failed_parity_leaves_no_partial_bundle(fresh_inputs, monkeypatch):
    monkeypatch.setattr(
        export_mod,
        "verify_parity",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("enforced failure")),
    )
    with pytest.raises(AssertionError):
        _run_export(fresh_inputs)

    assert not (fresh_inputs["bundles_dir"] / SYMBOL).exists()
    assert _staging_leftovers(fresh_inputs["bundles_dir"]) == []


def test_failed_parity_preserves_existing_bundle(fresh_inputs, monkeypatch):
    bundle_dir = _run_export(fresh_inputs)
    before = sorted(os.listdir(bundle_dir))

    monkeypatch.setattr(
        export_mod,
        "verify_parity",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("enforced failure")),
    )
    with pytest.raises(AssertionError):
        _run_export(fresh_inputs)

    assert sorted(os.listdir(bundle_dir)) == before
    assert _staging_leftovers(fresh_inputs["bundles_dir"]) == []


def test_load_checkpoint_roundtrip(fresh_inputs):
    arch, state_dict = load_checkpoint(fresh_inputs["models_dir"] / f"{SYMBOL}_lstm.pt")
    assert isinstance(arch, LSTMArchConfig)
    assert arch.hidden_size == LSTMArchConfig().hidden_size
    assert "lstm.weight_ih_l0" in state_dict


def test_apply_scaler_matches_manual():
    bundle = ScalerBundle(
        feature_cols=["a", "b"],
        mean=np.array([1.0, 2.0], dtype=np.float32),
        scale=np.array([2.0, 4.0], dtype=np.float32),
    )
    out = apply_scaler(np.array([[3.0, 6.0]], dtype=np.float32), bundle)
    np.testing.assert_allclose(out, [[1.0, 1.0]], atol=1e-6)
    assert out.dtype == np.float32


def test_apply_scaler_shape_mismatch_raises():
    bundle = ScalerBundle(["a"], np.array([0.0], np.float32), np.array([1.0], np.float32))
    with pytest.raises(ValueError):
        apply_scaler(np.zeros((3, 2), np.float32), bundle)


def test_select_parity_window_too_short_raises():
    df = pd.DataFrame(np.zeros((5, 2)), columns=["a", "b"])
    with pytest.raises(ValueError):
        select_parity_window(df, feature_cols=["a", "b"], seq_length=16)


def test_features_hash_is_canonical_and_order_sensitive():
    cols = ["b", "a", "c"]
    expected = hashlib.sha256(
        json.dumps(cols, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert features_hash(cols) == expected
    assert features_hash(cols) != features_hash(["a", "b", "c"])
