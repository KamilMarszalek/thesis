import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from research.models.lstm_config import LSTMArchConfig
from research.models.lstm_model import LSTMModel


@dataclass(frozen=True)
class ScalerBundle:
    feature_cols: list[str]
    mean: np.ndarray
    scale: np.ndarray


def load_checkpoint(path: Path) -> tuple[LSTMArchConfig, dict[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu")
    for key in ("arch_config", "state_dict"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint {path} is missing required key '{key}'")
    arch = LSTMArchConfig(**checkpoint["arch_config"])
    state_dict = checkpoint["state_dict"]
    return arch, state_dict


def load_scaler_bundle(path: Path) -> ScalerBundle:
    bundle = joblib.load(path)
    feature_cols = bundle["feature_cols"]
    mean = bundle["scaler"].mean_.astype(np.float32)
    scale = bundle["scaler"].scale_.astype(np.float32)
    if not np.all(np.isfinite(mean)):
        raise ValueError(f"Scaler mean contains non-finite values: {mean}")
    if not np.all(np.isfinite(scale)) or np.any(scale == 0.0):
        raise ValueError(f"Scaler scale contains zero or non-finite values: {scale}")
    return ScalerBundle(feature_cols=feature_cols, mean=mean, scale=scale)


def reconstruct_model(
    arch: LSTMArchConfig,
    input_size: int,
    state_dict: dict[str, torch.Tensor],
) -> LSTMModel:
    model = LSTMModel(
        input_size=input_size,
        hidden_size=arch.hidden_size,
        num_layers=arch.num_layers,
        dropout=arch.dropout,
        output_size=arch.output_size,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def select_parity_window(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_length: int,
) -> np.ndarray:
    if len(df) < seq_length:
        raise ValueError(f"Not enough rows for parity window: {len(df)} < {seq_length}")
    window = df[feature_cols].iloc[-seq_length:].to_numpy(dtype=np.float32)
    return window


def apply_scaler(raw: np.ndarray, bundle: ScalerBundle) -> np.ndarray:
    if raw.ndim != 2:
        raise ValueError(f"Raw features must be 2-D, got shape {raw.shape}")
    if raw.shape[1] != len(bundle.feature_cols):
        raise ValueError(
            f"Raw features shape {raw.shape} doesn't match scaler bundle {len(bundle.feature_cols)}"
        )
    scaled = (raw - bundle.mean) / bundle.scale
    return scaled.astype(np.float32)


def model_input_batch(scaled_window: np.ndarray) -> np.ndarray:
    """Pack oldest-to-newest rows into the canonical batch-first LSTM input."""
    return scaled_window[np.newaxis, :, :]


def export_onnx(
    model: LSTMModel,
    n_features: int,
    seq_length: int,
    out_path: Path,
    opset: int = 18,
) -> None:
    model.eval()
    dummy_input = torch.randn(1, seq_length, n_features, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        out_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        dynamo=True,
        external_data=False,
    )


def verify_parity(
    model: LSTMModel,
    onnx_path: Path,
    scaled_window: np.ndarray,
    atol: float = 1e-4,
) -> float:
    model.eval()
    with torch.no_grad():
        torch_input = torch.from_numpy(scaled_window).unsqueeze(0)
        torch_logit = model(torch_input).item()

    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {"input": model_input_batch(scaled_window)}
    ort_outs = ort_session.run(None, ort_inputs)
    ort_logit = float(ort_outs[0][0])

    if not np.isclose(torch_logit, ort_logit, atol=atol):
        raise AssertionError(
            f"Parity check failed: torch={torch_logit:.6f} vs onnx={ort_logit:.6f} (atol={atol})"
        )
    return ort_logit


def features_hash(feature_cols: list[str]) -> str:
    canonical = json.dumps(feature_cols, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_scaler_json(bundle: ScalerBundle, out_path: Path) -> None:
    data = {
        "feature_cols": bundle.feature_cols,
        "mean": bundle.mean.tolist(),
        "scale": bundle.scale.tolist(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=True)


def write_model_card(
    out_path: Path,
    *,
    symbol: str,
    seq_length: int,
    horizon: int,
    arch: LSTMArchConfig,
    feature_cols: list[str],
    opset: int,
) -> None:
    data = {
        "symbol": symbol,
        "seq_length": seq_length,
        "horizon": horizon,
        "arch": {
            "hidden_size": arch.hidden_size,
            "num_layers": arch.num_layers,
            "dropout": arch.dropout,
            "output_size": arch.output_size,
        },
        "feature_cols": feature_cols,
        "features_hash": features_hash(feature_cols),
        "opset": opset,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=True)


def write_parity_case(
    raw_window: np.ndarray,
    expected_logit: float,
    out_path: Path,
    atol: float = 1e-4,
) -> None:
    data = {
        "raw_window": raw_window.tolist(),
        "expected_logit": expected_logit,
        "atol": atol,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=True)


def export_symbol(
    symbol: str,
    df: pd.DataFrame,
    *,
    models_dir: Path,
    scalers_dir: Path,
    bundles_dir: Path,
    seq_length: int,
    horizon: int,
    opset: int = 18,
    atol: float = 1e-4,
) -> Path:
    model_path = models_dir / f"{symbol}_lstm.pt"
    scaler_path = scalers_dir / f"{symbol}_scaler.joblib"
    arch, state_dict = load_checkpoint(model_path)
    bundle = load_scaler_bundle(scaler_path)

    model = reconstruct_model(arch, input_size=len(bundle.feature_cols), state_dict=state_dict)

    raw_window = select_parity_window(df, feature_cols=bundle.feature_cols, seq_length=seq_length)
    scaled_window = apply_scaler(raw_window, bundle)

    bundle_dir = bundles_dir / symbol
    bundles_dir.mkdir(parents=True, exist_ok=True)

    staging_dir = Path(tempfile.mkdtemp(dir=bundles_dir, prefix=f".{symbol}_staging_"))
    try:
        onnx_path = staging_dir / "model.onnx"
        export_onnx(
            model,
            n_features=len(bundle.feature_cols),
            seq_length=seq_length,
            out_path=onnx_path,
            opset=opset,
        )

        expected_logit = verify_parity(
            model, onnx_path=onnx_path, scaled_window=scaled_window, atol=atol
        )

        write_scaler_json(bundle, out_path=staging_dir / "scaler.json")
        write_model_card(
            out_path=staging_dir / "model_card.json",
            symbol=symbol,
            seq_length=seq_length,
            horizon=horizon,
            arch=arch,
            feature_cols=bundle.feature_cols,
            opset=opset,
        )
        write_parity_case(
            raw_window,
            expected_logit=expected_logit,
            out_path=staging_dir / "parity_case.json",
            atol=atol,
        )
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        os.replace(staging_dir, bundle_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return bundle_dir
