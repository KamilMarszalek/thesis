import argparse
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from research.models.lstm_config import LSTMArchConfig
from research.models.lstm_model import LSTMModel
from research.serving.export import export_symbol

SYMBOL = "BTCUSDT-1h"
SEQ_LENGTH = 16
N_FEATURES = 4
HORIZON = 24
FEATURE_COLS = [f"feat_{i}" for i in range(N_FEATURES)]


def create_ci_parity_bundle(root: Path) -> Path:
    models_dir = root / "models"
    scalers_dir = root / "scalers"
    bundles_dir = root / "bundles"
    for directory in (models_dir, scalers_dir, bundles_dir):
        directory.mkdir(parents=True, exist_ok=True)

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

    rng = np.random.default_rng(1)
    scaler = StandardScaler().fit(rng.normal(size=(200, N_FEATURES)))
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

    return export_symbol(
        SYMBOL,
        df,
        models_dir=models_dir,
        scalers_dir=scalers_dir,
        bundles_dir=bundles_dir,
        seq_length=SEQ_LENGTH,
        horizon=HORIZON,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic bundle for CI parity tests."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/ci"),
        help="Output root for generated models, scalers, and bundles.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    bundle_dir = create_ci_parity_bundle(args.root)
    print(bundle_dir)
