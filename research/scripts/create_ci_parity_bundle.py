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
N_BARS = 400
START = "2024-01-01"
HORIZON = 24
FEATURE_COLS = [f"feat_{i}" for i in range(N_FEATURES)]


def build_labeled_frame() -> pd.DataFrame:
    """Build a frame shaped like data/labeled: prices, model features and label columns.

    The Rust backtest reads this through the same code path as the real data, and the exporter
    takes its parity window from the tail of this very frame - so the engine test that compares
    its own window against parity_case.json checks the same invariant as on real data.

    N_BARS must stay above the slowest baseline warm-up (SMA 168) plus a usable range,
    otherwise the shared execution window leaves no executable bar.
    """
    rng = np.random.default_rng(2)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=N_BARS)))
    open_ = np.concatenate([[100.0], close[:-1]])
    bars = np.arange(N_BARS)

    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            # Sweeps 10..90, so the RSI baseline crosses both thresholds several times.
            "rsi": 50.0 + 40.0 * np.sin(bars / 7.0),
            "future_return": np.zeros(N_BARS),
            "target": np.zeros(N_BARS, dtype="int8"),
        },
        index=pd.date_range(START, periods=N_BARS, freq="1h", tz="UTC", name="open_time"),
    )
    for column, values in zip(FEATURE_COLS, rng.normal(size=(N_FEATURES, N_BARS)), strict=True):
        frame[column] = values
    return frame


def create_ci_parity_bundle(root: Path) -> tuple[Path, Path]:
    models_dir = root / "models"
    scalers_dir = root / "scalers"
    bundles_dir = root / "bundles"
    data_dir = root / "data"
    for directory in (models_dir, scalers_dir, bundles_dir, data_dir):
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

    frame = build_labeled_frame()
    data_path = data_dir / f"{SYMBOL}.parquet"
    frame.to_parquet(data_path)

    bundle_dir = export_symbol(
        SYMBOL,
        frame,
        models_dir=models_dir,
        scalers_dir=scalers_dir,
        bundles_dir=bundles_dir,
        seq_length=SEQ_LENGTH,
        horizon=HORIZON,
    )
    return bundle_dir, data_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic bundle and labeled parquet for CI engine tests."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/ci"),
        help="Output root for generated models, scalers, bundles, and data.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    bundle_dir, data_path = create_ci_parity_bundle(args.root)
    print(bundle_dir)
    print(data_path)
