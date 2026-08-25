import argparse
import csv
import logging
from pathlib import Path

import pandas as pd

from research.analysis.windows import EMBARGO_BARS, Window, generate_windows
from research.data.utils import load_dataframes
from research.models.dataset import LABELED_DATA_DIR, create_tabular_split
from research.training.trees import MODEL_NAMES, base_rate_entropy, build_model, fit_and_score

DESCRIPTION = "Score tree models on the walk-forward windows, as an architecture-free diagnostic."

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "symbol",
    "window_id",
    "model",
    "val_loss",
    "base_rate",
    "entropy",
    "margin",
    "accuracy",
    "trivial_accuracy",
    "precision",
    "recall",
    "f1",
    "n_train",
    "n_val",
]


def evaluate_window(
    df: pd.DataFrame,
    window: Window,
    model_name: str,
    seed: int,
    embargo_bars: int,
) -> dict:
    split = create_tabular_split(
        df,
        val_start=window.val_start.isoformat(),
        test_start=window.test_start.isoformat(),
        embargo_bars=embargo_bars,
        train_start=window.train_start.isoformat(),
    )
    metrics = fit_and_score(build_model(model_name, seed), split)
    entropy = base_rate_entropy(metrics.target_positive_rate)
    return {
        "symbol": None,
        "window_id": window.window_id,
        "model": model_name,
        "val_loss": metrics.loss,
        "base_rate": metrics.target_positive_rate,
        "entropy": entropy,
        "margin": None if entropy is None else entropy - metrics.loss,
        "accuracy": metrics.accuracy,
        "trivial_accuracy": max(metrics.target_positive_rate, 1 - metrics.target_positive_rate),
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "n_train": len(split.train_y),
        "n_val": len(split.val_y),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--labeled-dir", type=Path, default=LABELED_DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("artifacts/trees/results.csv"))
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embargo-bars", type=int, default=EMBARGO_BARS)
    return parser.parse_args()


def main(args: argparse.Namespace) -> int:
    dataframes = load_dataframes(args.labeled_dir)
    if args.symbols:
        dataframes = {name: df for name, df in dataframes.items() if name in args.symbols}
    if not dataframes:
        raise ValueError(f"No labeled Parquet files found in {args.labeled_dir}")

    rows = []
    for symbol, df in sorted(dataframes.items()):
        for window in generate_windows(df.index.min(), df.index.max()):
            for model_name in args.models:
                row = evaluate_window(df, window, model_name, args.seed, args.embargo_bars)
                row["symbol"] = symbol
                rows.append(row)
                logger.info(
                    "%s %s %s: val_loss %.4f  base_rate %.4f  margin %s",
                    symbol,
                    window.window_id,
                    model_name,
                    row["val_loss"],
                    row["base_rate"],
                    "n/a" if row["margin"] is None else f"{row['margin']:+.5f}",
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("%d rows -> %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    raise SystemExit(main(parse_args()))
