import argparse
import logging
from pathlib import Path

from research.features.labels import TARGETS, build_labels
from research.scripts.constants import HORIZON

FEATURES_DATA_DIR = Path("data/features")
LABELED_DATA_DIR = Path("data/labeled")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build labels for a feature dataset.")
    parser.add_argument("--input", type=Path, default=FEATURES_DATA_DIR)
    parser.add_argument("--output", type=Path, default=LABELED_DATA_DIR)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--target", choices=TARGETS, default="direction")
    parser.add_argument(
        "--intraday-dir",
        type=Path,
        default=None,
        help="Finer-interval parquets used to estimate realized volatility.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Log return a bar must exceed to be labelled positive (0.01 = one percent).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    args = parse_args()
    build_labels(
        args.input,
        args.output,
        horizon=args.horizon,
        threshold=args.threshold,
        target=args.target,
        intraday_dir=args.intraday_dir,
    )
