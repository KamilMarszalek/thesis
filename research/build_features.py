import argparse
import logging
from pathlib import Path

from research.features.technical import (
    FROZEN_RETURN_WINDOWS_MINUTES,
    RETURN_WINDOWS_MINUTES,
    build_features,
)

PROCESSED_DATA_DIR = Path("data/processed")
FEATURES_DATA_DIR = Path("data/features")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build technical and optional VP features.")
    parser.add_argument("--input", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output", type=Path, default=FEATURES_DATA_DIR)
    parser.add_argument("--volume-profile-dir", type=Path, default=None)
    parser.add_argument("--order-flow-dir", type=Path, default=None)
    parser.add_argument(
        "--sub-hourly",
        action="store_true",
        help="Add 5/15/30-minute return features. Only meaningful below hourly candles.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    args = parse_args()
    build_features(
        args.input,
        args.output,
        volume_profile_dir=args.volume_profile_dir,
        order_flow_dir=args.order_flow_dir,
        return_windows_minutes=(
            RETURN_WINDOWS_MINUTES if args.sub_hourly else FROZEN_RETURN_WINDOWS_MINUTES
        ),
    )
