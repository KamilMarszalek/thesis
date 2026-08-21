import argparse
import logging
from pathlib import Path

from research.features.technical import build_features

PROCESSED_DATA_DIR = Path("data/processed")
FEATURES_DATA_DIR = Path("data/features")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build technical and optional VP features.")
    parser.add_argument("--input", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output", type=Path, default=FEATURES_DATA_DIR)
    parser.add_argument("--volume-profile-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    args = parse_args()
    build_features(args.input, args.output, volume_profile_dir=args.volume_profile_dir)
