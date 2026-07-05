import logging
from pathlib import Path

from research.features.technical import build_features

PROCESSED_DATA_DIR = Path("data/processed")
FEATURES_DATA_DIR = Path("data/features")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    build_features(PROCESSED_DATA_DIR, FEATURES_DATA_DIR)
