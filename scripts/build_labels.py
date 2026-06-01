import logging
from pathlib import Path

from thesis.features.labels import build_labels

FEATURES_DATA_DIR = Path("data/features")
LABELED_DATA_DIR = Path("data/labeled")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    build_labels(FEATURES_DATA_DIR, LABELED_DATA_DIR, horizon=168, threshold=0.0)
