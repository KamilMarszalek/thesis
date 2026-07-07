import logging
from pathlib import Path

from research.features.labels import build_labels
from research.scripts.constants import HORIZON

FEATURES_DATA_DIR = Path("data/features")
LABELED_DATA_DIR = Path("data/labeled")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s %(message)s",
    )
    build_labels(FEATURES_DATA_DIR, LABELED_DATA_DIR, horizon=HORIZON, threshold=0.0)
