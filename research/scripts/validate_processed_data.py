import logging
from pathlib import Path

from research.data.validation import validate_processed_file

PROCESSED_DATA_DIR = Path("data/processed")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )

    paths = sorted(PROCESSED_DATA_DIR.glob("*.parquet"))
    if not paths:
        logging.warning("No processed Parquet files found in %s", PROCESSED_DATA_DIR)

    for path in paths:
        validate_processed_file(path)
        logging.info("Validated: %s", path)
