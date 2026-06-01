import logging
from pathlib import Path

from thesis.data.validation import validate_processed_file

PROCESSED_DATA_DIR = Path("data/processed")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )

    for path in sorted(PROCESSED_DATA_DIR.glob("*.parquet")):
        validate_processed_file(path)
        logging.info("Validated: %s", path)
