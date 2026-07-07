import logging
import sys
from pathlib import Path

from research.data.utils import load_dataframes
from research.models.constants import SEQUENCE_LENGTH
from research.scripts.constants import HORIZON
from research.serving.export import export_symbol

MODELS_DIR = Path("artifacts/models")
SCALERS_DIR = Path("artifacts/scalers")
BUNDLES_DIR = Path("artifacts/bundles")
LABELED_DATA_DIR = Path("data/labeled")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )

    dataframes = load_dataframes(LABELED_DATA_DIR)
    if not dataframes:
        raise ValueError(f"No labeled Parquet files found in {LABELED_DATA_DIR}")

    failures: dict[str, Exception] = {}
    for symbol, df in dataframes.items():
        try:
            bundle_dir = export_symbol(
                symbol,
                df,
                models_dir=MODELS_DIR,
                scalers_dir=SCALERS_DIR,
                bundles_dir=BUNDLES_DIR,
                seq_length=SEQUENCE_LENGTH,
                horizon=HORIZON,
            )
            logging.info("Exported %s -> %s", symbol, bundle_dir)
        except Exception as exc:
            logging.exception("Export failed for %s", symbol)
            failures[symbol] = exc

    if failures:
        logging.error("Export finished with %d failure(s): %s", len(failures), list(failures))
        sys.exit(1)

    logging.info("All %d symbol(s) exported successfully", len(dataframes))
