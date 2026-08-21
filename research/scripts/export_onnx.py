import argparse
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained models as ONNX bundles.")
    parser.add_argument("--labeled-dir", type=Path, default=LABELED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--scalers-dir", type=Path, default=SCALERS_DIR)
    parser.add_argument("--bundles-dir", type=Path, default=BUNDLES_DIR)
    parser.add_argument("--symbols", nargs="*", default=None)
    return parser.parse_args()


def main(args: argparse.Namespace) -> int:
    dataframes = load_dataframes(args.labeled_dir)
    if args.symbols is not None:
        dataframes = {name: df for name, df in dataframes.items() if name in args.symbols}
    if not dataframes:
        raise ValueError(f"No labeled Parquet files found in {args.labeled_dir}")

    failures: dict[str, Exception] = {}
    for symbol, df in dataframes.items():
        try:
            bundle_dir = export_symbol(
                symbol,
                df,
                models_dir=args.models_dir,
                scalers_dir=args.scalers_dir,
                bundles_dir=args.bundles_dir,
                seq_length=SEQUENCE_LENGTH,
                horizon=HORIZON,
            )
            logging.info("Exported %s -> %s", symbol, bundle_dir)
        except Exception as exc:
            logging.exception("Export failed for %s", symbol)
            failures[symbol] = exc

    if failures:
        logging.error("Export finished with %d failure(s): %s", len(failures), list(failures))
        return 1

    logging.info("All %d symbol(s) exported successfully", len(dataframes))
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    sys.exit(main(parse_args()))
