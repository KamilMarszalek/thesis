import argparse
import logging
from pathlib import Path

from research.data.constants import MAX_YEAR, MIN_YEAR
from research.data.schema import SYMBOLS
from research.features.volume_profile import (
    DEFAULT_BIN_BPS,
    DEFAULT_VALUE_AREA_FRACTION,
    DEFAULT_WINDOWS,
    build_profiles_for_archives,
)

RAW_AGG_TRADES_DIR = Path("data/raw/agg_trades")
INTERIM_DIR = Path("data/interim/agg_trades_hourly")
OUTPUT_DIR = Path("data/volume_profile")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build hourly rolling Volume Profiles.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_AGG_TRADES_DIR)
    parser.add_argument("--interim-dir", type=Path, default=INTERIM_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--symbols", nargs="*", default=SYMBOLS)
    parser.add_argument("--start-year", type=int, default=MIN_YEAR)
    parser.add_argument("--end-year", type=int, default=MAX_YEAR)
    parser.add_argument("--bin-bps", type=float, default=DEFAULT_BIN_BPS)
    parser.add_argument("--value-area", type=float, default=DEFAULT_VALUE_AREA_FRACTION)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Monthly ZIP archives processed concurrently (default: 2).",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore validated monthly histogram caches and rebuild them from ZIP files.",
    )
    return parser.parse_args()


def expected_archives(raw_dir: Path, symbol: str, start_year: int, end_year: int) -> list[Path]:
    paths = [
        raw_dir / f"{symbol}-aggTrades-{year}-{month:02d}.zip"
        for year in range(start_year, end_year + 1)
        for month in range(1, 13)
    ]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        preview = ", ".join(path.name for path in missing[:5])
        raise FileNotFoundError(
            f"Missing {len(missing)} aggTrades archive(s) for {symbol}: {preview}"
        )
    return paths


def main(args: argparse.Namespace) -> None:
    if args.start_year > args.end_year:
        raise ValueError("start-year must not exceed end-year")
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.chunksize <= 0:
        raise ValueError("chunksize must be positive")
    for symbol in args.symbols:
        archives = expected_archives(args.raw_dir, symbol, args.start_year, args.end_year)
        build_profiles_for_archives(
            archives,
            interim_dir=args.interim_dir,
            output_path=args.output_dir / f"{symbol}-1h.parquet",
            bin_bps=args.bin_bps,
            windows=DEFAULT_WINDOWS,
            value_area_fraction=args.value_area,
            chunksize=args.chunksize,
            workers=args.workers,
            force_rebuild=args.force_rebuild,
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    main(parse_args())
