import argparse
import logging
from pathlib import Path

import pandas as pd

from research.data.agg_trades import iter_agg_trade_chunks, parse_archive_name
from research.data.schema import SYMBOLS
from research.features.order_flow import aggregate_five_minute_flow

DESCRIPTION = "Aggregate aggTrades into five-minute signed order flow."

logger = logging.getLogger(__name__)

RAW_AGG_TRADES_DIR = Path("data/raw/agg_trades")
INTERIM_DIR = Path("data/interim/order_flow")
OUTPUT_DIR = Path("data/order_flow")


def monthly_flow(archive_path: Path, chunksize: int) -> pd.DataFrame:
    parts = [
        aggregate_five_minute_flow(chunk)
        for chunk in iter_agg_trade_chunks(archive_path, chunksize=chunksize)
    ]
    if not parts:
        raise ValueError(f"No trades in {archive_path}")
    return pd.concat(parts).groupby(level=0).sum().sort_index()


def build_symbol(
    symbol: str,
    raw_dir: Path,
    interim_dir: Path,
    output_dir: Path,
    chunksize: int,
    force: bool,
) -> Path:
    archives = sorted(raw_dir.glob(f"{symbol}-aggTrades-*.zip"))
    if not archives:
        raise FileNotFoundError(f"No aggTrades archives for {symbol} in {raw_dir}")

    cache_dir = interim_dir / symbol
    cache_dir.mkdir(parents=True, exist_ok=True)
    months = []
    for archive in archives:
        _, year, month = parse_archive_name(archive)
        cached = cache_dir / f"{year}-{month:02d}.parquet"
        if cached.is_file() and not force:
            months.append(pd.read_parquet(cached))
            continue
        flow = monthly_flow(archive, chunksize)
        flow.to_parquet(cached)
        months.append(flow)
        logger.info("%s %d-%02d: %d five-minute buckets", symbol, year, month, len(flow))

    combined = pd.concat(months).groupby(level=0).sum().sort_index()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{symbol}-1h.parquet"
    combined.to_parquet(out_path)
    logger.info(
        "%s: %d buckets, %s - %s -> %s",
        symbol,
        len(combined),
        combined.index.min(),
        combined.index.max(),
        out_path,
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--raw-dir", type=Path, default=RAW_AGG_TRADES_DIR)
    parser.add_argument("--interim-dir", type=Path, default=INTERIM_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--symbols", nargs="*", default=SYMBOLS)
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main(args: argparse.Namespace) -> int:
    for symbol in args.symbols:
        build_symbol(
            symbol,
            args.raw_dir,
            args.interim_dir,
            args.output_dir,
            args.chunksize,
            args.force,
        )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    raise SystemExit(main(parse_args()))
