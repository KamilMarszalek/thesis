import argparse
import logging

from research.data.downloader import RAW_DATA_DIR, fetch_klines
from research.data.schema import Timeframe

DESCRIPTION = "Download monthly kline archives from Binance Vision."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--timeframe",
        default=Timeframe.H1.value,
        choices=[t.value for t in Timeframe],
        help="Candle interval to download (default: 1h).",
    )
    parser.add_argument("--raw-dir", type=str, default=str(RAW_DATA_DIR))
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    from pathlib import Path

    args = parse_args()
    fetch_klines(raw_dir=Path(args.raw_dir), timeframe=Timeframe(args.timeframe))
