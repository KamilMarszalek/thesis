"""Run from the repository root with python -m train."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train.archives import download
from train.dataset import Dataset, prepare
from train.recipe import verify

RAW = Path("data/raw/train")
DATASET = Path("data/processed/train.npz")


def save(data: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        np.savez(
            file,
            values=data.values,
            windows=data.windows,
            targets=data.targets,
            bounds=data.bounds,
            timestamps=pd.DatetimeIndex(data.rows.timestamp).as_unit("ns").asi8,
            symbols=data.rows.symbol.to_numpy(dtype=str),
        )


def load(path: Path) -> Dataset:
    with np.load(path, allow_pickle=False) as archive:
        rows = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(archive["timestamps"], unit="ns", utc=True),
                "symbol": archive["symbols"],
            }
        )
        return Dataset(
            archive["values"], archive["windows"], archive["targets"], rows, archive["bounds"]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the deployed pre-2026 TCN fit")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Fetch missing Binance Vision archives")
    fetch.add_argument("--raw", type=Path, default=RAW)
    build = commands.add_parser("prepare", help="Rebuild and verify training data")
    build.add_argument("--raw", type=Path, default=RAW)
    build.add_argument("--daily", type=Path)
    build.add_argument("--hourly", type=Path)
    build.add_argument("--metrics", type=Path, nargs="+")
    build.add_argument("--dataset", type=Path, default=DATASET)
    train = commands.add_parser("fit", help="Verify data and train a new package from scratch")
    train.add_argument("output", type=Path)
    train.add_argument("--dataset", type=Path, default=DATASET)
    train.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    for command in (fetch, build, train):
        command.add_argument(
            "--allow-changed-metrics",
            action="store_true",
            help="Accept re-published Binance metrics and train a different model",
        )
    args = parser.parse_args()
    if args.command == "download":
        download(args.raw, args.allow_changed_metrics)
    elif args.command == "prepare":
        if args.dataset.exists():
            parser.error("Choose a new --dataset path")
        data = prepare(
            args.daily or args.raw / "spot_1d",
            args.hourly or args.raw / "spot_1h",
            args.metrics or [args.raw / "metrics"],
            args.allow_changed_metrics,
        )
        print(verify(data, args.allow_changed_metrics))
        save(data, args.dataset)
    else:
        from train.fit import fit

        fit(load(args.dataset), args.output, args.device, args.allow_changed_metrics)


if __name__ == "__main__":
    main()
