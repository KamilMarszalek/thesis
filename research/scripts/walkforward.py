"""Run the frozen walk-forward schedule: one model per window, scored by the Rust engine.

The orchestration lives here because retraining is Python. Nothing numeric happens in this
file - every metric comes from the engine, every window boundary from research.analysis.windows.
"""

import argparse
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from research.analysis.windows import EMBARGO_BARS, Window, generate_windows, require_enough_bars
from research.models.constants import SEQUENCE_LENGTH

LABELED_DATA_DIR = Path("data/labeled")
WALKFORWARD_DIR = Path("artifacts/walkforward")
ENGINE_DIR = Path("engine")

# Frozen by decisions.md 1b: the headline result uses thresholds chosen before any test data
# was seen. The sweep explores alternatives on the validation span only.
P_HI = "0.55"
P_LO = "0.45"
P_HI_GRID = "0.50,0.55,0.60,0.65,0.70"
P_LO_GRID = "0.30,0.35,0.40,0.45,0.50"

REPORT_NAMES = (
    "buy_and_hold.json",
    f"lstm_{P_LO}_{P_HI}.json",
    "rsi_30_70.json",
    "sma_crossover_24_168.json",
    "sweep.json",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WalkforwardPaths:
    root: Path = WALKFORWARD_DIR

    def models(self, window_id: str) -> Path:
        return self.root / "models" / window_id

    def scalers(self, window_id: str) -> Path:
        return self.root / "scalers" / window_id

    def bundles(self, window_id: str) -> Path:
        return self.root / "bundles" / window_id

    def backtests(self, window_id: str) -> Path:
        return self.root / "backtests" / window_id


def _date(timestamp: pd.Timestamp) -> str:
    return f"{timestamp:%Y-%m-%d}"


def plan_commands(
    window: Window,
    symbol: str,
    paths: WalkforwardPaths,
    labeled_dir: Path,
) -> list[list[str]]:
    """Every process this window needs, in order. Pure - it runs nothing."""
    data_path = labeled_dir / f"{symbol}.parquet"
    bundle_dir = paths.bundles(window.window_id) / symbol
    out_dir = paths.backtests(window.window_id)

    train = [
        sys.executable,
        "research/scripts/train_lstm.py",
        "--labeled-dir",
        str(labeled_dir),
        "--models-dir",
        str(paths.models(window.window_id)),
        "--scalers-dir",
        str(paths.scalers(window.window_id)),
        "--train-start",
        _date(window.train_start),
        "--val-start",
        _date(window.val_start),
        "--test-start",
        _date(window.test_start),
        "--embargo-bars",
        str(EMBARGO_BARS),
        "--symbols",
        symbol,
    ]
    export = [
        sys.executable,
        "research/scripts/export_onnx.py",
        "--labeled-dir",
        str(labeled_dir),
        "--models-dir",
        str(paths.models(window.window_id)),
        "--scalers-dir",
        str(paths.scalers(window.window_id)),
        "--bundles-dir",
        str(paths.bundles(window.window_id)),
        "--symbols",
        symbol,
    ]
    backtest = [
        "cargo",
        "run",
        "--release",
        "--locked",
        "--quiet",
        "--manifest-path",
        str(ENGINE_DIR / "Cargo.toml"),
        "--",
        "backtest",
        "--bundle",
        str(bundle_dir),
        "--data",
        str(data_path),
        "--out",
        str(out_dir),
        "--test-start",
        _date(window.test_start),
        "--test-end",
        _date(window.test_end),
        "--p-hi",
        P_HI,
        "--p-lo",
        P_LO,
    ]
    # The sweep runs on the validation span. Reading a threshold off the test split is exactly
    # the selection bias this phase exists to avoid, so the command cannot even point at it.
    sweep = [
        "cargo",
        "run",
        "--release",
        "--locked",
        "--quiet",
        "--manifest-path",
        str(ENGINE_DIR / "Cargo.toml"),
        "--",
        "sweep",
        "--bundle",
        str(bundle_dir),
        "--data",
        str(data_path),
        "--out",
        str(out_dir),
        "--test-start",
        _date(window.val_start),
        "--test-end",
        _date(window.val_end),
        "--p-hi-grid",
        P_HI_GRID,
        "--p-lo-grid",
        P_LO_GRID,
    ]
    return [train, export, backtest, sweep]


def is_complete(window: Window, symbol: str, paths: WalkforwardPaths) -> bool:
    reports = paths.backtests(window.window_id) / symbol
    return all((reports / name).is_file() for name in REPORT_NAMES)


def run_window(
    window: Window,
    symbol: str,
    paths: WalkforwardPaths,
    labeled_dir: Path,
    force: bool,
) -> None:
    if not force and is_complete(window, symbol, paths):
        logger.info("%s %s: already complete, skipping", window.window_id, symbol)
        return
    for command in plan_commands(window, symbol, paths, labeled_dir):
        logger.info("%s %s: %s", window.window_id, symbol, " ".join(command))
        subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labeled-dir", type=Path, default=LABELED_DATA_DIR)
    parser.add_argument("--out", type=Path, default=WALKFORWARD_DIR)
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--from-window", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main(args: argparse.Namespace) -> int:
    paths = WalkforwardPaths(root=args.out)
    symbols = args.symbols or sorted(path.stem for path in args.labeled_dir.glob("*.parquet"))
    if not symbols:
        raise ValueError(f"No labeled Parquet files found in {args.labeled_dir}")

    for symbol in symbols:
        index = pd.read_parquet(args.labeled_dir / f"{symbol}.parquet", columns=["close"]).index
        windows = generate_windows(index.min(), index.max())
        logger.info("%s: %d windows", symbol, len(windows))
        for window in windows:
            if window.index < args.from_window:
                continue
            require_enough_bars(window, index, SEQUENCE_LENGTH)
            run_window(window, symbol, paths, args.labeled_dir, args.force)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    sys.exit(main(parse_args()))
