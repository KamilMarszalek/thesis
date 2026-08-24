import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from research.analysis.windows import generate_windows
from research.scripts.walkforward import ENGINE_DIR, LABELED_DATA_DIR, WalkforwardPaths

DESCRIPTION = "Pick thresholds on a validation sweep and score them on the test span."
logger = logging.getLogger(__name__)
FROZEN_LSTM_STEM = "lstm_0.45_0.55"


def select_threshold(sweep_path: Path, objective: str = "sharpe") -> tuple[float, float]:
    report = json.loads(sweep_path.read_text(encoding="utf-8"))
    candidates = [
        point
        for point in report["grid"]
        if point["admissible"] and point["metrics"][objective] is not None
    ]
    if not candidates:
        raise ValueError(f"{sweep_path}: no admissible grid point with a {objective}")
    best = max(candidates, key=lambda p: (p["metrics"][objective], -p["p_hi"], -p["p_lo"]))
    return best["p_lo"], best["p_hi"]


def remove_stale_selected_reports(report_dir: Path) -> None:
    if not report_dir.is_dir():
        return
    frozen_names = {f"{FROZEN_LSTM_STEM}.json", f"{FROZEN_LSTM_STEM}_equity.csv"}
    for path in report_dir.glob("lstm_*"):
        if path.is_file() and path.name not in frozen_names:
            path.unlink()


def selection_command(
    sweep_path: Path,
    window,
    symbol: str,
    paths: WalkforwardPaths,
    labeled_dir: Path,
) -> list[str]:
    p_lo, p_hi = select_threshold(sweep_path)
    return [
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
        str(paths.bundles(window.window_id) / symbol),
        "--data",
        str(labeled_dir / f"{symbol}.parquet"),
        "--out",
        str(paths.backtests(window.window_id)),
        "--test-start",
        f"{window.test_start:%Y-%m-%d}",
        "--test-end",
        f"{window.test_end:%Y-%m-%d}",
        "--p-hi",
        str(p_hi),
        "--p-lo",
        str(p_lo),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--labeled-dir", type=Path, default=LABELED_DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("artifacts/walkforward"))
    parser.add_argument("--symbols", nargs="*", default=None)
    return parser.parse_args()


def main(args: argparse.Namespace) -> int:
    paths = WalkforwardPaths(root=args.out)
    symbols = args.symbols or sorted(path.stem for path in args.labeled_dir.glob("*.parquet"))
    selected = 0
    without_admissible: list[str] = []
    for symbol in symbols:
        index = pd.read_parquet(args.labeled_dir / f"{symbol}.parquet", columns=["close"]).index
        for window in generate_windows(index.min(), index.max()):
            sweep_path = paths.backtests(window.window_id) / symbol / "sweep.json"
            if not sweep_path.is_file():
                logger.warning("%s %s: no sweep, skipping", window.window_id, symbol)
                continue
            remove_stale_selected_reports(paths.backtests(window.window_id) / symbol)
            try:
                command = selection_command(sweep_path, window, symbol, paths, args.labeled_dir)
            except ValueError as exc:
                without_admissible.append(f"{window.window_id}/{symbol}")
                logger.warning("%s %s: %s", window.window_id, symbol, exc)
                continue
            logger.info("%s %s: %s", window.window_id, symbol, " ".join(command))
            subprocess.run(command, check=True)
            selected += 1

    logger.info("Thresholds selected for %d window/symbol pair(s)", selected)
    if without_admissible:
        logger.warning(
            "No admissible configuration in %d of %d pair(s): %s",
            len(without_admissible),
            selected + len(without_admissible),
            ", ".join(without_admissible),
        )
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    sys.exit(main(parse_args()))
