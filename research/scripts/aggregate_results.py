"""Flatten the engine's per-run JSON into one tidy table for the evaluation chapter.

Pure reshaping. Every number here was computed by engine/src/metrics.rs; nothing is derived,
recomputed or corrected on the way through.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

METRIC_NAMES = (
    "total_return",
    "cagr",
    "annualized_volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "win_rate",
    "profit_factor",
    "turnover",
    "n_trades",
    "avg_holding_bars",
    "exposure",
    "n_bars",
    "sharpe_in_market",
)

IDENTITY_COLUMNS = ["window_id", "symbol", "split", "variant", "strategy", "p_lo", "p_hi"]

# decisions.md 1b: the headline result. Anything else on a test span came from a validation
# sweep, and the table has to say so or the two variants become indistinguishable.
FROZEN_THRESHOLDS = (0.45, 0.55)

# decisions.md, "Filtr istotności": below this floor a run is recorded but not representative.
# The rule applies to every row the table emits, not only the swept grid points the engine
# already flags - a plain backtest or a val-span baseline can just as easily trade too little.
MIN_TRADES = 10
MIN_EXPOSURE = 0.05


def _is_admissible(row: dict) -> bool:
    return row["n_trades"] >= MIN_TRADES and row["exposure"] >= MIN_EXPOSURE


def _common(report: dict, path: Path, split: str) -> dict:
    config = report["config"]
    return {
        "window_id": path.parent.parent.name,
        "symbol": report["symbol"],
        "split": split,
        "commission_bps": config["commission_bps"],
        "slippage_bps": config["slippage_bps"],
        "test_start": config["test_start"],
        "test_end": config.get("test_end"),
        "features_hash": config["features_hash"],
        "n_time_gaps": report["n_time_gaps"],
    }


def flatten_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    thresholds = (report["config"]["p_lo"], report["config"]["p_hi"])
    row = _common(report, path, split="test")
    row["strategy"] = report["strategy"]
    row["p_lo"], row["p_hi"] = thresholds
    row["variant"] = (
        "frozen"
        if not report["strategy"].startswith("lstm_") or thresholds == FROZEN_THRESHOLDS
        else "val_selected"
    )
    row.update({name: report["metrics"][name] for name in METRIC_NAMES})
    row["admissible"] = _is_admissible(row)
    return row


def flatten_sweep(path: Path) -> list[dict]:
    report = json.loads(path.read_text(encoding="utf-8"))
    # The sweep only ever runs on the validation span - see decisions.md, "Wybór progów".
    common = _common(report, path, split="val")
    rows = []
    for baseline in report["baselines"]:
        row = dict(common)
        row["strategy"] = baseline["strategy"]
        # A baseline has no swept thresholds - it is not a grid point, and it is not the frozen
        # LSTM configuration either, so it gets no p_lo/p_hi of its own.
        row["p_lo"] = None
        row["p_hi"] = None
        row["variant"] = "frozen"
        row.update({name: baseline["metrics"][name] for name in METRIC_NAMES})
        row["admissible"] = _is_admissible(row)
        rows.append(row)
    for point in report["grid"]:
        row = dict(common)
        row["strategy"] = f"lstm_{point['p_lo']}_{point['p_hi']}"
        row["p_lo"] = point["p_lo"]
        row["p_hi"] = point["p_hi"]
        row["variant"] = "sweep"
        row["admissible"] = point["admissible"]
        row.update({name: point["metrics"][name] for name in METRIC_NAMES})
        rows.append(row)
    return rows


def build_table(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for path in sorted(root.glob("backtests/*/*/*.json")):
        if path.name == "sweep.json":
            rows.extend(flatten_sweep(path))
        else:
            rows.append(flatten_report(path))
    if not rows:
        raise ValueError(f"No reports under {root / 'backtests'}")
    return pd.DataFrame(rows).sort_values(IDENTITY_COLUMNS, kind="stable").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("artifacts/walkforward"))
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    table = build_table(args.root)
    out = args.out or args.root / "results.csv"
    table.to_csv(out, index=False)
    print(f"{len(table)} rows -> {out}")
