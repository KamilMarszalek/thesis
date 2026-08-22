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

DESCRIPTION = "Flatten the engine's per-run JSON reports into one tidy table."
IDENTITY_COLUMNS = ["window_id", "symbol", "split", "variant", "strategy", "p_lo", "p_hi"]

FROZEN_THRESHOLDS = (0.45, 0.55)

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
    common = _common(report, path, split="val")
    rows = []
    for baseline in report["baselines"]:
        row = dict(common)
        row["strategy"] = baseline["strategy"]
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


def build_table(root: Path, feature_set: str | None = None) -> pd.DataFrame:
    rows: list[dict] = []
    for path in sorted(root.glob("backtests/*/*/*.json")):
        if path.name == "sweep.json":
            rows.extend(flatten_sweep(path))
        else:
            rows.append(flatten_report(path))
    if not rows:
        raise ValueError(f"No reports under {root / 'backtests'}")
    table = pd.DataFrame(rows)
    if feature_set is not None:
        table.insert(0, "feature_set", feature_set)
    return table.sort_values(IDENTITY_COLUMNS, kind="stable").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--root", type=Path, default=Path("artifacts/walkforward"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--feature-set", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    table = build_table(args.root, feature_set=args.feature_set)
    out = args.out or args.root / "results.csv"
    table.to_csv(out, index=False)
    print(f"{len(table)} rows -> {out}")
