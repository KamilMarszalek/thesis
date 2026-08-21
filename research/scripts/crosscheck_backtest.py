"""Independently recompute the engine's buy&hold result and compare it to the Rust output.

This is the phase-2 counterpart of the ONNX parity check: buy&hold is the one strategy whose
signals need no reimplementation, so any disagreement isolates the *accounting* - cost timing,
the open-to-open return, the drawdown reference point, the annualisation. Both sides are
written independently and only agree if neither is quietly wrong.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BARS_PER_YEAR = 8760.0
STRATEGY = "buy_and_hold"


def buy_and_hold_curve(
    open_prices: np.ndarray,
    first_execution_index: int,
    initial_equity: float,
    per_side: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Equity and per-bar returns for holding from the first executed open to the last one."""
    first = first_execution_index
    last = len(open_prices) - 2
    if last < first:
        raise ValueError(f"No executable bar: first={first}, last priceable={last}")

    positions = np.ones(last - first + 1)
    market_returns = open_prices[first + 1 : last + 2] / open_prices[first : last + 1] - 1.0
    costs = np.zeros_like(positions)
    costs[0] = per_side  # entering from flat is the only position change buy&hold ever makes

    equity = initial_equity * np.cumprod((1.0 - costs) * (1.0 + positions * market_returns))
    previous = np.concatenate([[initial_equity], equity[:-1]])
    return equity, equity / previous - 1.0


def buy_and_hold_metrics(
    equity: np.ndarray,
    bar_returns: np.ndarray,
    initial_equity: float,
) -> dict[str, float | int | None]:
    n_bars = len(equity)
    growth = equity[-1] / initial_equity
    total_return = growth - 1.0
    cagr = growth ** (BARS_PER_YEAR / n_bars) - 1.0
    annualisation = math.sqrt(BARS_PER_YEAR)

    std = float(bar_returns.std(ddof=1))
    downside = math.sqrt(float(np.mean(np.minimum(bar_returns, 0.0) ** 2)))
    mean = float(bar_returns.mean())
    sharpe = None if std == 0.0 else mean / std * annualisation

    peak = np.maximum(np.maximum.accumulate(equity), initial_equity)
    max_drawdown = float(np.min(equity / peak - 1.0))

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": std * annualisation,
        "sharpe": sharpe,
        "sortino": None if downside == 0.0 else mean / downside * annualisation,
        "max_drawdown": max_drawdown,
        "calmar": None if max_drawdown == 0.0 else cagr / abs(max_drawdown),
        # The single position is still open when the data ends, so it is never charged an exit.
        "win_rate": 1.0 if total_return > 0.0 else 0.0,
        "profit_factor": None if total_return >= 0.0 else 0.0,
        "turnover": 1.0,
        "n_trades": 1,
        "avg_holding_bars": float(n_bars),
        "exposure": 1.0,
        "n_bars": n_bars,
        "sharpe_in_market": sharpe,
    }


def agrees(expected: float | int | None, actual: float | int | None, tolerance: float) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    return abs(float(expected) - float(actual)) <= tolerance


def _utc(boundary: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(boundary)
    return timestamp.tz_localize("UTC") if timestamp.tz is None else timestamp


def test_window(frame: pd.DataFrame, test_start: str, test_end: str | None) -> pd.DataFrame:
    """The same half-open window the engine backtested.

    Ignoring test_end would compare the engine's windowed run against a Python slice running
    to the end of the data - a mismatch that would look like an accounting bug in the engine.
    """
    frame = frame.sort_index()
    frame = frame.loc[frame.index >= _utc(test_start)]
    if test_end is not None:
        frame = frame.loc[frame.index < _utc(test_end)]
    return frame


test_window.__test__ = False


def read_equity_column(path: Path) -> np.ndarray:
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return np.array([float(row.split(",")[3]) for row in rows])


def crosscheck(report_path: Path, data_dir: Path, tolerance: float) -> list[str]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    config = report["config"]
    symbol = report["symbol"]

    data_path = data_dir / f"{symbol}.parquet"
    if not data_path.is_file():
        return [f"{symbol}: no labeled parquet at {data_path}"]

    split = test_window(pd.read_parquet(data_path), config["test_start"], config.get("test_end"))
    per_side = (config["commission_bps"] + config["slippage_bps"]) / 10_000.0
    equity, bar_returns = buy_and_hold_curve(
        split["open"].to_numpy(dtype=np.float64),
        config["first_execution_index"],
        config["initial_equity"],
        per_side,
    )
    expected = buy_and_hold_metrics(equity, bar_returns, config["initial_equity"])

    failures = [
        f"{symbol}.{name}: python {value!r} vs rust {report['metrics'][name]!r}"
        for name, value in expected.items()
        if not agrees(value, report["metrics"][name], tolerance)
    ]

    curve_path = report_path.with_name(f"{STRATEGY}_equity.csv")
    if curve_path.is_file():
        rust_equity = read_equity_column(curve_path)
        if len(rust_equity) != len(equity):
            failures.append(
                f"{symbol}: equity curve has {len(rust_equity)} rows, python computed {len(equity)}"
            )
        else:
            drift = float(np.max(np.abs(rust_equity / equity - 1.0)))
            if drift > tolerance:
                failures.append(f"{symbol}: equity curves drift by {drift:.3e} relative")
            print(f"{symbol}: {len(equity)} bars, max relative equity drift {drift:.3e}")

    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, default=Path("artifacts/backtests"))
    parser.add_argument("--data", type=Path, default=Path("data/labeled"))
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report_paths = sorted(args.reports.glob(f"*/{STRATEGY}.json"))
    if not report_paths:
        print(f"No {STRATEGY}.json under {args.reports} - run the engine backtest first")
        sys.exit(1)

    failures: list[str] = []
    for report_path in report_paths:
        failures.extend(crosscheck(report_path, args.data, args.tolerance))

    if failures:
        print(f"\n{len(failures)} disagreement(s) above {args.tolerance:g}:")
        for failure in failures:
            print(f"  {failure}")
        sys.exit(1)

    print(f"\nAll {len(report_paths)} symbol(s) agree within {args.tolerance:g}")
