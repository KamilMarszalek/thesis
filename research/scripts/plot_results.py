"""Five figures for the evaluation chapter. Reads results.csv and the engine's equity curves."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from research.analysis.regimes import (  # noqa: E402
    label_regimes,
    read_equity_curve,
    regime_edge,
)

BENCHMARK = "buy_and_hold"
LSTM = "lstm_0.45_0.55"
STRATEGIES = [LSTM, BENCHMARK, "sma_crossover_24_168", "rsi_30_70"]


def equity_curves(root: Path, out: Path) -> None:
    windows = sorted({path.parent.parent.name for path in root.glob("backtests/*/*/*.csv")})
    symbols = sorted({path.parent.name for path in root.glob("backtests/*/*/*.csv")})
    fig, axes = plt.subplots(
        len(windows), len(symbols), figsize=(11, 2.6 * len(windows)), squeeze=False
    )
    for row, window in enumerate(windows):
        for column, symbol in enumerate(symbols):
            axis = axes[row][column]
            for strategy in STRATEGIES:
                path = root / "backtests" / window / symbol / f"{strategy}_equity.csv"
                if path.is_file():
                    curve = read_equity_curve(path)
                    axis.plot(curve.index, curve["equity"], linewidth=1.0, label=strategy)
            axis.set_title(f"{window}  {symbol}", fontsize=8)
            axis.tick_params(labelsize=6)
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "equity_curves.png", dpi=150)
    plt.close(fig)


def drawdowns(root: Path, out: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 4))
    for path in sorted(root.glob(f"backtests/*/*/{LSTM}_equity.csv")):
        curve = read_equity_curve(path)
        peak = curve["equity"].cummax()
        axis.plot(curve.index, curve["equity"] / peak - 1.0, linewidth=0.8)
    axis.set_ylabel("drawdown")
    fig.tight_layout()
    fig.savefig(out / "drawdowns.png", dpi=150)
    plt.close(fig)


def distribution(table: pd.DataFrame, out: Path) -> None:
    # The headline figure shows the frozen configuration only. Val-selected runs are a separate
    # result and mixing them into one box plot would blur which is which.
    test = table[(table["split"] == "test") & (table["variant"] == "frozen")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ["total_return", "sharpe"], strict=True):
        groups = [test[test["strategy"] == strategy][metric].dropna() for strategy in STRATEGIES]
        axis.boxplot(groups, tick_labels=STRATEGIES)
        axis.axhline(0.0, color="grey", linewidth=0.6)
        axis.set_title(f"{metric} across windows", fontsize=9)
        axis.tick_params(axis="x", labelrotation=30, labelsize=6)
    fig.tight_layout()
    fig.savefig(out / "distribution.png", dpi=150)
    plt.close(fig)


def sweep_surface(table: pd.DataFrame, out: Path) -> None:
    swept = table[table["split"] == "val"]
    symbols = sorted(swept["symbol"].unique())
    fig, axes = plt.subplots(1, len(symbols), figsize=(5 * len(symbols), 4), squeeze=False)
    for axis, symbol in zip(axes[0], symbols, strict=True):
        subset = swept[swept["symbol"] == symbol]
        surface = subset.pivot_table(
            index="p_lo", columns="p_hi", values="total_return", aggfunc="median"
        )
        rejected = subset.pivot_table(
            index="p_lo", columns="p_hi", values="admissible", aggfunc="min"
        )
        image = axis.imshow(surface.to_numpy(), origin="lower", aspect="auto")
        for row in range(surface.shape[0]):
            for column in range(surface.shape[1]):
                if rejected.to_numpy()[row][column] in (False, 0):
                    axis.text(column, row, "x", ha="center", va="center", fontsize=7)
        axis.set_xticks(range(len(surface.columns)), [f"{v:.2f}" for v in surface.columns])
        axis.set_yticks(range(len(surface.index)), [f"{v:.2f}" for v in surface.index])
        axis.set_title(f"{symbol}: median total_return on validation", fontsize=9)
        fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(out / "sweep_surface.png", dpi=150)
    plt.close(fig)


def regime_figure(root: Path, labeled_dir: Path, out: Path) -> None:
    rows = {}
    for path in sorted(root.glob(f"backtests/*/*/{LSTM}_equity.csv")):
        symbol = path.parent.name
        close = pd.read_parquet(labeled_dir / f"{symbol}.parquet", columns=["close"])["close"]
        labels = label_regimes(close)
        benchmark = read_equity_curve(path.with_name(f"{BENCHMARK}_equity.csv"))
        edge = regime_edge(read_equity_curve(path), benchmark, labels)
        for regime, value in edge["annualized_return"].items():
            rows.setdefault((symbol, regime), []).append(value)

    labels_ = [f"{symbol}\n{regime}" for symbol, regime in rows]
    values = [sum(v) / len(v) for v in rows.values()]
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.bar(labels_, values)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("LSTM - buy&hold, annualised")
    axis.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "regime_edge.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("artifacts/walkforward"))
    parser.add_argument("--labeled-dir", type=Path, default=Path("data/labeled"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/walkforward/figures"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.root / "results.csv")
    equity_curves(args.root, args.out)
    drawdowns(args.root, args.out)
    distribution(table, args.out)
    sweep_surface(table, args.out)
    regime_figure(args.root, args.labeled_dir, args.out)
    print(f"5 figures -> {args.out}")
