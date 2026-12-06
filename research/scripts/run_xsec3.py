"""XSEC-3 turnover-capped backtest. The predictive layer is reused, never refitted.

Two books are run under exactly the same cap, the same budget, the same prices, the same
funding and the same cost: one tracking the frozen Ridge desired portfolio, one tracking the
frozen reversal desired portfolio. Comparing a capped model against an uncapped anchor would
prove nothing, so the anchor is capped too.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.scripts.run_xsec2 import BTC, Market, executable, panels
from research.xsec import contract as xsec1_contract
from research.xsec.economics import EXIT_OFFSET_HOURS, build_weights
from research.xsec.tracking import (
    COST_ONE_WAY,
    HOURS_PER_YEAR,
    PRIMARY_ANNUAL_TURNOVER,
    TrackedBook,
    break_even_cost,
    desired_portfolio,
    hourly_budget,
    recost,
)

XSEC1 = Path("artifacts/xsec1")
OUT = Path("artifacts/xsec3")
END = pd.Timestamp(xsec1_contract.HOLDOUT_START, tz="UTC")
STRATEGIES = ("ridge", "B2_REVERSAL")


def window_books(stage, window, market, budget):
    saved = pd.read_parquet(XSEC1 / stage / f"w{window}.parquet")
    saved.index.name = "timestamp"
    live = executable(saved, market)
    if live is None or live.empty:
        return None
    grid = pd.date_range(
        live.index.min(),
        min(live.index.max() + pd.Timedelta(hours=EXIT_OFFSET_HOURS), END - pd.Timedelta(hours=1)),
        freq="h",
        tz="UTC",
    )
    price, rates = panels(sorted(live.symbol.unique()), grid, market)
    results = {}
    for strategy in STRATEGIES:
        weights = build_weights(live, strategy)
        target = desired_portfolio(weights, grid).reindex(columns=price.columns).fillna(0.0)
        book = TrackedBook(target, price, rates, budget)
        frame = book.run()
        frame["desired_gross"] = target.abs().sum(axis=1).to_numpy()
        results[strategy] = dict(frame=frame, book=book, target=target)
    return results, price


def diagnose(frame, price, target):
    returns = price.pct_change()
    btc = returns[BTC] if BTC in returns.columns else pd.Series(np.nan, index=returns.index)
    market_return = returns.mean(axis=1)
    out = dict(
        mean_gross=float(frame.gross.mean()),
        mean_net_exposure=float(frame.net.mean()),
        mean_abs_net=float(frame.net.abs().mean()),
        mean_cash=float(frame.cash.mean()),
        mean_desired_gross=float(frame.desired_gross.mean()),
        mean_tracking_error=float(frame.tracking_error.mean()),
        median_tracking_error=float(frame.tracking_error.median()),
        mean_longs=float(frame.longs.mean()),
        mean_shorts=float(frame.shorts.mean()),
        largest_weight=float(frame.largest.max()),
        mean_alpha=float(frame.alpha.mean()),
        median_alpha=float(frame.alpha.median()),
        share_alpha_capped=float((frame.alpha < 1.0).mean()),
        fraction_desired_turnover_executed=float(
            frame.discretionary_traded.sum() / frame.desired_turnover.sum()
        )
        if frame.desired_turnover.sum() > 0
        else np.nan,
        forced_traded_total=float(frame.forced_traded.sum()),
    )
    for name, factor in (("btc_beta", btc), ("market_beta", market_return)):
        joined = pd.concat([frame.net_return, factor], axis=1, sort=False).dropna()
        out[name] = (
            float(joined.cov().iloc[0, 1] / joined.iloc[:, 1].var())
            if len(joined) > 100 and joined.iloc[:, 1].var() > 0
            else np.nan
        )
    return out


def run(stage, annual_budget, label):
    frozen = json.loads((OUT / "contract_freeze.json").read_text())
    if frozen["turnover_budget"]["primary_annual"] != PRIMARY_ANNUAL_TURNOVER:
        raise RuntimeError("Budget does not match the frozen contract")
    dest = OUT / f"{stage}_{label}"
    dest.mkdir(parents=True, exist_ok=True)
    budget = hourly_budget(annual_budget)
    market = Market()
    summary, hourly_frames, costs = [], [], []
    windows = len(pd.read_csv(XSEC1 / stage / "windows.csv"))
    for window in range(windows):
        outcome = window_books(stage, window, market, budget)
        if outcome is None:
            continue
        results, price = outcome
        for strategy, data in results.items():
            frame = data["frame"]
            summary.append(
                dict(
                    stage=stage,
                    budget=annual_budget,
                    window=window,
                    strategy=strategy,
                    hours=int(len(frame)),
                    price_total=float(frame.price.sum()),
                    funding_total=float(frame.funding.sum()),
                    pre_cost_total=float((frame.price + frame.funding).sum()),
                    cost_total=float(frame.cost.sum()),
                    net_total=float(frame.net_return.sum()),
                    mean_net=float(frame.net_return.mean()),
                    std_net=float(frame.net_return.std()),
                    realised_annual_turnover=float(frame.traded.mean() * HOURS_PER_YEAR),
                    break_even_one_way=break_even_cost(frame),
                    hourly_hit_rate=float((frame.net_return > 0).mean()),
                    forced_exits=int(data["book"].forced_exits),
                    **diagnose(frame, price, data["target"]),
                )
            )
            tagged = frame.copy()
            tagged["stage"], tagged["window"], tagged["strategy"] = stage, window, strategy
            hourly_frames.append(tagged)
            for cost in frozen["cost_grid"]:
                series = recost(frame, cost)
                costs.append(
                    dict(
                        stage=stage,
                        window=window,
                        strategy=strategy,
                        one_way_cost=cost,
                        mean_net=float(series.mean()),
                        annualised=float(series.mean() * HOURS_PER_YEAR),
                    )
                )
        print(
            f"{stage} {label} w{window} "
            + " ".join(
                f"{s}={results[s]['frame'].net_return.sum():+.5f}"
                f"(t={results[s]['frame'].traded.mean() * HOURS_PER_YEAR:.1f}x)"
                for s in STRATEGIES
            )
        )
    pd.DataFrame(summary).to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(costs).to_csv(dest / "cost_sensitivity.csv", index=False)
    pd.concat(hourly_frames).rename_axis("timestamp").reset_index().to_parquet(
        dest / "hourly.parquet"
    )
    (dest / "complete.json").write_text(
        json.dumps(
            dict(
                completed_at=datetime.now(UTC).isoformat(),
                stage=stage,
                annual_budget=annual_budget,
                windows=windows,
                models_fitted=0,
                cost_one_way=COST_ONE_WAY,
                holdout_accessed=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(summary).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "development_test"])
    parser.add_argument("--budget", type=float, default=PRIMARY_ANNUAL_TURNOVER)
    parser.add_argument("--label", default="primary")
    args = parser.parse_args()
    if args.label != "primary" and not (OUT / "economics_freeze.json").exists():
        raise RuntimeError("A sensitivity may only run after the primary verdict is frozen")
    run(args.stage, args.budget, args.label)


if __name__ == "__main__":
    main()
