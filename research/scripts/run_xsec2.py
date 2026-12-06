"""XSEC-2 backtest on the frozen XSEC-1 predictions. Nothing is fitted, selected or tuned.

Three books are run on exactly the same executable universe, execution timing, quantiles,
sleeves, costs and funding: the frozen Ridge prediction and the two frozen anchors. The only
thing that differs between them is the column used to rank.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.xsec import contract
from research.xsec.economics import (
    COST_GRID,
    ENTRY_OFFSET_HOURS,
    EXIT_OFFSET_HOURS,
    MIN_EXECUTABLE,
    PRIMARY_COST_ONE_WAY,
    SLEEVES,
    Book,
    break_even_cost,
    build_weights,
    sleeve_of,
)
from research.xsec.futures import on_hourly_grid

XSEC1 = Path("artifacts/xsec1")
OUT = Path("artifacts/xsec2")
PERP = Path("data/raw/xsec2/klines")
FUNDING = Path("data/raw/xsec2/funding")
END = pd.Timestamp(contract.HOLDOUT_START, tz="UTC")
ORIGIN = pd.Timestamp("2022-07-01", tz="UTC")
STRATEGIES = ("ridge", "B2_REVERSAL", "B1_MOMENTUM")
BTC = "BTCUSDT"


class Market:
    """Lazy per-symbol perpetual prices and funding, cached across windows."""

    def __init__(self):
        self.prices, self.rates = {}, {}

    def price(self, symbol):
        if symbol not in self.prices:
            path = PERP / f"{symbol}.parquet"
            frame = None
            if path.exists():
                bars = pd.read_parquet(path)
                bars = bars[bars.index < END]
                if len(bars):
                    frame = on_hourly_grid(bars, bars.index.min(), END)
            self.prices[symbol] = None if frame is None else frame.close
        return self.prices[symbol]

    def funding(self, symbol):
        if symbol not in self.rates:
            path = FUNDING / f"{symbol}.parquet"
            if path.exists():
                rates = pd.read_parquet(path)
                self.rates[symbol] = rates[rates.index < END].last_funding_rate
            else:
                self.rates[symbol] = None
        return self.rates[symbol]


def executable(saved, market):
    """Point-in-time: a perp printed at the signal, an entry price exists, funding is on file."""
    keep = []
    for symbol, part in saved.groupby("symbol", sort=False):
        close = market.price(symbol)
        if close is None or market.funding(symbol) is None:
            continue
        stamps = part.index
        live = close.reindex(stamps).notna().to_numpy()
        entry = close.reindex(stamps + pd.Timedelta(hours=ENTRY_OFFSET_HOURS))
        ok = live & entry.notna().to_numpy()
        if ok.any():
            keep.append(part[ok])
    if not keep:
        return None
    frame = pd.concat(keep).sort_index()
    size = frame.groupby(level=0).symbol.transform("size")
    return frame[size >= MIN_EXECUTABLE]


def panels(symbols, grid, market):
    price = pd.DataFrame(
        {s: market.price(s).reindex(grid) for s in symbols if market.price(s) is not None}
    )
    rates = {}
    for symbol in price.columns:
        series = market.funding(symbol)
        rates[symbol] = (
            series.reindex(grid).fillna(0.0) if series is not None else pd.Series(0.0, index=grid)
        )
    return price, pd.DataFrame(rates)


def diagnostics(hourly, price, book):
    """Exposure and beta, measured on the realised book rather than assumed from its design."""
    returns = price.pct_change()
    market_return = returns.mean(axis=1)
    btc = returns[BTC] if BTC in returns.columns else pd.Series(np.nan, index=returns.index)
    active = hourly[hourly.gross > 0]
    out = dict(
        mean_gross=float(active.gross.mean()),
        mean_net_exposure=float(active.net.mean()),
        mean_abs_net=float(active.net.abs().mean()),
        mean_longs=float(active.longs.mean()),
        mean_shorts=float(active.shorts.mean()),
        largest_weight=float(active.largest.max()),
        mean_largest_weight=float(active.largest.mean()),
        mean_hourly_turnover=float((book.turnover / SLEEVES).mean()),
    )
    for name, factor in (("btc_beta", btc), ("market_beta", market_return)):
        joined = pd.concat([active.net_return, factor], axis=1, sort=False).dropna()
        if len(joined) > 100 and joined.iloc[:, 1].var() > 0:
            out[name] = float(
                joined.cov().iloc[0, 1] / joined.iloc[:, 1].var()
            )
        else:
            out[name] = np.nan
    return out


def leg_returns(book, weights, price):
    """Long and short leg profit, separated, on the same frozen book."""
    entry = price.shift(-ENTRY_OFFSET_HOURS)
    exit_price = price.shift(-EXIT_OFFSET_HOURS)
    simple = (exit_price / entry - 1.0).stack(future_stack=True).rename("simple")
    joined = weights.join(simple, on=["timestamp", "symbol"])
    joined["contribution"] = joined.weight * joined.simple
    long_leg = joined[joined.weight > 0].groupby("timestamp").contribution.sum()
    short_leg = joined[joined.weight < 0].groupby("timestamp").contribution.sum()
    return dict(
        long_leg_mean=float(long_leg.mean()),
        short_leg_mean=float(short_leg.mean()),
        long_minus_short=float((long_leg - short_leg).mean()),
        periods=int(len(long_leg)),
        period_hit_rate=float(((long_leg + short_leg) > 0).mean()),
    )


def run_window(stage, window, market):
    saved = pd.read_parquet(XSEC1 / stage / f"w{window}.parquet")
    saved.index.name = "timestamp"
    live = executable(saved, market)
    if live is None or live.empty:
        return None
    grid = pd.date_range(
        live.index.min(), live.index.max() + pd.Timedelta(hours=EXIT_OFFSET_HOURS), freq="h",
        tz="UTC",
    )
    price, rates = panels(sorted(live.symbol.unique()), grid, market)
    result = {}
    for strategy in STRATEGIES:
        weights = build_weights(live, strategy)
        book = Book(weights, price, rates, ORIGIN)
        hourly = book.hourly()
        hourly["phase"] = sleeve_of(hourly.index, ORIGIN)
        result[strategy] = dict(
            hourly=hourly,
            book=book,
            weights=weights,
            diagnostics=diagnostics(hourly, price, book),
            legs=leg_returns(book, weights, price),
            break_even=break_even_cost(hourly, book.turnover),
            period_returns=book.period_returns(weights),
        )
    return result, price


def cost_curve(hourly, turnover_series):
    rows = []
    for cost in COST_GRID:
        charge = (turnover_series.reindex(hourly.index).fillna(0.0) * cost / SLEEVES).shift(
            ENTRY_OFFSET_HOURS
        ).fillna(0.0)
        net = hourly.price + hourly.funding - charge
        rows.append(dict(one_way_cost=cost, mean_net=float(net.mean()), total_net=float(net.sum())))
    return rows


def run(stage):
    if stage == "development_test" and not (OUT / "economics_freeze.json").exists():
        raise RuntimeError("Development economics is only allowed after the validation freeze")
    audit = json.loads((OUT / "executability_freeze.json").read_text())
    if audit["verdict"] != "PROCEED TO FROZEN BACKTEST":
        raise RuntimeError("Executability audit did not clear; the backtest is not allowed")
    dest = OUT / stage
    dest.mkdir(parents=True, exist_ok=True)
    market = Market()
    summary, costs, phases, hourly_frames = [], [], [], []
    windows = len(pd.read_csv(XSEC1 / stage / "windows.csv"))
    for window in range(windows):
        outcome = run_window(stage, window, market)
        if outcome is None:
            continue
        result, price = outcome
        for strategy, data in result.items():
            hourly = data["hourly"]
            # The mark-to-market grid runs one hour past the last entry, and the frozen
            # forced-exit fill keeps gross non-zero there. Those rows carry exactly zero
            # P&L, but a row must never be stamped inside the holdout, so the book is cut
            # at the panel edge and any still-open position is marked out at the last
            # price that printed before it -- which is what the forced-exit rule already says.
            active = hourly[(hourly.gross > 0) & (hourly.index < END)]
            summary.append(
                dict(
                    stage=stage,
                    window=window,
                    strategy=strategy,
                    hours=int(len(active)),
                    gross_total=float((active.price + active.funding).sum()),
                    net_total=float(active.net_return.sum()),
                    mean_net=float(active.net_return.mean()),
                    std_net=float(active.net_return.std()),
                    funding_total=float(active.funding.sum()),
                    cost_total=float(active.cost.sum()),
                    price_total=float(active.price.sum()),
                    hourly_hit_rate=float((active.net_return > 0).mean()),
                    break_even_one_way=data["break_even"],
                    filled_cells=int(data["book"].filled_cells),
                    **data["diagnostics"],
                    **data["legs"],
                )
            )
            costs += [
                dict(stage=stage, window=window, strategy=strategy, **row)
                for row in cost_curve(active, data["book"].turnover)
            ]
            frame = active[["price", "funding", "cost", "net_return", "phase"]].copy()
            frame["stage"], frame["window"], frame["strategy"] = stage, window, strategy
            hourly_frames.append(frame)
            if strategy == "ridge":
                for phase, part in active.groupby("phase"):
                    phases.append(
                        dict(
                            stage=stage,
                            window=window,
                            phase=int(phase),
                            hours=int(len(part)),
                            mean_net=float(part.net_return.mean() * SLEEVES),
                            total_net=float(part.net_return.sum() * SLEEVES),
                        )
                    )
        print(
            f"{stage} w{window} "
            + " ".join(
                f"{s}={result[s]['hourly'].net_return.sum():+.5f}" for s in STRATEGIES
            )
        )
    pd.DataFrame(summary).to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(costs).to_csv(dest / "cost_sensitivity.csv", index=False)
    pd.DataFrame(phases).to_csv(dest / "sleeve_phases.csv", index=False)
    pd.concat(hourly_frames).rename_axis("timestamp").reset_index().to_parquet(
        dest / "hourly.parquet"
    )
    (dest / "complete.json").write_text(
        json.dumps(
            dict(
                completed_at=datetime.now(UTC).isoformat(),
                stage=stage,
                windows=windows,
                models_fitted=0,
                primary_cost_one_way=PRIMARY_COST_ONE_WAY,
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
    run(parser.parse_args().stage)


if __name__ == "__main__":
    main()
