"""Component and sensitivity economics on the frozen TCN_L24_CAUSAL_EXECUTION_V1 functions.

Nothing in research.tcn_l24_final_2026 / research.xsec is modified.  Variants compose the frozen
building blocks (decision_inputs, qualify, portfolios, tracking.desired_portfolio, replay):

  SIGNAL_RAW        model quintile book without persistence (persistence / strength window 1 h)
  STANDALONE        model book with 72 h persistence and sizing (frozen STANDALONE layer)
  SLEEVE            STANDALONE blended 50/50 with B3 (frozen SLEEVE layer)
  B3_ONLY           the B3 weekly-momentum book alone (same eligibility, full weight)
  SLEEVE_RAW        SIGNAL_RAW blended 50/50 with B3
  PRODUCT           0.669608 SLEEVE + 0.330392 TREND (dev daily)
  TREND_ONLY        TREND dev daily alone

Sensitivity: execution delay d (desired target path shifted d hours later: a decision taken at
close t is executed d hours later at the then-current close; causal), turnover budget multiplier
m (replay budget m x frozen hourly budget), cost c (re-priced exactly from the hourly ledger since
fills do not depend on the fee level: net = price + funding - c * traded).
Results cached under ART/eval/econ_variants/ (exclusive create).
"""

import dataclasses

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import evaluate as E

OUT = C.ART / "eval" / "econ_variants"
W_SLEEVE, W_TREND = 0.669608, 0.330392
COSTS_BPS = (0.0, 7.5, 15.0, 22.5, 30.0, 45.0)
DELAYS = (0, 1, 2, 6)
BUDGETS = (0.5, 1.0, 2.0)


def _decisions(scored, lo, prices, window):
    from research.tcn_l24_final_2026 import causal_execution as causal
    from research.xsec import persistence, sizing

    if window == 72:
        persistent, strength = causal.decision_inputs(scored, lo)
    else:  # same function with the 72 h windows replaced by `window` (no other change)
        ps, st = persistence.persistent_score, sizing.persistent_strength
        try:
            persistence.persistent_score = lambda wide, window_=window, _f=ps: _f(wide, window=window_)
            sizing.persistent_strength = lambda frame, col, _f=st: _f(frame, col, window=window)
            persistent, strength = causal.decision_inputs(scored, lo)
        finally:
            persistence.persistent_score, sizing.persistent_strength = ps, st
    return causal.portfolios(persistent, strength, causal.qualify(persistent, prices))


def _book(weights, prices, events, grid, delay, budget_mult):
    from research.tcn_l24_final_2026 import causal_execution as causal
    from research.xsec import tracking

    symbols = sorted(weights.symbol.unique())
    part = weights[weights.weight != 0]
    target = tracking.desired_portfolio(part, grid).reindex(columns=symbols, fill_value=0.0)
    if delay:
        target = target.shift(delay).fillna(0.0)
    return causal.replay(target, prices, events, budget=causal.BOOK_BUDGET * budget_mult)


def simulate(source, w, *, delay=0, budget_mult=1.0, window=72, layers=("STANDALONE", "SLEEVE")):
    """Hourly ledgers per layer for one fold (cached)."""
    E.guard([w])
    from research.tcn_input_ablation import evaluate as AE
    from research.tcn_l24_final_2026 import causal_execution as causal

    tag = f"{E.tag_of(source)}__d{delay}_b{budget_mult:g}_p{window}"
    path = OUT / f"{tag}__w{w}.parquet"
    if not path.is_file():
        lo, hi = AE.fold_bounds(w)
        mk = E.market(w)
        pred = E.predictions(source, w).rename(columns={"score": "score_TCN_L24"})
        p = pred[(pred.timestamp >= lo) & (pred.timestamp < hi)]
        scored, _ = AE.scored_frame(p, mk["panel"], causal.PRED)
        prices = mk["prices"]
        events = causal.CausalFundingEvents(mk["funding"])
        grid = pd.date_range(lo, hi, freq="h", inclusive="left", name="timestamp")
        dec = _decisions(scored[scored.index + causal.HOUR < hi], lo, prices, window)
        books = {}
        for layer in layers:
            weights = {"STANDALONE": dec.sized, "SLEEVE": dec.blended, "B3_ONLY": dec.b3}[layer]
            books[layer] = _book(weights, prices, events, grid, delay, budget_mult).ledger
        frames = []
        for layer, led in books.items():
            f = led[["price", "funding", "cost", "traded", "gross", "net", "net_return", "funding_unknown_gross"]].copy()
            f["layer"] = layer
            frames.append(f.reset_index())
        out = pd.concat(frames, ignore_index=True)
        out["window"] = w
        C.save_parquet(path, out)
    return pd.read_parquet(path)


def daily(hourly, layer, cost_bps=None):
    h = hourly[hourly.layer == layer].set_index("timestamp")
    r = h.net_return if cost_bps is None else h.price + h.funding - cost_bps * 1e-4 * h.traded
    return r.resample("D").sum()


def product(sleeve_daily):
    t = E.trend_daily().reindex(pd.DatetimeIndex(sleeve_daily.index).as_unit("ns"))
    if t.isna().any():
        raise AssertionError("TREND gap")
    return W_SLEEVE * sleeve_daily + W_TREND * t.to_numpy()


def summary(r):
    """Fixed-capital daily metrics (frozen helper) + exposure-free Sharpe."""
    m = E.daily_metrics(r)
    m["sharpe_recomputed"] = E.sharpe(r)
    return m
