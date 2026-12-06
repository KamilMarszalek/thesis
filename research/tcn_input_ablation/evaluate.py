"""Stage E: predictive and economic evaluation of the ablation runs, and the frozen selection.

  predictive  hourly Rank IC on execution_72h, ICIR, IC distribution, OOF ranking loss,
              pooled row Spearman, top-minus-bottom quintile spread; per run, fold, timestamp
  economic    TCN_L24_CAUSAL_EXECUTION_V1 replay (causal_execution.simulate) of every fold from a
              flat book, STANDALONE (sized TCN legs), SLEEVE (TCN + B3 50/50), PRODUCT (+ TREND)
  select      seed-averaged comparisons, block bootstraps and the protocol's mechanical rule
  final26     2026 retrospective (only after SELECTION.json): IC + causal V1 economics

All outputs go to ART/eval (exclusive create).  Labels, prices and funding are read only here,
after training, and never feed back into any fit.
"""

import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from research.tcn_input_ablation import common as C

EVAL = C.ART / "eval"
HOUR = pd.Timedelta(hours=1)
LABEL_DIR = C.MAIN / "data/processed/xsec4"
XSEC1 = C.MAIN / "data/processed/xsec1"
PERP_CV = [C.MAIN / "data/raw/xsec2/klines"]
FUND_CV = [C.MAIN / "data/raw/xsec2/funding"]
TREND_DEV = Path("C:/Users/kamil/.codex/worktrees/50b8/thesis/artifacts/trend1/dev_daily.csv")
TREND_DEV_SHA = "443fbb619d878517f143c30126507be6705e5106d1260f6b8b026827343a6e9c"
WA, WB = 0.669608, 0.330392
FOLD_SPAN = {
    0: ("2022-07-01", "2023-01-01"),
    1: ("2023-01-01", "2023-07-01"),
    2: ("2023-07-01", "2024-01-01"),
    3: ("2024-01-01", "2024-07-01"),
    4: ("2024-07-01", "2025-01-01"),
    5: ("2025-01-01", "2025-07-01"),
}
VARIANT_KEYS = "ABC"
MIN_IC = 20


def fold_bounds(w):
    a, b = FOLD_SPAN[w]
    return pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")


def run_dirs(mode):
    out = {}
    for v in VARIANT_KEYS:
        for k in C.SEED_SETS:
            d = C.ART / "runs" / mode / v / f"s{k}"
            if (d / "completed.json").is_file():
                out[(v, k)] = d
    return out


def reference_predictions():
    """The historical replication OOF scores (seed set 0 of A, original fits) as a reference."""
    p = pd.read_parquet(C.REPL / "corrected_oof_predictions.parquet",
                        columns=["timestamp", "symbol", "origin_index", "fold", "score_TCN_L24"])
    return p.rename(columns={"fold": "window"})


# ------------------------------------------------------------------------ predictive


def cv_labels():
    parts = []
    for y in (2022, 2023, 2024, 2025):
        f = pd.read_parquet(LABEL_DIR / f"xsec4-{y}.parquet", columns=["symbol", "execution_72h"]).reset_index()
        parts.append(f)
    lab = pd.concat(parts, ignore_index=True)
    lab["timestamp"] = pd.to_datetime(lab.timestamp, utc=True).dt.as_unit("ns")
    lo, hi = fold_bounds(0)[0], fold_bounds(5)[1]
    return lab[(lab.timestamp >= lo) & (lab.timestamp < hi)]


def spearman_by_timestamp(frame, score, label, min_assets=MIN_IC):
    """Spearman per timestamp on rows with a finite label (average ranks), >= min_assets."""
    f = frame[np.isfinite(frame[label])][["timestamp", score, label]].copy()
    g = f.groupby("timestamp", sort=True)
    f["rs"] = g[score].rank(method="average")
    f["rl"] = g[label].rank(method="average")
    f["n"] = g[score].transform("size")
    f = f[f.n >= min_assets]
    g = f.groupby("timestamp", sort=True)
    ms, ml = g.rs.transform("mean"), g.rl.transform("mean")
    f["xy"] = (f.rs - ms) * (f.rl - ml)
    f["xx"] = (f.rs - ms) ** 2
    f["yy"] = (f.rl - ml) ** 2
    s = f.groupby("timestamp", sort=True)[["xy", "xx", "yy", "n"]].agg({"xy": "sum", "xx": "sum", "yy": "sum", "n": "first"})
    ic = s.xy / np.sqrt(s.xx * s.yy)
    return pd.DataFrame({"ic": ic.where((s.xx > 0) & (s.yy > 0)), "n": s.n})


def quintile_spread(frame, score, label, min_assets=MIN_IC):
    f = frame[np.isfinite(frame[label])][["timestamp", score, label]].copy()
    g = f.groupby("timestamp", sort=True)
    f["n"] = g[score].transform("size")
    f = f[f.n >= min_assets]
    g = f.groupby("timestamp", sort=True)
    f["r"] = g[score].rank(method="first")
    k = np.floor(0.2 * f.n)
    top = f[f.r > f.n - k].groupby("timestamp")[label].mean()
    bot = f[f.r <= k].groupby("timestamp")[label].mean()
    return (top - bot).rename("spread")


def ic_summary(ic):
    v = ic.dropna().to_numpy()
    return dict(
        timestamps=int(len(v)),
        mean_ic=float(v.mean()),
        std_ic=float(v.std(ddof=1)),
        icir_hourly=float(v.mean() / v.std(ddof=1)),
        icir_annualized_descriptive=float(v.mean() / v.std(ddof=1) * np.sqrt(8760)),
        positive_fraction=float((v > 0).mean()),
        quantiles={str(q): float(np.quantile(v, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
    )


def oof_loss(pred, rows, bounds_by_window, losses):
    """cost_aware_ranknet_loss per timestamp on fold-winsorized labels (train-mask rule)."""
    import torch

    q = pred.merge(rows, on=["timestamp", "symbol"], how="left", validate="one_to_one")
    ok = q.feature_valid.fillna(False).astype(bool) & q.exec_train_valid.fillna(False).astype(bool) & np.isfinite(q.exec_train_raw)
    q = q[ok]
    q = q[q.groupby("timestamp").symbol.transform("size") >= 20]
    out = []
    for (w, t), g in q.groupby(["window", "timestamp"], sort=True):
        lo, hi = bounds_by_window[int(w)]
        y = torch.as_tensor(np.clip(g.exec_train_raw.to_numpy(np.float64), lo, hi).astype(np.float32))[None, :]
        s = torch.as_tensor(g.score_TCN_L24.to_numpy(np.float64).astype(np.float32))[None, :]
        m = torch.ones_like(y, dtype=torch.bool)
        out.append((int(w), t, float(losses.cost_aware_ranknet_loss(s, y, m, alpha_tail=2.0))))
    return pd.DataFrame(out, columns=["window", "timestamp", "loss"])


def predictive_one(args):
    tag, pred_path, bounds = args
    import torch

    torch.set_num_threads(1)
    losses = C.module_at(C.LOSS_SOURCE, "eval_losses")
    pred = pd.read_parquet(pred_path) if pred_path is not None else reference_predictions()
    pred = pred[["timestamp", "symbol", "window", "score_TCN_L24"]]
    labels = cv_labels()
    q = pred.merge(labels, on=["timestamp", "symbol"], how="left", validate="one_to_one")
    ic = spearman_by_timestamp(q, "score_TCN_L24", "execution_72h")
    ic["window"] = q.groupby("timestamp").window.first().reindex(ic.index)
    spread = quintile_spread(q, "score_TCN_L24", "execution_72h")
    rows = pd.read_parquet(C.REPL / "tcn_eligibility_and_supervision.parquet",
                           columns=["timestamp", "symbol", "feature_valid", "exec_train_valid", "exec_train_raw"])
    loss = oof_loss(pred, rows, bounds, losses)
    lab = q[np.isfinite(q.execution_72h)]
    pooled = float(pd.Series(lab.score_TCN_L24.to_numpy()).rank().corr(pd.Series(lab.execution_72h.to_numpy()).rank()))
    per_fold = {}
    for w in C.FOLDS:
        z = ic[ic.window == w].ic
        per_fold[w] = dict(**ic_summary(z), oof_loss=float(loss[loss.window == w].loss.mean()),
                           spread_mean=float(spread.reindex(z.index).mean()))
    summary = dict(tag=tag, scored_rows=int(len(pred)), labelled_rows=int(len(lab)), pooled=ic_summary(ic.ic),
                   oof_loss=float(loss.loss.mean()), oof_loss_timestamps=int(len(loss)),
                   pooled_row_spearman=pooled, spread_mean=float(spread.mean()), folds=per_fold)
    ic = ic.assign(spread=spread.reindex(ic.index)).reset_index()
    return tag, summary, ic, loss


def stage_predictive(workers):
    contract = C.read_json(C.REPL_CONTRACT)
    bounds = {w: tuple(contract["training"]["winsor"]["windows"][w]["bounds"]) for w in C.FOLDS}
    jobs = [("REFERENCE_REPLICATION", None, bounds)]
    jobs += [(f"{v}_s{k}", d / "predictions.parquet", bounds) for (v, k), d in sorted(run_dirs("cv").items())]
    if len(jobs) != 16:
        raise RuntimeError(f"expected 15 completed CV runs, found {len(jobs) - 1}")
    keys = None
    for _, p, _ in jobs[1:]:
        k = pd.read_parquet(p, columns=["timestamp", "symbol", "window"])
        k = k.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        if keys is None:
            keys = k
        elif not keys.equals(k):
            raise AssertionError("OOF key sets differ between runs")
    out = EVAL / "predictive"
    out.mkdir(parents=True, exist_ok=False)
    summaries, ics, lossframes = {}, [], []
    with ProcessPoolExecutor(workers) as pool:
        for tag, summary, ic, loss in pool.map(predictive_one, jobs):
            summaries[tag] = summary
            ics.append(ic.assign(tag=tag))
            lossframes.append(loss.assign(tag=tag))
            print(tag, round(summary["pooled"]["mean_ic"], 6), round(summary["oof_loss"], 6), flush=True)
    C.save_parquet(out / "ic_by_timestamp.parquet", pd.concat(ics, ignore_index=True))
    C.save_parquet(out / "oof_loss_by_timestamp.parquet", pd.concat(lossframes, ignore_index=True))
    rec = C.read_json(C.REPL / "predictive_results.json")["models"]["REPAIRED_TCN_L24"]
    summaries["_regression_vs_replication_record"] = dict(
        recorded_mean_ic=rec["mean_cross_sectional_rank_IC"], recomputed_mean_ic=summaries["REFERENCE_REPLICATION"]["pooled"]["mean_ic"],
        recorded_valid_cross_sections=rec["valid_IC_cross_sections"], recomputed_timestamps=summaries["REFERENCE_REPLICATION"]["pooled"]["timestamps"],
        oof_key_sets_identical_across_15_runs=True, oof_rows=int(len(keys)),
        oof_keys_equal_replication_keys=bool(keys.equals(
            reference_predictions()[["timestamp", "symbol", "window"]].sort_values(["timestamp", "symbol"]).reset_index(drop=True))))
    C.write_json(out / "predictive_summary.json", summaries)


# ------------------------------------------------------------------------ economics


def observations(sources, symbol, columns, start=None, end=None):
    from research.tcn_l24_final_2026 import evaluate_causal_execution as ev

    frame = ev.observations(sources, symbol, columns, start)
    if frame is None:
        return None
    return frame if end is None else frame[frame.index < end]


def cv_market(symbols, lo, hi):
    from research.xsec import futures

    grid = pd.date_range(lo, hi, freq="h", inclusive="left", name="timestamp").as_unit("ns")
    prices, funding = {}, {}
    for s in symbols:
        bars = observations(PERP_CV, s, ["open", "high", "low", "close"], lo, hi)
        if bars is not None and len(bars):
            g = futures.on_hourly_grid(bars, lo, hi)
            if g is not None:
                prices[s] = g.close.reindex(grid)
        rates = observations(FUND_CV, s, ["last_funding_rate", "funding_interval_hours"])
        if rates is not None:
            funding[s] = rates
    return pd.DataFrame(prices, index=grid), funding


def b3_panel(lo, hi):
    parts = []
    for y in sorted({lo.year, (hi - HOUR).year}):
        f = pd.read_parquet(XSEC1 / f"xsec1-{y}.parquet", columns=["symbol", "return_168h_rank"]).reset_index()
        parts.append(f)
    p = pd.concat(parts, ignore_index=True)
    p["timestamp"] = pd.to_datetime(p.timestamp, utc=True).dt.as_unit("ns")
    return p[(p.timestamp >= lo) & (p.timestamp < hi)]


def scored_frame(pred, panel, pred_col):
    s = pred[["timestamp", "symbol", "score_TCN_L24"]].rename(columns={"score_TCN_L24": pred_col})
    s = s.merge(panel, on=["timestamp", "symbol"], how="left", validate="one_to_one")
    missing = int(s.return_168h_rank.isna().sum())
    s = s.set_index("timestamp").sort_index(kind="mergesort").dropna(subset=["return_168h_rank"])
    return s, missing


def trading(decisions, book, grid, days):
    from research.tcn_l24_final_2026.causal_execution import EPSILON

    ledger = book.ledger
    support = np.sign(book.weights.where(book.weights.abs() > EPSILON, 0.0))
    y = decisions.eligible.groupby(level=0).size().reindex(grid, fill_value=0)
    return dict(
        executed_orders=int(ledger.filled_orders.sum()),
        blocked_orders=int(ledger.blocked_orders.sum()),
        traded=float(ledger.traded.sum()),
        annual_turnover=float(ledger.traded.sum() * 365 / days),
        fees=float(ledger.cost.sum()),
        funding=float(ledger.funding.sum()),
        price_pnl=float(ledger.price.sum()),
        mean_gross=float(ledger.gross.mean()),
        mean_net=float(ledger.net.mean()),
        held_names=int((support != 0).any().sum()),
        stale_hours=int((ledger.stale_gross > EPSILON).sum()),
        funding_unknown_hours=int((ledger.funding_unknown_gross > EPSILON).sum()),
        funding_unknown_gross_hours=float(ledger.funding_unknown_gross.sum()),
        eligible_rows=int(y.sum()),
        mean_eligible_per_bar=float(y.mean()),
        valid_decision_hours=int((y > 0).sum()),
        mean_target_tracking_l1=float(ledger.tracking_error.mean()),
    )


def simulate_fold(pred, w, market, panel):
    from research.tcn_l24_final_2026 import causal_execution as causal

    lo, hi = fold_bounds(w)
    p = pred[(pred.timestamp >= lo) & (pred.timestamp < hi)]
    scored, missing = scored_frame(p, panel, causal.PRED)
    prices, rates = market
    events = causal.CausalFundingEvents(rates)
    sim = causal.simulate(scored, prices, events, lo, hi)
    grid = pd.date_range(lo, hi, freq="h", inclusive="left", name="timestamp")
    alone = causal.run_targets(dataclasses.replace(sim.decisions, blended=sim.decisions.sized), prices, events, grid)
    days = int((hi - lo) / pd.Timedelta(days=1))
    out = {}
    for layer, dec, book in (("SLEEVE", sim.decisions, sim.book), ("STANDALONE", sim.decisions, alone)):
        daily = book.ledger.net_return.resample("D").sum()
        if len(daily) != days or not np.isfinite(daily).all():
            raise AssertionError((w, layer, len(daily), days))
        out[layer] = dict(daily=daily, trading=trading(dec, book, grid, days),
                          hourly=book.ledger[["price", "funding", "cost", "traded", "gross", "net", "net_return",
                                              "funding_unknown_gross"]])
    return out, missing


def economic_one(args):
    tag, pred_path = args
    pred = pd.read_parquet(pred_path) if pred_path is not None else reference_predictions()
    res = {}
    for w in C.FOLDS:
        lo, hi = fold_bounds(w)
        symbols = sorted(pred.loc[(pred.timestamp >= lo) & (pred.timestamp < hi), "symbol"].unique())
        market = cv_market(symbols, lo, hi)
        res[w] = simulate_fold(pred, w, market, b3_panel(lo, hi))
        print(tag, w, round(float(res[w][0]["SLEEVE"]["daily"].sum()), 5), flush=True)
    return tag, res


def daily_metrics(r):
    from research.tcn_l24_final_2026 import evaluate_causal_execution as ev

    r = r.astype(float)
    m = ev.metrics(r)  # frozen backtest.metrics + fixed-capital CAGR, Sortino, relative MDD
    return m


def stage_economic(workers):
    if C.sha(TREND_DEV) != TREND_DEV_SHA:
        raise ValueError("TREND dev daily changed")
    trend = pd.read_csv(TREND_DEV, index_col=0, parse_dates=True)["trend"]
    trend.index = pd.to_datetime(trend.index, utc=True).as_unit("ns")
    jobs = [("REFERENCE_REPLICATION", None)]
    jobs += [(f"{v}_s{k}", d / "predictions.parquet") for (v, k), d in sorted(run_dirs("cv").items())]
    out = EVAL / "economic"
    out.mkdir(parents=True, exist_ok=False)
    daily_rows, summary, hourly = [], {}, []
    with ProcessPoolExecutor(workers) as pool:
        for tag, res in pool.map(economic_one, jobs):
            summary[tag] = {"missing_b3_rows": {w: res[w][1] for w in C.FOLDS}, "folds": {}}
            for w in C.FOLDS:
                layers, _ = res[w]
                fold = {}
                for layer in ("STANDALONE", "SLEEVE"):
                    d = layers[layer]["daily"]
                    daily_rows.append(pd.DataFrame(dict(tag=tag, window=w, layer=layer, date=d.index, net=d.to_numpy())))
                    fold[layer] = dict(metrics=daily_metrics(d), trading=layers[layer]["trading"])
                    hourly.append(layers[layer]["hourly"].reset_index().assign(tag=tag, window=w, layer=layer))
                sl = layers["SLEEVE"]["daily"]
                tr = trend.reindex(pd.DatetimeIndex(sl.index).as_unit("ns"))
                if tr.isna().any():
                    raise AssertionError("TREND gap")
                prod = WA * sl + WB * tr.to_numpy()
                daily_rows.append(pd.DataFrame(dict(tag=tag, window=w, layer="PRODUCT", date=prod.index, net=prod.to_numpy())))
                fold["PRODUCT"] = dict(metrics=daily_metrics(prod))
                summary[tag]["folds"][w] = fold
    daily = pd.concat(daily_rows, ignore_index=True)
    C.save_parquet(out / "daily_returns.parquet", daily)
    C.save_parquet(out / "hourly_ledgers.parquet", pd.concat(hourly, ignore_index=True))
    for tag in summary:
        summary[tag]["pooled"] = {}
        for layer in ("STANDALONE", "SLEEVE", "PRODUCT"):
            d = daily[(daily.tag == tag) & (daily.layer == layer)].sort_values("date").set_index("date").net
            summary[tag]["pooled"][layer] = daily_metrics(d)
            if layer != "PRODUCT":
                tr = [summary[tag]["folds"][w][layer]["trading"] for w in C.FOLDS]
                summary[tag]["pooled"][layer]["trading"] = {
                    key: float(sum(t[key] for t in tr)) for key in ("traded", "fees", "funding", "price_pnl",
                                                                    "funding_unknown_gross_hours", "executed_orders")}
                days = sum(int((fold_bounds(w)[1] - fold_bounds(w)[0]) / pd.Timedelta(days=1)) for w in C.FOLDS)
                summary[tag]["pooled"][layer]["trading"]["annual_turnover"] = summary[tag]["pooled"][layer]["trading"]["traded"] * 365 / days
    C.write_json(out / "economic_summary.json", summary)


# ------------------------------------------------------------------------ selection


def fold_bootstrap():
    code = C.REPL_CODE / "economic_helpers.py"
    return C.module_at(code, "replication_economic_helpers").fold_bootstrap


def seed_average(frame, value, by):
    return frame.groupby(by, sort=True)[value].mean()


def sharpe(r):
    r = np.asarray(r, dtype=float)
    return r.mean() / r.std(ddof=1) * np.sqrt(365)


def window_mask_state(stamps):
    """Per decision hour u: does the model's 24-step window (regime rows u-71h .. u-48h) contain
    any unavailable (filled) regime value?  Regime inputs are market-wide, so this is a
    timestamp-level state shared by every asset of the cross-section."""
    from research.tcn_input_ablation.variants import MASKS

    table = pd.read_parquet(C.DATA / "regime_masks_2020_2026.parquet", columns=["timestamp", *MASKS]).set_index("timestamp")
    all_ok = (table[MASKS] == 1).all(axis=1).astype(float)
    grid = pd.date_range(table.index.min(), table.index.max(), freq="h")
    all_ok = all_ok.reindex(grid)  # absent regime hour -> NaN -> treated as not fully available
    window_ok = all_ok.fillna(0.0).rolling(24, min_periods=24).min()
    state = window_ok.reindex(pd.DatetimeIndex(stamps) - pd.Timedelta(hours=48))
    return pd.Series(np.where(state.to_numpy() == 1, "ALL_AVAILABLE", "ANY_FILL_IN_WINDOW"), index=stamps)


def mask_state_breakdown(diff):
    state = window_mask_state(diff.index)
    out = {}
    for k in ("ALL_AVAILABLE", "ANY_FILL_IN_WINDOW"):
        d = diff[state.to_numpy() == k]
        out[k] = dict(timestamps=int(d.notna().sum()), mean_d_ic=float(d.mean()) if len(d) else None)
    return out


def stage_select():
    from research.xsec.metrics import block_bootstrap_ic

    out = EVAL / "selection"
    out.mkdir(parents=True, exist_ok=False)
    ic = pd.read_parquet(EVAL / "predictive" / "ic_by_timestamp.parquet")
    ps = C.read_json(EVAL / "predictive" / "predictive_summary.json")
    es = C.read_json(EVAL / "economic" / "economic_summary.json")
    daily = pd.read_parquet(EVAL / "economic" / "daily_returns.parquet")
    ic = ic[ic.tag != "REFERENCE_REPLICATION"].copy()
    ic["variant"] = ic.tag.str[0]
    ic["seed_set"] = ic.tag.str[-1].astype(int)
    wide = ic.pivot_table(index=["timestamp"], columns=["variant", "seed_set"], values="ic")
    win = ic.groupby("timestamp").window.first()
    if wide.isna().any().any():
        raise AssertionError("IC timestamps differ between runs")
    avg = {v: wide[v].mean(axis=1) for v in VARIANT_KEYS}
    daily = daily[daily.tag != "REFERENCE_REPLICATION"].copy()
    daily["variant"] = daily.tag.str[0]
    dsa = daily.groupby(["variant", "layer", "window", "date"]).net.mean()

    def by_fold(v, layer):
        return [dsa.loc[(v, layer, w)].sort_index().to_numpy() for w in C.FOLDS]

    def compare(x, y):
        d = (avg[x] - avg[y]).rename("ic")
        boot = block_bootstrap_ic(d, block=336, resamples=1000, seed=0)
        per_fold = {int(w): float(d[win == w].mean()) for w in C.FOLDS}
        per_seed = {int(k): float(ps[f"{x}_s{k}"]["pooled"]["mean_ic"] - ps[f"{y}_s{k}"]["pooled"]["mean_ic"]) for k in C.SEED_SETS}
        econ = {layer: fold_bootstrap()(by_fold(y, layer), by_fold(x, layer)) for layer in ("STANDALONE", "SLEEVE", "PRODUCT")}
        econ_seed = {layer: {int(k): float(es[f"{x}_s{k}"]["pooled"][layer]["sharpe"] - es[f"{y}_s{k}"]["pooled"][layer]["sharpe"])
                             for k in C.SEED_SETS} for layer in ("STANDALONE", "SLEEVE", "PRODUCT")}
        return dict(contrast=f"{x}-{y}", d_ic=float(d.mean()), d_ic_ci95=[boot["lower"], boot["upper"]], d_ic_bootstrap=boot,
                    d_ic_per_fold=per_fold, d_ic_positive_folds=int(sum(v > 0 for v in per_fold.values())),
                    d_ic_per_seed_set=per_seed, d_ic_positive_seed_sets=int(sum(v > 0 for v in per_seed.values())),
                    economic=econ, d_sharpe_per_seed_set=econ_seed)

    comps = {c: compare(*c.split("-")) for c in ("B-A", "C-A", "C-B")}
    for c, rec in comps.items():
        x, y = c.split("-")
        rec["d_sharpe_per_fold_seed_averaged"] = {
            layer: {int(w): float(sharpe(dsa.loc[(x, layer, w)]) - sharpe(dsa.loc[(y, layer, w)])) for w in C.FOLDS}
            for layer in ("STANDALONE", "SLEEVE", "PRODUCT")}
        rec["d_ic_by_window_mask_state_descriptive"] = mask_state_breakdown(avg[x] - avg[y])
    ba = comps["B-A"]
    step1 = dict(
        a=bool(ba["d_ic"] >= -0.005 and ba["d_ic_ci95"][1] >= 0),
        b=bool(ba["economic"]["SLEEVE"]["sharpe_difference"] >= -0.20 and ba["economic"]["SLEEVE"]["sharpe_difference_ci95"][1] >= 0),
        c=bool(ba["economic"]["STANDALONE"]["sharpe_difference_ci95"][1] >= 0),
    )
    ref = "B" if all(step1.values()) else "A"
    cr = comps[f"C-{ref}"]
    step2 = dict(
        a=bool(cr["d_ic_ci95"][0] > 0),
        b=bool(cr["economic"]["SLEEVE"]["sharpe_difference"] > 0 and cr["economic"]["STANDALONE"]["sharpe_difference"] > 0),
        c=bool(cr["d_ic_positive_folds"] >= 4 and cr["d_ic_positive_seed_sets"] >= 4),
        d=bool(cr["economic"]["SLEEVE"]["sharpe_difference_ci95"][1] >= 0 and cr["economic"]["STANDALONE"]["sharpe_difference_ci95"][1] >= 0),
    )
    selected = "C" if all(step2.values()) else ref
    variant_level = {
        v: dict(
            mean_ic_seed_mean=float(np.mean([ps[f"{v}_s{k}"]["pooled"]["mean_ic"] for k in C.SEED_SETS])),
            mean_ic_seed_std=float(np.std([ps[f"{v}_s{k}"]["pooled"]["mean_ic"] for k in C.SEED_SETS], ddof=1)),
            mean_ic_seed_median=float(np.median([ps[f"{v}_s{k}"]["pooled"]["mean_ic"] for k in C.SEED_SETS])),
            mean_ic_seed_min_max=[float(f(ps[f"{v}_s{k}"]["pooled"]["mean_ic"] for k in C.SEED_SETS)) for f in (min, max)],
            seed_averaged_timestamp_ic=float(avg[v].mean()),
            oof_loss_seed_mean=float(np.mean([ps[f"{v}_s{k}"]["oof_loss"] for k in C.SEED_SETS])),
            **{f"{layer}_sharpe_seed_mean": float(np.mean([es[f"{v}_s{k}"]["pooled"][layer]["sharpe"] for k in C.SEED_SETS]))
               for layer in ("STANDALONE", "SLEEVE", "PRODUCT")},
            **{f"{layer}_sharpe_seed_std": float(np.std([es[f"{v}_s{k}"]["pooled"][layer]["sharpe"] for k in C.SEED_SETS], ddof=1))
               for layer in ("STANDALONE", "SLEEVE", "PRODUCT")},
            **{f"{layer}_sharpe_seed_median": float(np.median([es[f"{v}_s{k}"]["pooled"][layer]["sharpe"] for k in C.SEED_SETS]))
               for layer in ("STANDALONE", "SLEEVE", "PRODUCT")},
            **{f"{layer}_seed_averaged_portfolio_sharpe": float(sharpe(dsa.loc[(v, layer)].sort_index()))
               for layer in ("STANDALONE", "SLEEVE", "PRODUCT")},
        )
        for v in VARIANT_KEYS
    }
    sel = dict(rule="PROTOCOL.json selection_rule (mechanical)", protocol_sha256=C.sha(C.ART / "PROTOCOL.json"),
               evaluation_freeze_sha256=C.sha(C.ART / "EVALUATION_FREEZE.json"), data="pre-2026 OOF folds only",
               step1_B_vs_A=step1, reference_after_step1=ref, step2_C_vs_reference=step2, selected=selected,
               variant_level=variant_level, comparisons=comps)
    C.write_json(out / "selection_evidence.json", sel)
    C.write_json(C.ART / "SELECTION.json", dict(selected=selected, reference_after_step1=ref, step1=step1, step2=step2,
                                                evidence_sha256=C.sha(out / "selection_evidence.json"),
                                                note="frozen before any new 2026 fit or 2026 result"))
    print(json.dumps(dict(selected=selected, step1=step1, step2=step2), indent=1))


# ------------------------------------------------------------------------ 2026


def labels_2026():
    from research.scripts.build_xsec4_targets import outcomes
    from research.tcn_l24_final_2026 import evaluate_causal_execution as ev
    from research.xsec.panel import on_grid

    dirs = [C.MAIN / "data/raw/holdout1/spot_1h", C.MAIN / "data/raw/forward1/2026-09/spot_1h", C.MAIN / "data/raw/forward1/2026-10/spot_1h"]
    start, end = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")
    preds = pd.read_parquet(C.FINAL_ART / "tcn_2026_predictions.parquet", columns=["timestamp", "symbol"])
    parts = []
    for s in sorted(preds.symbol.unique()):
        bars = ev.observations(dirs, s, ["open", "high", "low", "close", "quote_volume", "trades_count"], start)
        if bars is None or not len(bars):
            continue
        wide = on_grid(bars, start, end)
        if wide is None:
            continue
        o = outcomes(wide)[["execution_72h"]].rename_axis("timestamp").reset_index()
        parts.append(o.assign(symbol=s))
    lab = pd.concat(parts, ignore_index=True)
    lab["timestamp"] = pd.to_datetime(lab.timestamp, utc=True).dt.as_unit("ns")
    return lab


def final_sim(pred, prices, rates, panel):
    from research.tcn_l24_final_2026 import backtest as frozen
    from research.tcn_l24_final_2026 import causal_execution as causal

    s = pred[["timestamp", "symbol", "score_TCN_L24"]].rename(columns={"score_TCN_L24": causal.PRED})
    s = s.merge(panel.reset_index()[["timestamp", "symbol", "return_168h_rank"]], on=["timestamp", "symbol"], how="left",
                validate="one_to_one").set_index("timestamp").sort_index(kind="mergesort").dropna(subset=["return_168h_rank"])
    events = causal.CausalFundingEvents(rates)
    sim = causal.simulate(s, prices, events, frozen.START, frozen.END)
    grid = pd.date_range(frozen.START, frozen.END, freq="h", inclusive="left", name="timestamp")
    alone = causal.run_targets(dataclasses.replace(sim.decisions, blended=sim.decisions.sized), prices, events, grid)
    return sim, alone, grid


def stage_final26():
    from research.tcn_l24_final_2026 import backtest as frozen
    from research.tcn_l24_final_2026 import evaluate_causal_execution as ev

    if not (C.ART / "SELECTION.json").is_file():
        raise RuntimeError("selection must be frozen first")
    out = EVAL / "final_2026"
    out.mkdir(parents=True, exist_ok=False)
    runs = {f"{v}_s{k}": d / "predictions.parquet" for (v, k), d in sorted(run_dirs("final").items())}
    runs = {"EXISTING_FINAL_A_1735": C.FINAL_ART / "tcn_2026_predictions.parquet", **runs}
    panel = frozen.panel()
    market = frozen.Market(frozen.PERP, frozen.FUND, frozen.END)
    symbols = sorted(set().union(*(set(pd.read_parquet(p, columns=["symbol"]).symbol) for p in runs.values())))
    prices, _, rates = ev.market_inputs(symbols, market)
    labels = labels_2026()
    original = pd.read_parquet(frozen.OUT / "_work/daily_returns.parquet").set_index("date")
    original.index = pd.DatetimeIndex(original.index).as_unit("ns")
    trend = original.B_trend
    summary, daily_rows, ics = {}, [], []
    for tag, path in runs.items():
        pred = pd.read_parquet(path)
        q = pred[pred.timestamp >= frozen.START].merge(labels, on=["timestamp", "symbol"], how="left", validate="one_to_one")
        ic = spearman_by_timestamp(q, "score_TCN_L24", "execution_72h")
        spread = quintile_spread(q, "score_TCN_L24", "execution_72h")
        ics.append(ic.assign(spread=spread.reindex(ic.index)).reset_index().assign(tag=tag))
        sim, alone, grid = final_sim(pred, prices, rates, panel)
        rec = dict(predictive=dict(**ic_summary(ic.ic), spread_mean=float(spread.mean()),
                                   labelled_rows=int(np.isfinite(q.execution_72h).sum())), layers={})
        for layer, dec, book in (("SLEEVE", sim.decisions, sim.book), ("STANDALONE", sim.decisions, alone)):
            d = book.ledger.net_return.resample("D").sum()
            d.index = pd.DatetimeIndex(d.index).as_unit("ns")
            rec["layers"][layer] = dict(metrics=daily_metrics(d), trading=trading(dec, book, grid, 304))
            daily_rows.append(pd.DataFrame(dict(tag=tag, layer=layer, date=d.index, net=d.to_numpy())))
            if layer == "SLEEVE":
                prod = WA * d + WB * trend.reindex(d.index).to_numpy()
                rec["layers"]["PRODUCT"] = dict(metrics=daily_metrics(prod))
                daily_rows.append(pd.DataFrame(dict(tag=tag, layer="PRODUCT", date=prod.index, net=prod.to_numpy())))
        if tag == "EXISTING_FINAL_A_1735":
            arch = pd.read_parquet(C.MAIN / "artifacts/TCN_L24_CAUSAL_EXECUTION_V1/causal_tcn/ledger.parquet")
            mine = sim.book.ledger[arch.columns]
            rec["regression_vs_archived_V1_ledger_max_abs"] = float(np.nanmax(np.abs(arch.to_numpy(float) - mine.to_numpy(float))))
            rec["regression_index_equal"] = bool(arch.index.equals(mine.index))
        summary[tag] = rec
        print(tag, round(rec["predictive"]["mean_ic"], 5), round(rec["layers"]["SLEEVE"]["metrics"]["sharpe"], 3), flush=True)
    C.save_parquet(out / "daily_returns.parquet", pd.concat(daily_rows, ignore_index=True))
    C.save_parquet(out / "ic_by_timestamp.parquet", pd.concat(ics, ignore_index=True))
    C.write_json(out / "final_2026_summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predictive", "economic", "select", "final26"])
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.stage != "final26":
        freeze = C.read_json(C.ART / "EVALUATION_FREEZE.json")
        for path, digest in freeze["code_sha256"].items():
            if C.sha(C.MAIN / path) != digest:
                raise ValueError(f"evaluation code changed after freeze: {path}")
    {"predictive": lambda: stage_predictive(a.workers), "economic": lambda: stage_economic(a.workers),
     "select": stage_select, "final26": stage_final26}[a.stage]()


if __name__ == "__main__":
    main()
