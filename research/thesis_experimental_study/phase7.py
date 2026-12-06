"""Phase 7: component and sensitivity economics (protocol section 6, "Faza 7").

Models: the recommended model of phase 8 (analysis/phase8_confirmation.json), TCN_REF_F0 and RIDGE_BEST,
on every CV fold w0-w5 with the frozen simulator compositions of econ.py (verified bit-equal to the frozen
STANDALONE/SLEEVE layers, see RESEARCH_PROGRESS.md).  T folds of a candidate group use its phase-5 runs
(3 seeds, epoch E*); K folds use its K runs (5 seeds).  Variants fixed in advance:

  BASE   persistence 72 h, delay 0, budget x1     layers STANDALONE, SLEEVE, B3_ONLY (+PRODUCT, TREND_ONLY)
  RAW    persistence window 1 h (SIGNAL_RAW)      layers STANDALONE (=SIGNAL_RAW), SLEEVE (=SLEEVE_RAW)
  D1/D2/D6  extra execution delay 1/2/6 h          layers STANDALONE, SLEEVE (+PRODUCT)
  B0.5/B2   turnover budget x0.5 / x2              layers STANDALONE, SLEEVE (+PRODUCT)
Costs {0, 7.5, 15, 22.5, 30, 45} bps one-way are re-priced exactly from the hourly ledgers for BASE and RAW.

python -m research.thesis_experimental_study.phase7 simulate [workers]   # cache all ledgers
python -m research.thesis_experimental_study.phase7 analyse
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import econ
from research.thesis_experimental_study import evaluate as E

A = C.ART / "analysis"
FOLDS = (0, 1, 2, 3, 4, 5)
T, K = (0, 1, 2), (3, 4, 5)
VARIANTS = {
    "BASE": dict(window=72, delay=0, budget_mult=1.0, layers=("STANDALONE", "SLEEVE", "B3_ONLY")),
    "RAW": dict(window=1, delay=0, budget_mult=1.0, layers=("STANDALONE", "SLEEVE")),
    "D1": dict(window=72, delay=1, budget_mult=1.0, layers=("STANDALONE", "SLEEVE")),
    "D2": dict(window=72, delay=2, budget_mult=1.0, layers=("STANDALONE", "SLEEVE")),
    "D6": dict(window=72, delay=6, budget_mult=1.0, layers=("STANDALONE", "SLEEVE")),
    "B0.5": dict(window=72, delay=0, budget_mult=0.5, layers=("STANDALONE", "SLEEVE")),
    "B2": dict(window=72, delay=0, budget_mult=2.0, layers=("STANDALONE", "SLEEVE")),
}
COST_VARIANTS = ("BASE", "RAW")


def frozen():
    return json.loads(E.CANDIDATES_FROZEN.read_text(encoding="utf-8"))


def models():
    """Recommended model, TCN_REF_F0, RIDGE_BEST; when the recommendation is TCN_REF_F0 itself, the deep candidate of
    the second test family (higher T-IC) is added for information (documented deviation: protocol names three roles)."""
    conf = json.loads((A / "phase8_confirmation.json").read_text(encoding="utf-8"))
    rec = conf["final_decision"]["recommended"]
    out = [rec] + [m for m in ("TCN_REF_F0", "RIDGE_BEST") if m != rec]
    if rec == "TCN_REF_F0":
        out.append(conf["second_family"]["deep"])
    return rec, out


def sources(group, w):
    """Seed-indexed sources of a group on fold w."""
    g = frozen()["groups"][group]
    if w in K or g["role"] != "candidate":
        return list(enumerate(g["sources"]))
    p5 = json.loads((A / "phase5_selection.json").read_text(encoding="utf-8"))[g["family"]]["candidate"]
    if p5["E_star"] != g["E_star"]:
        raise AssertionError("candidate E* mismatch")
    return [(k, dict(kind="run", run_id=r, epoch=int(g["E_star"]))) for k, r in enumerate(p5["runs"])]


def jobs(only=None):
    ms = only or models()[1]
    out = []
    for m in ms:
        for w in FOLDS:
            for k, s in sources(m, w):
                for v in VARIANTS:
                    out.append((m, w, k, s, v))
    return out


def _run(job):
    m, w, k, s, v = job
    p = VARIANTS[v]
    econ.simulate(s, w, delay=p["delay"], budget_mult=p["budget_mult"], window=p["window"], layers=p["layers"])
    return job[:3] + (v,)


def simulate(workers=4, only=None):
    for w in FOLDS:  # warm the per-fold market cache serially (exclusive create)
        E.market(w)
    todo = jobs(only)
    print(f"{len(todo)} simulations, {workers} workers", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run, j) for j in todo]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 20 == 0:
                print(done, flush=True)
    print("simulated", done)


# ------------------------------------------------------------------ analysis


def _metrics(r, hourly=None):
    m = econ.summary(r)
    rec = dict(days=m["days"], sharpe=m["sharpe"], ann_return=m["ann_arith"], ann_vol=m["ann_vol"],
               total_return_additive=m["total_additive"], max_dd_additive=m["max_dd_additive"], sortino=m["sortino"],
               calmar=m["ann_arith"] / abs(m["max_dd_additive"]) if m["max_dd_additive"] < 0 else np.nan,
               hit_rate=m["hit_rate"], cagr_compounded_curve=m["cagr_fixed"],
               return_at_10pct_vol=m["sharpe"] * 0.10)
    if hourly is not None:
        rec.update(mean_gross_exposure=float(hourly.gross.mean()), mean_net_exposure=float(hourly.net.mean()),
                   turnover_per_year=float(hourly.traded.mean() * 24 * 365))
    return rec


def _hourly(s, w, v):
    p = VARIANTS[v]
    return econ.simulate(s, w, delay=p["delay"], budget_mult=p["budget_mult"], window=p["window"], layers=p["layers"])


def _series(m, v, layer, cost, folds):
    """{seed: {fold: daily}} and {seed: {fold: hourly}} for one model/variant/layer."""
    by_seed, hourly = {}, {}
    for w in folds:
        for k, s in sources(m, w):
            h = _hourly(s, w, v)
            base_layer = "SLEEVE" if layer == "PRODUCT" else layer
            d = econ.daily(h, base_layer, cost)
            if layer == "PRODUCT":
                d = econ.product(d)
            by_seed.setdefault(k, {})[w] = d
            hourly.setdefault(k, {})[w] = h[h.layer == base_layer]
    return by_seed, hourly


def _row(m, v, layer, cost, split, folds):
    by_seed, hourly = _series(m, v, layer, cost, folds)
    per_seed = []
    for k, d in by_seed.items():
        if set(d) != set(folds):
            continue
        r = pd.concat([d[w] for w in folds])
        per_seed.append(_metrics(r, pd.concat([hourly[k][w] for w in folds]) if layer != "PRODUCT" else None))
    mean_daily = pd.concat({k: pd.concat([d[w] for w in folds if w in d]) for k, d in by_seed.items()}, axis=1).mean(axis=1)
    agg = _metrics(mean_daily)
    row = dict(model=m, variant=v, layer=layer, cost_bps=cost, split=split, seeds=len(per_seed))
    row.update({f"seedavg_{k}": val for k, val in agg.items()})
    ps = pd.DataFrame(per_seed)
    for c in ps.columns:
        row[f"{c}_seed_mean"] = float(ps[c].mean())
    row["sharpe_seed_sd"] = float(ps["sharpe"].std(ddof=1)) if len(ps) > 1 else np.nan
    return row, {w: pd.concat({k: d[w] for k, d in by_seed.items() if w in d}, axis=1).mean(axis=1) for w in folds}


def analyse():
    rec, ms = models()
    rows, fold_series = [], {}
    splits = dict(T=T, K=K, ALL=FOLDS)
    for m in ms:
        for v, p in VARIANTS.items():
            layers = list(p["layers"]) + ["PRODUCT"]
            costs = econ.COSTS_BPS if v in COST_VARIANTS else (15.0,)
            for layer in layers:
                for cost in costs:
                    for sp, folds in splits.items():
                        row, fs = _row(m, v, layer, cost, sp, folds)
                        rows.append(row)
                        if sp == "ALL" and cost == 15.0:
                            fold_series[(m, v, layer)] = fs
        print("done", m, flush=True)
    # TREND alone (model independent) on each split
    t = E.trend_daily()
    for sp, folds in splits.items():
        idx = pd.concat([fold_series[(ms[0], "BASE", "SLEEVE")][w] for w in folds]).index
        r = t.reindex(pd.DatetimeIndex(idx).as_unit("ns"))
        row = dict(model="TREND", variant="BASE", layer="TREND_ONLY", cost_bps=15.0, split=sp, seeds=1)
        row.update({f"seedavg_{k}": val for k, val in _metrics(r).items()})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(C.ART / "ECONOMIC_RESULTS.csv", index=False)
    # paired Sharpe-difference CIs (seed-averaged daily, per fold blocks) vs TCN_REF_F0, descriptive
    cis = []
    for m in ms:
        if m == "TCN_REF_F0":
            continue
        for layer in ("STANDALONE", "SLEEVE", "PRODUCT"):
            for sp, folds in splits.items():
                a = [fold_series[("TCN_REF_F0", "BASE", layer)][w].to_numpy() for w in folds]
                b = [fold_series[(m, "BASE", layer)][w].to_numpy() for w in folds]
                bs = E.sharpe_diff_bootstrap(a, b)
                cis.append(dict(model=m, versus="TCN_REF_F0", layer=layer, split=sp, sharpe_difference=bs["sharpe_difference"],
                                ci_low=bs["sharpe_difference_ci95"][0], ci_high=bs["sharpe_difference_ci95"][1],
                                annual_return_difference=bs["annualized_mean_difference"],
                                annual_return_difference_ci95=bs["annualized_mean_difference_ci95"]))
    pd.DataFrame(cis).to_csv(A / "phase7_sharpe_difference_ci.csv", index=False)
    # daily series for figures
    out = []
    for (m, v, layer), fs in fold_series.items():
        if v == "BASE":
            for w, s in fs.items():
                out.append(pd.DataFrame(dict(model=m, layer=layer, window=w, date=s.index, net=s.to_numpy())))
    C.save_parquet(A / "phase7_daily_base.parquet", pd.concat(out, ignore_index=True))
    print(json.dumps(dict(recommended=rec, models=ms, rows=len(table)), indent=1))


def main():
    cmd = sys.argv[1]
    if cmd == "simulate":
        simulate(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()
