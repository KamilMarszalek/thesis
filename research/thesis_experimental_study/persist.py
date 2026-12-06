"""PERSIST-1: causal test of the rank-persistence hypothesis (followup/PERSISTENCE_TEST_PROTOCOL.md).

Exploratory, CV folds w0-w5 only (no 2026 data).  Sources are the phase-7 sources of TCN_REF_F0 (5 seeds) and
CAND_GRU (T folds: phase-5 runs, 3 seeds at E*; K folds: 5 seeds); scores are transformed causally and pushed through
the frozen TCN_L24_CAUSAL_EXECUTION_V1 composition of econ.py (persistence 72 h, delay 0, budget x1, cost 15 bps).
Frozen study modules are not modified; the simulation repeats econ.simulate and additionally keeps the mechanism
columns tracking_error, desired_turnover and alpha of the hourly ledger.

Transforms (protocol section 4), applied per (source, fold, seed) on the fold OOF prediction frame; computed on the
(symbol, timestamp)-sorted copy and written back in the original row order:

  Z           cross-sectional z-score, ddof 1; std 0 (or undefined for a single-name hour) -> 1
  SMOOTH(h)   per-symbol EMA of z, a = 1 - 2^(-1/h), restarting whenever the previous row of the symbol is not
              exactly t - 1 h; re-z
  INNOV(b)    z + b (z_t - z_{t-24 h}) with the same symbol exactly 24 h earlier in the fold; missing -> 0; re-z
  NOISE(s)    z + s eps, eps ~ N(0, 1) per row, PCG64(20261206 + 100 fold + seed index), drawn in sorted order; re-z
  RAW         untransformed scores (equivalence gate only)

python -m research.thesis_experimental_study.persist gate
python -m research.thesis_experimental_study.persist simulate [workers]
python -m research.thesis_experimental_study.persist analyse
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C

OUT = C.ART / "followup" / "persist"
CACHE = OUT / "cache"
FOLDS = (0, 1, 2, 3, 4, 5)
MODELS = ("TCN_REF_F0", "CAND_GRU")
LAYERS = ("STANDALONE", "SLEEVE")
VARIANTS = ("Z", "SMOOTH6", "SMOOTH24", "SMOOTH72", "INNOV0.5", "INNOV1", "INNOV2", "NOISE0.5", "NOISE1", "NOISE2")
NOISE_SEED = 20261206
HOUR = pd.Timedelta(hours=1)
LAG = pd.Timedelta(hours=24)
LEDGER_COLS = ["price", "funding", "cost", "traded", "gross", "net", "net_return", "funding_unknown_gross",
               "tracking_error", "desired_turnover", "alpha"]


# ------------------------------------------------------------------ transforms


def parse(variant):
    for k in ("SMOOTH", "INNOV", "NOISE"):
        if variant.startswith(k):
            return k, float(variant[len(k):])
    if variant in ("Z", "RAW"):
        return variant, None
    raise KeyError(variant)


def zscore(score, timestamp):
    s = pd.Series(np.asarray(score, dtype=np.float64))
    g = s.groupby(np.asarray(timestamp))
    sd = g.transform("std").fillna(0.0).replace(0.0, 1.0)
    return ((s - g.transform("mean")) / sd).to_numpy()


def transform(frame, variant, fold, seed_index):
    """Transformed copy of a prediction frame (timestamp, symbol, score, ...); row order and keys unchanged."""
    kind, par = parse(variant)
    out = frame.copy()
    if kind == "RAW":
        return out
    order = np.lexsort((frame.timestamp.to_numpy(), frame.symbol.to_numpy()))
    srt = frame.iloc[order][["timestamp", "symbol"]].reset_index(drop=True)
    if srt.duplicated().any():
        raise AssertionError("duplicate (symbol, timestamp) keys")
    ts = srt.timestamp.to_numpy()
    z = zscore(frame.score.to_numpy()[order], ts)
    if kind == "SMOOTH":
        a = 1.0 - 2.0 ** (-1.0 / par)
        same = srt.symbol.eq(srt.symbol.shift())
        contiguous = same & srt.timestamp.sub(srt.timestamp.shift()).eq(HOUR)
        segment = (~contiguous).cumsum().to_numpy()
        m = pd.Series(z).groupby(segment).transform(lambda x: x.ewm(alpha=a, adjust=False).mean()).to_numpy()
        z = zscore(m, ts)
    elif kind == "INNOV":
        cur = pd.DataFrame(dict(symbol=srt.symbol, timestamp=srt.timestamp, z=z))
        lag = cur.assign(timestamp=cur.timestamp + LAG).rename(columns={"z": "z_lag"})
        j = cur.merge(lag, on=["symbol", "timestamp"], how="left", validate="one_to_one")
        diff = (j.z - j.z_lag).fillna(0.0).to_numpy()
        z = zscore(z + par * diff, ts)
    elif kind == "NOISE":
        rng = np.random.Generator(np.random.PCG64(NOISE_SEED + 100 * int(fold) + int(seed_index)))
        z = zscore(z + par * rng.standard_normal(len(z)), ts)
    back = np.empty_like(z)
    back[order] = z
    out["score"] = back
    return out


# ------------------------------------------------------------------ per-job evaluation


def sources(model, w):
    from research.thesis_experimental_study import phase7

    return phase7.sources(model, w)


def jobs(variants=VARIANTS):
    return [(m, w, k, s, v) for m in MODELS for w in FOLDS for k, s in sources(m, w) for v in variants]


def _tag(model, w, k, v):
    return f"{model}__s{k}__{v}__w{w}"


def persistence_hourly(p, lag=24):
    """Per-hour Pearson correlation of cross-sectional pct ranks at t and t - lag (compare.persistence definition)."""
    p = p[["timestamp", "symbol", "score"]].copy()
    p["r"] = p.groupby("timestamp").score.rank(pct=True)
    q = p.assign(timestamp=p.timestamp + pd.Timedelta(hours=lag))[["timestamp", "symbol", "r"]]
    m = p.merge(q, on=["timestamp", "symbol"], suffixes=("", "_lag"))
    return m.groupby("timestamp")[["r", "r_lag"]].corr().xs("r", level=1)["r_lag"]


def simulate_frame(pred, w):
    """econ.simulate for an in-memory prediction frame (delay 0, budget x1, window 72), with mechanism columns."""
    from research.thesis_experimental_study import econ
    from research.thesis_experimental_study import evaluate as E
    from research.tcn_input_ablation import evaluate as AE
    from research.tcn_l24_final_2026 import causal_execution as causal

    E.guard([w])
    lo, hi = AE.fold_bounds(w)
    mk = E.market(w)
    pred = pred.rename(columns={"score": "score_TCN_L24"})
    p = pred[(pred.timestamp >= lo) & (pred.timestamp < hi)]
    scored, _ = AE.scored_frame(p, mk["panel"], causal.PRED)
    prices = mk["prices"]
    events = causal.CausalFundingEvents(mk["funding"])
    grid = pd.date_range(lo, hi, freq="h", inclusive="left", name="timestamp")
    dec = econ._decisions(scored[scored.index + causal.HOUR < hi], lo, prices, 72)
    frames = []
    for layer in LAYERS:
        weights = {"STANDALONE": dec.sized, "SLEEVE": dec.blended}[layer]
        led = econ._book(weights, prices, events, grid, 0, 1.0).ledger
        f = led[LEDGER_COLS].copy()
        f["layer"] = layer
        frames.append(f.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["window"] = w
    return out


def run_job(job):
    """Ledger + per-hour IC/persistence for one (model, fold, seed, variant); cached (exclusive create)."""
    from research.thesis_experimental_study import evaluate as E

    m, w, k, s, v = job
    led_p, prd_p = CACHE / f"{_tag(m, w, k, v)}__ledger.parquet", CACHE / f"{_tag(m, w, k, v)}__hourly.parquet"
    if not (led_p.is_file() and prd_p.is_file()):
        p = transform(E.predictions(s, w), v, w, k)
        if not prd_p.is_file():
            tab = E.per_timestamp(p)[["timestamp", "window", "n", "ic"]]
            pers = persistence_hourly(p).rename("persistence")
            tab = tab.merge(pers.reset_index(), on="timestamp", how="outer")
            C.save_parquet(prd_p, tab)
        if not led_p.is_file():
            C.save_parquet(led_p, simulate_frame(p, w))
    return job[:3] + (v,)


# ------------------------------------------------------------------ gate


def gate():
    """RAW scores through simulate_frame must reproduce the phase-7 BASE ledgers exactly (protocol section 6)."""
    from research.thesis_experimental_study import econ
    from research.thesis_experimental_study import evaluate as E

    checks = []
    for m, w in (("TCN_REF_F0", 0), ("CAND_GRU", 3)):
        k, s = sources(m, w)[0]
        new = simulate_frame(transform(E.predictions(s, w), "RAW", w, k), w)
        old = econ.simulate(s, w, layers=("STANDALONE", "SLEEVE", "B3_ONLY"))
        for layer in LAYERS:
            a = econ.daily(new, layer)
            b = econ.daily(old, layer)
            hn = new[new.layer == layer].set_index("timestamp")
            ho = old[old.layer == layer].set_index("timestamp")
            cols = [c for c in ho.columns if c in hn.columns and c not in ("layer", "window")]
            checks.append(dict(model=m, fold=w, seed=k, layer=layer, days=len(a),
                               daily_max_abs_diff=float((a - b).abs().max()), index_equal=bool(a.index.equals(b.index)),
                               hourly_index_equal=bool(np.array_equal(pd.DatetimeIndex(hn.index).as_unit("ns").asi8,
                                                                      pd.DatetimeIndex(ho.index).as_unit("ns").asi8)),
                               hourly_columns_equal=bool(np.array_equal(hn[cols].to_numpy(), ho[cols].to_numpy()))))
    ok = all(c["daily_max_abs_diff"] == 0.0 and c["index_equal"] and c["hourly_index_equal"] and c["hourly_columns_equal"]
             for c in checks)
    rec = dict(gate="PASS" if ok else "FAIL", checks=checks)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "persist_gate.json").open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    if not ok:
        raise SystemExit("equivalence gate FAILED")


def simulate(workers=6):
    from research.thesis_experimental_study import evaluate as E

    if json.loads((OUT / "persist_gate.json").read_text(encoding="utf-8"))["gate"] != "PASS":
        raise SystemExit("gate not passed")
    for w in FOLDS:
        E.market(w)
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = jobs()
    print(f"{len(todo)} simulations, {workers} workers", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 20 == 0:
                print(done, flush=True)
    print("simulated", done, flush=True)


# ------------------------------------------------------------------ analysis


def _load(model, v):
    """Seed-averaged per-fold daily returns per layer, per-fold mechanism means, IC and persistence."""
    from research.thesis_experimental_study import econ

    daily, mech, ic, pers = {}, [], {}, {}
    for w in FOLDS:
        per_layer, ics, ps = {l: [] for l in LAYERS}, [], []
        for k, _ in sources(model, w):
            led = pd.read_parquet(CACHE / f"{_tag(model, w, k, v)}__ledger.parquet")
            hr = pd.read_parquet(CACHE / f"{_tag(model, w, k, v)}__hourly.parquet")
            for layer in LAYERS:
                per_layer[layer].append(econ.daily(led, layer))
                h = led[led.layer == layer]
                mech.append(dict(window=w, seed=k, layer=layer, tracking_error=float(h.tracking_error.mean()),
                                 alpha=float(h.alpha.mean()), binding_share=float((h.alpha < 1.0 - 1e-12).mean()),
                                 gross=float(h.gross.mean()), turnover_per_year=float(h.traded.mean() * 24 * 365)))
            ics.append(hr.set_index("timestamp").ic)
            ps.append(float(hr.persistence.mean()))
        for layer in LAYERS:
            daily[(layer, w)] = pd.concat(per_layer[layer], axis=1).mean(axis=1)
        daily[("PRODUCT", w)] = econ.product(daily[("SLEEVE", w)])
        ic[w] = pd.concat(ics, axis=1).mean(axis=1)
        pers[w] = ps
    return daily, pd.DataFrame(mech), ic, pers


def _sharpe(r):
    from research.thesis_experimental_study import evaluate as E

    return E.sharpe(r)


def analyse():
    from research.thesis_experimental_study import econ
    from research.thesis_experimental_study import evaluate as E

    rows, data = [], {}
    for m in MODELS:
        for v in VARIANTS:
            daily, mech, ic, pers = _load(m, v)
            data[(m, v)] = daily
            for split, folds in (("ALL", FOLDS),) + tuple((f"w{w}", (w,)) for w in FOLDS):
                r = dict(model=m, variant=v, split=split, persistence=float(np.mean(sum((pers[w] for w in folds), []))),
                         ic=float(pd.concat([ic[w] for w in folds]).mean()))
                for layer in ("STANDALONE", "SLEEVE", "PRODUCT"):
                    d = pd.concat([daily[(layer, w)] for w in folds])
                    met = econ.summary(d)
                    r[f"sharpe_{layer}"] = met["sharpe"]
                    r[f"ann_return_{layer}"] = met["ann_arith"]
                    r[f"max_dd_{layer}"] = met["max_dd_additive"]
                mm = mech[mech.window.isin(folds)].groupby("layer")[["tracking_error", "alpha", "binding_share", "gross",
                                                                      "turnover_per_year"]].mean()
                for layer in LAYERS:
                    for c in mm.columns:
                        r[f"{c}_{layer}"] = float(mm.loc[layer, c])
                rows.append(r)
        print("loaded", m, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "PERSISTENCE_RESULTS.csv", index=False)
    pooled = table[table.split == "ALL"].set_index(["model", "variant"])

    def sh(m, v):
        return float(pooled.loc[(m, v), "sharpe_SLEEVE"])

    def pe(m, v):
        return float(pooled.loc[(m, v), "persistence"])

    # P1: smoothing TCN_REF lowers SLEEVE Sharpe, persistence rises
    seq = ["Z", "SMOOTH6", "SMOOTH24", "SMOOTH72"]
    steps = [sh("TCN_REF_F0", a) > sh("TCN_REF_F0", b) for a, b in zip(seq, seq[1:])]
    p1 = dict(sharpe={v: sh("TCN_REF_F0", v) for v in seq}, persistence={v: pe("TCN_REF_F0", v) for v in seq},
              z_gt_smooth72=sh("TCN_REF_F0", "Z") > sh("TCN_REF_F0", "SMOOTH72"), monotone_steps=int(sum(steps)),
              persistence_rises=pe("TCN_REF_F0", "SMOOTH72") > pe("TCN_REF_F0", "Z"))
    p1["holds"] = bool(p1["z_gt_smooth72"] and p1["monotone_steps"] >= 2 and p1["persistence_rises"])
    # P2: innovation raises CAND_GRU SLEEVE Sharpe, persistence falls
    fold_sh = {w: (_sharpe(data[("CAND_GRU", "INNOV1")][("SLEEVE", w)]), _sharpe(data[("CAND_GRU", "Z")][("SLEEVE", w)]))
               for w in FOLDS}
    p2 = dict(sharpe=dict(Z=sh("CAND_GRU", "Z"), INNOV1=sh("CAND_GRU", "INNOV1")),
              persistence=dict(Z=pe("CAND_GRU", "Z"), INNOV1=pe("CAND_GRU", "INNOV1")),
              fold_sharpe={f"w{w}": dict(INNOV1=a, Z=b) for w, (a, b) in fold_sh.items()},
              folds_positive=int(sum(a > b for a, b in fold_sh.values())),
              persistence_falls=pe("CAND_GRU", "INNOV1") < pe("CAND_GRU", "Z"))
    p2["pooled_positive"] = p2["sharpe"]["INNOV1"] > p2["sharpe"]["Z"]
    p2["holds"] = bool(p2["pooled_positive"] and p2["folds_positive"] >= 4 and p2["persistence_falls"])
    bs = E.sharpe_diff_bootstrap([data[("CAND_GRU", "Z")][("SLEEVE", w)].to_numpy() for w in FOLDS],
                                 [data[("CAND_GRU", "INNOV1")][("SLEEVE", w)].to_numpy() for w in FOLDS])
    p2["ci_innov1_minus_z"] = dict(sharpe_difference=bs["sharpe_difference"], ci95=list(bs["sharpe_difference_ci95"]))
    # descriptive CIs for every variant vs Z (both models), SLEEVE
    cis = []
    for m in MODELS:
        for v in VARIANTS[1:]:
            b = E.sharpe_diff_bootstrap([data[(m, "Z")][("SLEEVE", w)].to_numpy() for w in FOLDS],
                                        [data[(m, v)][("SLEEVE", w)].to_numpy() for w in FOLDS])
            cis.append(dict(model=m, variant=v, versus="Z", layer="SLEEVE", sharpe_difference=b["sharpe_difference"],
                            ci_low=b["sharpe_difference_ci95"][0], ci_high=b["sharpe_difference_ci95"][1]))
    pd.DataFrame(cis).to_csv(OUT / "persist_sharpe_difference_ci.csv", index=False)
    # P3: INNOV vs NOISE at matched persistence (CAND_GRU; Z is the common zero point of both curves)
    nx = [("Z", pe("CAND_GRU", "Z"))] + [(f"NOISE{s:g}", pe("CAND_GRU", f"NOISE{s:g}")) for s in (0.5, 1, 2)]
    xs = np.array([x for _, x in nx])
    ys = np.array([sh("CAND_GRU", v) for v, _ in nx])
    o = np.argsort(xs)
    p3 = {}
    for b in ("0.5", "1", "2"):
        x, y = pe("CAND_GRU", f"INNOV{b}"), sh("CAND_GRU", f"INNOV{b}")
        inside = xs.min() <= x <= xs.max()
        yn = float(np.interp(x, xs[o], ys[o])) if inside else None
        p3[f"INNOV{b}"] = dict(persistence=x, sharpe=y, noise_sharpe_interpolated=yn,
                               innov_higher=(y > yn) if inside else None)
    evaluated = [r["innov_higher"] for r in p3.values() if r["innov_higher"] is not None]
    p3_summary = dict(points=p3, evaluated=len(evaluated), innov_higher=int(sum(evaluated)))
    # verdict (protocol section 7)
    if p1["holds"] and p2["holds"]:
        verdict = "SUPPORTED" if p2["ci_innov1_minus_z"]["ci95"][0] > 0 else "PARTIAL"
    else:
        verdict = "NOT SUPPORTED"
    beta_star = None
    if verdict == "SUPPORTED":
        cand = sorted(((sh("CAND_GRU", f"INNOV{b:g}"), b) for b in (0.5, 1.0, 2.0)), key=lambda t: -t[0])
        best = cand[0][0]
        beta_star = min(b for s_, b in cand if s_ >= best - 0.02)
    rec = dict(protocol="PERSIST-1", status="exploratory (CV folds w0-w5 already seen; no 2026 data)", verdict=verdict,
               P1=p1, P2=p2, P3=p3_summary, beta_star=beta_star,
               forward_shadow_arm=(f"CAND_GRU_ENS5 INNOV({beta_star:g})" if beta_star is not None else None),
               mechanism=pooled[[c for c in pooled.columns if c.split("_")[0] in ("tracking", "alpha", "binding")]]
               .reset_index().to_dict(orient="records"))
    with (OUT / "persist_verdict.json").open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=float)
    print(json.dumps(dict(verdict=verdict, P1=p1["holds"], P2=p2["holds"], ci=p2["ci_innov1_minus_z"], beta_star=beta_star),
                     indent=1, default=float))


def main():
    cmd = sys.argv[1]
    if cmd == "gate":
        gate()
    elif cmd == "simulate":
        simulate(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()
