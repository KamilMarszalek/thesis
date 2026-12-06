"""MODEL_COMPARISON_RESULTS.csv, PREDICTIVE_RESULTS.csv and two exploratory K analyses (no decisions):

  * the best economic solution on K (PRODUCT Sharpe) vs TCN_REF_F0 with the paired 20-day block CI (protocol: descriptive);
  * score persistence diagnostic: mean hourly cross-sectional Spearman between scores at t and t-24 h per group,
    set against K IC and SLEEVE Sharpe (explains the IC/economics divergence; exploratory).

python -m research.thesis_experimental_study.compare
"""

import json

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import evaluate as E
from research.thesis_experimental_study import confirm as CF

A = C.ART / "analysis"
K = (3, 4, 5)


def _j(p):
    return json.loads(p.read_text(encoding="utf-8"))


def comparison():
    conf = _j(A / "phase8_confirmation.json")
    fr = _j(E.CANDIDATES_FROZEN)
    tests = {t["name"]: t for t in conf["final_decision"]["tests"]}
    sf = conf["second_family"]["tests"]
    rows = []
    for name, v in conf["summary"].items():
        g = fr["groups"][name]
        b = (v.get("vs_ref") or {}).get("boot", {})
        sh = v["sharpe"]
        r = dict(group=name, role=v["role"], family=v["family"], parameters=v["parameters"],
                 representation=g.get("representation"), length=g.get("length"), loss=g.get("loss"), E_star=g.get("E_star"),
                 seeds=len(g["sources"]), t_ic=v.get("t_ic"), k_ic=v["k_ic"],
                 **{f"k_ic_w{w}": x for w, x in zip(K, v["fold_ic"])},
                 icir_hourly=v["ic_summary"]["icir_hourly"], positive_fraction=v["ic_summary"]["positive_fraction"],
                 **{f"sharpe_{l}": sh[l] for l in ("STANDALONE", "SLEEVE", "PRODUCT")},
                 **{f"sharpe_{l}_seed_sd": float(np.std(sh[f"{l}_seeds"], ddof=1)) if len(sh[f"{l}_seeds"]) > 1 else np.nan
                    for l in ("STANDALONE", "SLEEVE", "PRODUCT")},
                 d_ic_vs_ref=b.get("mean"), d_ic_ci_low=b.get("lower"), d_ic_ci_high=b.get("upper"), d_ic_p_le_0=b.get("p_le_0"),
                 d_ic_folds_positive=int(sum(x > 0 for x in (v.get("vs_ref") or {}).get("fold_d_ic", []))) if v.get("vs_ref") else None,
                 sharpe_SLEEVE_minus_ref=sh["SLEEVE"] - conf["summary"]["TCN_REF_F0"]["sharpe"]["SLEEVE"])
        if name in tests:
            t = tests[name]
            r.update(final_decision_test=t["test"], holm_p=t["holm_p"], sharpe_guard=t["sharpe_guard"], qualifies=t["qualifies"])
        if name in sf:
            r.update(second_family_vs=f"{conf['second_family']['deep']} vs {name}", second_family_holm_p=sf[name]["holm_p"],
                     second_family_superior=sf[name]["superior"])
        r["status"] = "exploratory" if name not in tests and name not in sf and name != "TCN_REF_F0" else "confirmatory"
        rows.append(r)
    return pd.DataFrame(rows)


def predictive_table():
    fr = _j(E.CANDIDATES_FROZEN)
    rows = []
    for name, g in fr["groups"].items():
        for k, s in enumerate(g["sources"]):
            tab = E.predictive(s, list(K))
            for w, gg in list(tab.groupby("window")) + [("K", tab)]:
                rows.append(dict(group=name, seed=k, fold=w, **E.ic_summary(gg.ic), spread_q5_q1=float(gg.spread.mean()),
                                 top_excess=float(gg.top_excess.mean()), bottom_excess=float(gg.bottom_excess.mean()),
                                 tail_ic=float(gg.tail_ic.mean())))
    return pd.DataFrame(rows)


def best_economic(comp):
    best = comp.sort_values("sharpe_PRODUCT", ascending=False).iloc[0]["group"]
    fr = _j(E.CANDIDATES_FROZEN)["groups"]
    out = {}
    for name in (best, "TCN_REF_F0"):
        per_fold = {}
        for s in fr[name]["sources"]:
            d, _ = E.economic(s, list(K))
            for w, g in d.groupby("window"):
                for layer, gl in g.groupby("layer"):
                    per_fold.setdefault((layer, w), []).append(gl.sort_values("date").set_index("date").net)
        out[name] = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in per_fold.items()}
    rec = dict(best_by_K_PRODUCT_sharpe=best, versus="TCN_REF_F0", note="descriptive; seed-averaged daily series", layers={})
    for layer in ("STANDALONE", "SLEEVE", "PRODUCT"):
        a = [out["TCN_REF_F0"][(layer, w)].to_numpy() for w in K]
        b = [out[best][(layer, w)].to_numpy() for w in K]
        bs = E.sharpe_diff_bootstrap(a, b)
        rec["layers"][layer] = dict(sharpe_difference=bs["sharpe_difference"], ci95=bs["sharpe_difference_ci95"],
                                    annual_return_difference=bs["annualized_mean_difference"],
                                    annual_return_difference_ci95=bs["annualized_mean_difference_ci95"])
    return rec


def persistence(lag=24):
    fr = _j(E.CANDIDATES_FROZEN)["groups"]
    rows = []
    for name, g in fr.items():
        vals = []
        for s in g["sources"]:
            for w in K:
                p = E.predictions(s, w)[["timestamp", "symbol", "score"]]
                p["r"] = p.groupby("timestamp").score.rank(pct=True)
                q = p.assign(timestamp=p.timestamp + pd.Timedelta(hours=lag))[["timestamp", "symbol", "r"]]
                m = p.merge(q, on=["timestamp", "symbol"], suffixes=("", "_lag"))
                c = m.groupby("timestamp")[["r", "r_lag"]].corr().xs("r", level=1)["r_lag"]
                vals.append(float(c.mean()))
        rows.append(dict(group=name, rank_autocorr_24h=float(np.mean(vals))))
    return pd.DataFrame(rows)


def main():
    comp = comparison()
    comp.to_csv(C.ART / "MODEL_COMPARISON_RESULTS.csv", index=False)
    predictive_table().to_csv(C.ART / "PREDICTIVE_RESULTS.csv", index=False)
    (A / "phase8_best_economic.json").write_text(json.dumps(best_economic(comp), indent=1), encoding="utf-8")
    pers = persistence().merge(comp[["group", "k_ic", "sharpe_SLEEVE", "sharpe_PRODUCT"]], on="group")
    pers.to_csv(A / "phase8_score_persistence.csv", index=False)
    print(pers.sort_values("rank_autocorr_24h").to_string(index=False))
    print("corr(persistence, SLEEVE)", round(pers.rank_autocorr_24h.corr(pers.sharpe_SLEEVE, method="spearman"), 3),
          "corr(IC, SLEEVE)", round(pers.k_ic.corr(pers.sharpe_SLEEVE, method="spearman"), 3))


if __name__ == "__main__":
    main()
