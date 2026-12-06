"""Phase 8: freeze the candidates, plan the confirmation runs, unblind K and apply final_decision.

  freeze   writes CANDIDATES_FROZEN.json (exclusive create) BEFORE any access to K = w3..w5:
           CAND per finalist (phase 5), best-of-budget configuration of every family (incl. LINEAR),
           controlled M configurations (P1), Ridge (best by T-IC + comparable sequence variant),
           momentum (best by T-IC), historical benchmarks, references TCN_REF_F0/F1, and the exact
           decision inputs (which candidates enter final_decision, how Sharpe/IC are aggregated).
           Writes specs + queue K_confirm (5 seeds, fixed E* on every K fold, cap 10 h, priority order).
  analyse  after the K runs: K predictive / economic tables, final_decision, second Holm family.

Nothing here changes the frozen rules in select.py; this module only assembles their inputs.
"""

import argparse
import json

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import evaluate as E
from research.thesis_experimental_study import orchestrate as O
from research.thesis_experimental_study import plan as P
from research.thesis_experimental_study import select as S

OUT = C.ART / "analysis"
K = C.CONFIRM_FOLDS
SEEDS = (0, 1, 2, 3, 4)


def fixed(e, folds):
    return dict(type="fixed", epochs={str(w): int(e) for w in folds})


def hist_epochs(folds):
    return dict(type="fixed", epochs={str(w): int(C.HIST_EPOCHS[w]) for w in folds})


def params(fam, model, rep="F1", length=24):
    return int(P.describe(fam, model, rep, length)["parameters"])


def _read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def freeze():
    if E.CANDIDATES_FROZEN.is_file():
        raise FileExistsError(E.CANDIDATES_FROZEN)
    p5, sl, scr = _read("phase5_selection.json"), _read("phase3_shortlist.json"), _read("phase3_screening.json")
    groups, jobs = {}, []

    # 1. finalist candidates (phase 5 choice), K runs at E*
    for fam, d in p5.items():
        c = d["candidate"]
        s = P.spec(fam, c["model"], representation=c["representation"], length=c["length"], loss=c["loss"], lr=c["lr"],
                   epochs=fixed(c["E_star"], K), folds=K, stage="STUDY", label=f"K confirmation CAND {fam}")
        ids = O.ensure(f"K_CAND_{fam}", s, SEEDS)
        groups[f"CAND_{fam}"] = dict(role="candidate", family=fam, model=c["model"], representation=c["representation"],
                                     length=c["length"], loss=c["loss"], lr=c["lr"], E_star=c["E_star"], t_ic=c["t_ic"],
                                     parameters=params(fam, c["model"], c["representation"], c["length"]),
                                     sources=[dict(kind="run", run_id=r) for r in ids])
        jobs.append(dict(kind="runs", runs=ids, group=f"CAND_{fam}"))

    # 2. best-of-budget of every family (screening budget), K runs at E*
    for fam, b in sorted(scr["best_of_budget"].items()):
        base = C.read_json(C.ART / "specs" / f"{b['runs'][0]}.json")
        s = P.spec(fam, base["model"], representation=base["representation"], length=base["length"], loss=base["loss"],
                   lr=base["lr"], epochs=fixed(b["E_star"], K), folds=K, stage="STUDY",
                   label=f"K confirmation best-of-budget {b['config']}")
        ids = O.ensure(f"K_BOB_{fam}", s, SEEDS)
        groups[f"BOB_{fam}"] = dict(role="best_of_budget", family=fam, config=b["config"], model=base["model"],
                                    representation="F1", length=24, loss="L3", lr=base["lr"], E_star=b["E_star"],
                                    t_ic=sl["families"][fam]["t_ic5"], parameters=params(fam, base["model"]),
                                    sources=[dict(kind="run", run_id=r) for r in ids])
        jobs.append(dict(kind="runs", runs=ids, group=f"BOB_{fam}"))

    # 3. controlled comparison (P1): M, lr 1e-3, historical epochs per fold
    for fam in ("LINEAR", "MLP", "LSTM", "GRU", "TCN", "TRANSFORMER"):
        base = C.read_json(C.ART / "specs" / f"P3_{fam}_M_lr1e-3_s0.json")
        s = P.spec(fam, base["model"], lr=1e-3, epochs=hist_epochs(K), folds=K, stage="STUDY",
                   label=f"K controlled comparison {fam} M lr1e-3 historical epochs")
        ids = O.ensure(f"K_CTRL_{fam}", s, SEEDS)
        groups[f"CTRL_{fam}"] = dict(role="controlled", family=fam, model=base["model"], lr=1e-3, E_star="historical",
                                     parameters=params(fam, base["model"]), sources=[dict(kind="run", run_id=r) for r in ids])
        jobs.append(dict(kind="runs", runs=ids, group=f"CTRL_{fam}"))

    # 4. linear / momentum / historical / references (already computed on all folds; K blinded so far)
    rv = sl["ridge"]
    best_ridge = rv["ridge"][rv["best_ridge"]]
    seq = max((v for v in rv["ridge"].values() if v["variant"] == "RIDGE_SEQ"), key=lambda v: v["t_ic"])
    def ridge_params(v):
        return int(C.read_json(C.RUNS / v / "w0" / "fold.json")["parameters"])

    for tag, v in (("RIDGE_BEST", best_ridge), ("RIDGE_SEQ", seq)):
        groups[tag] = dict(role="linear", family="RIDGE", variant=v["variant"], alpha=v["alpha"], t_ic=v["t_ic"],
                           parameters=ridge_params(v["variant"]),
                           sources=[dict(kind="ridge", variant=v["variant"], alpha=v["alpha"])])
    mom = rv["best_momentum"]
    groups["MOMENTUM"] = dict(role="momentum", family="MOMENTUM", channel=mom, t_ic=rv["momentum"][mom]["t_ic"], parameters=0,
                              sources=[dict(kind="momentum", channel=mom)])
    for h in ("RIDGE_XSEC6", "MLP_XSEC_DL1", "EXEC_RANK"):
        groups[f"HIST_{h}"] = dict(role="historical", family="HIST", sources=[dict(kind="hist", name=h)])
    tcn_m = P.FAMILY["TCN"]["M"]
    groups["TCN_REF_F0"] = dict(role="reference", family="TCN", model=tcn_m, representation="F0", E_star="historical",
                                parameters=params("TCN", tcn_m, "F0"),
                                sources=[dict(kind="ablation", variant="A", seed=k) for k in SEEDS])
    groups["TCN_REF_F1"] = dict(role="reference", family="TCN", model=tcn_m, representation="F1", E_star="historical",
                                parameters=params("TCN", tcn_m, "F1"),
                                sources=[dict(kind="ablation", variant="B", seed=k) for k in SEEDS])

    lin_name = "RIDGE_BEST" if best_ridge["t_ic"] >= sl["families"]["LINEAR"]["t_ic5"] else "BOB_LINEAR"
    cand_names = sorted(g for g in groups if g.startswith("CAND_"))
    best_deep = max(cand_names, key=lambda g: groups[g]["t_ic"])
    rec = dict(
        written_before_K_access=True, protocol_sha=C.read_json(C.ART / "PROTOCOL_FREEZE.json").get("protocol_json_sha256"),
        groups=groups,
        decision=dict(
            reference="TCN_REF_F0",
            final_decision_candidates=cand_names + [lin_name],
            final_decision_note="CAND per finalist + the best linear benchmark by T-IC (protocol: the linear model is kept "
                                "as a full candidate-benchmark in phase 8); select.final_decision unchanged",
            second_family=dict(deep=best_deep, versus=[lin_name, "MOMENTUM"], test="superiority, one-sided block bootstrap, Holm"),
            ic_aggregation="hourly Rank IC per seed (execution_72h, >= 20 assets) averaged over the seeds of a group per hour; "
                           "differences paired hour by hour on common hours; fold means over K hours of each fold",
            sharpe_aggregation="SLEEVE Sharpe of the daily net returns concatenated over K, per seed, averaged over seeds",
            exploratory="every other group vs TCN_REF_F0 with 95 % CI, no significance claims"),
        queue="K_confirm", priority=[j["group"] for j in jobs])
    C.write_json(E.CANDIDATES_FROZEN, rec)
    O.write_queue("K_confirm", [{k: v for k, v in j.items()} for j in jobs], 10.0)
    return rec


# ------------------------------------------------------------------ analysis on K (after the runs)


def hourly_ic(group, folds=K):
    tabs = [E.predictive(s, list(folds)).set_index("timestamp")[["window", "ic"]] for s in group["sources"]]
    ic = pd.concat([t.ic.rename(i) for i, t in enumerate(tabs)], axis=1)
    win = pd.concat([t.window for t in tabs], axis=1).bfill(axis=1).iloc[:, 0]
    return pd.DataFrame(dict(window=win.astype(int), ic=ic.mean(axis=1)))


def sharpes(group, folds=K):
    out = {}
    for layer in ("STANDALONE", "SLEEVE", "PRODUCT"):
        v = []
        for s in group["sources"]:
            d, _ = E.economic(s, list(folds))
            v.append(E.sharpe(d[d.layer == layer].sort_values("date").net.to_numpy()))
        out[layer] = float(np.mean(v))
        out[f"{layer}_seeds"] = v
    return out


def analyse():
    fr = C.read_json(E.CANDIDATES_FROZEN)
    g = fr["groups"]
    ready = {n: x for n, x in g.items() if all(s["kind"] != "run" or (C.RUNS / s["run_id"] / "completed.json").is_file()
                                              for s in x["sources"])}
    ic = {n: hourly_ic(x) for n, x in ready.items()}
    sh = {n: sharpes(x) for n, x in ready.items()}
    ref = fr["decision"]["reference"]

    def delta(a, b):
        j = ic[a][["ic", "window"]].join(ic[b].ic.rename("r"), how="inner")
        j["d"] = j.ic - j.r
        return j

    summary = {}
    for n in ready:
        t = ic[n]
        summary[n] = dict(role=g[n]["role"], family=g[n]["family"], parameters=g[n].get("parameters"),
                          k_ic=float(t.ic.mean()), fold_ic=[float(t[t.window == w].ic.mean()) for w in K],
                          ic_summary=E.ic_summary(t.ic), t_ic=g[n].get("t_ic"), sharpe=sh[n])
        if n != ref:
            j = delta(n, ref)
            summary[n]["vs_ref"] = dict(boot=S.block_bootstrap(j.d.to_numpy()),
                                        fold_d_ic=[float(j[j.window == w].d.mean()) for w in K])
    cands = []
    for n in fr["decision"]["final_decision_candidates"]:
        j = delta(n, ref)
        cands.append(dict(name=n, family=g[n]["family"], parameters=g[n]["parameters"], d_ic=j.d,
                          fold_d_ic=summary[n]["vs_ref"]["fold_d_ic"], boot=summary[n]["vs_ref"]["boot"],
                          sleeve_sharpe=sh[n]["SLEEVE"], ref_sleeve_sharpe=sh[ref]["SLEEVE"]))
    decision = S.final_decision(dict(name=ref, family=g[ref]["family"], parameters=g[ref]["parameters"]), cands)
    for st in decision.get("simplicity_steps", []):
        st["boot"] = {k: v for k, v in st["boot"].items()}
    sf = fr["decision"]["second_family"]
    p2, tests2 = {}, {}
    for other in sf["versus"]:
        j = delta(sf["deep"], other)
        b = S.block_bootstrap(j.d.to_numpy())
        tests2[other] = dict(boot=b, fold_d_ic=[float(j[j.window == w].d.mean()) for w in K])
        p2[other] = b["p_le_0"]
    adj = S.holm(p2)
    for k_, v in tests2.items():
        v["holm_p"] = adj[k_]
        v["superior"] = bool(adj[k_] < S.ALPHA)
    rec = dict(summary=summary, final_decision=decision, second_family=dict(deep=sf["deep"], tests=tests2),
               missing_groups=sorted(set(g) - set(ready)))
    C.write_json(OUT / "phase8_confirmation.json", rec)
    return rec


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("what", choices=["freeze", "analyse"])
    x = a.parse_args()
    r = freeze() if x.what == "freeze" else analyse()
    print(json.dumps(r.get("decision", r.get("final_decision")), indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
