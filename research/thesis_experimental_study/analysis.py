"""Phase analyses that apply the frozen rules (select.py) to finished runs and plan the next queue.

  p3        screening table, controlled comparison, best-of-budget per family, queue P3b (seeds 3-4)
  shortlist 5-seed T values + T economics of best-of-budget configs -> select.shortlist
  ridge     Ridge / momentum / LINEAR tuning values on T
Outputs under ART/analysis/ (exclusive create; reruns write new timestamped files only when asked).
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


def save(name, obj):
    path = OUT / name
    if path.suffix == ".csv":
        path.parent.mkdir(parents=True, exist_ok=True)
        obj.to_csv(path, index=False)  # derived table, regenerated from runs
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    return path


def group_runs(prefix_filter):
    """{config prefix: [run ids sorted by seed]} for specs whose id starts with prefix_filter."""
    out = {}
    for rid, s in O.existing_specs().items():
        if rid.startswith(prefix_filter):
            out.setdefault(rid.rsplit("_s", 1)[0], []).append((s["seed_set"], rid))
    return {k: [r for _, r in sorted(v)] for k, v in out.items()}


def fold_stats(run_ids, folds):
    recs = [C.read_json(C.RUNS / r / f"w{w}" / "fold.json") for r in run_ids for w in folds]
    return dict(parameters=recs[0]["parameters"], train_seconds_mean_per_fold=float(np.mean([r["train_seconds_total"] for r in recs])),
                steps_mean_per_fold=float(np.mean([r["optimizer_steps_total"] for r in recs])),
                inference_rows_per_second=float(np.median([r["inference_rows_per_second"] for r in recs])),
                cuda_peak_gb=float(max(r["cuda_peak_memory_bytes"] for r in recs) / 1e9),
                max_grad_norm_preclip=float(max(max(json.loads(l)["max_grad_norm_preclip"] for l in
                                                    (C.RUNS / r / f"w{w}" / "epochs.jsonl").read_text().splitlines())
                                                for r in run_ids for w in folds)))


def technical_ok(run_ids):
    return all((C.RUNS / r / "completed.json").is_file() for r in run_ids)


def per_seed_t(sources):
    """[(seed, {fold: mean IC})] via evaluate.predictive (T folds only)."""
    out = []
    for src in sources:
        tab = E.predictive(src, list(C.TUNE_FOLDS))
        out.append({int(w): float(g.ic.mean()) for w, g in tab.groupby("window")})
    return out


def t_sharpe(source, layer="SLEEVE"):
    d, _ = E.economic(source, list(C.TUNE_FOLDS))
    r = d[d.layer == layer].sort_values("date").net.to_numpy()
    return E.sharpe(r)


def phase3():
    groups = group_runs("P3_")
    rows, best = [], {}
    for name, ids in sorted(groups.items()):
        spec = C.read_json(C.ART / "specs" / f"{ids[0]}.json")
        fam = spec["family"]
        ok = technical_ok(ids)
        row = dict(config=name, family=fam, capacity=name.split("_")[2], lr=spec["lr"], seeds=len(ids), technical_ok=ok)
        if ok:
            v = S.config_value(ids)
            hist = S.curve_matrix(ids)
            ctrl = np.mean([hist[:, i, C.HIST_EPOCHS[w] - 1].mean() for i, w in enumerate(C.TUNE_FOLDS)])
            row.update(E_star=v["E_star"], t_ic=v["t_ic"], t_ic_smoothed=v["smoothed"], seed_sd=v["seed_sd"],
                       fold_ic=v["fold_ic"], all_folds_positive=v["all_folds_positive"],
                       t_ic_hist_epochs=float(ctrl), t_ic_epoch1=float(hist[:, :, 0].mean()),
                       t_ic_epoch12=float(hist[:, :, -1].mean()), curve_mean=v["curve_mean"],
                       **fold_stats(ids, C.TUNE_FOLDS))
            if fam not in best or row["t_ic"] > best[fam]["t_ic"]:
                best[fam] = dict(config=name, runs=ids, t_ic=row["t_ic"], E_star=v["E_star"], spec=spec)
        rows.append(row)
    table = pd.DataFrame(rows)
    save("phase3_screening.csv", table.drop(columns=["curve_mean"], errors="ignore"))
    save("phase3_screening.json", dict(rows=rows, best_of_budget={f: {k: v for k, v in b.items() if k != "spec"}
                                                                  for f, b in best.items()}))
    # queue P3b: seeds 3, 4 of each best-of-budget config at fixed E* on T
    jobs = []
    for fam, b in sorted(best.items()):
        s = dict(b["spec"])
        s["epochs"] = dict(type="fixed", epochs={str(w): int(b["E_star"]) for w in C.TUNE_FOLDS})
        s["label"] = f"P3b best-of-budget {b['config']} seeds 3-4 at E*={b['E_star']}"
        s = {k: v for k, v in s.items() if k != "seed_set"}
        s["seed_set"] = 0
        jobs.append(dict(kind="runs", runs=O.ensure(f"P3b_{b['config'][3:]}_E{b['E_star']}", s, [3, 4])))
    O.write_queue("P3b_seeds", jobs, 2.0)
    return table, best


def best_sources(fam_best):
    """5 sources (seeds 0-4) of a best-of-budget configuration on T."""
    e = fam_best["E_star"]
    srcs = [dict(kind="run", run_id=r, epoch=e) for r in fam_best["runs"]]
    extra = group_runs(f"P3b_{fam_best['config'][3:]}_E{e}")
    for _, ids in extra.items():
        srcs += [dict(kind="run", run_id=r) for r in ids]
    return srcs


def shortlist():
    info = json.loads((OUT / "phase3_screening.json").read_text())
    rows = {r["config"]: r for r in info["rows"]}
    fams, detail = {}, {}
    for fam, b in info["best_of_budget"].items():
        srcs = best_sources(b)
        if len(srcs) != 5:
            raise AssertionError(f"{fam}: {len(srcs)} seeds")
        per = per_seed_t(srcs)
        fold_ic5 = [float(np.mean([p[w] for p in per])) for w in C.TUNE_FOLDS]
        seed_ic = [float(np.mean(list(p.values()))) for p in per]
        sharpes = [t_sharpe(s) for s in srcs]
        prod = [t_sharpe(s, "PRODUCT") for s in srcs]
        stand = [t_sharpe(s, "STANDALONE") for s in srcs]
        screening_ok = all(r["technical_ok"] for r in info["rows"] if r["family"] == fam)
        fams[fam] = dict(t_ic5=float(np.mean(seed_ic)), fold_ic5=fold_ic5, technical_ok=screening_ok,
                         sleeve_sharpe_t=float(np.mean(sharpes)), parameters=rows[b["config"]]["parameters"])
        detail[fam] = dict(fams[fam], config=b["config"], E_star=b["E_star"], seed_ic=seed_ic, seed_ic_sd=float(np.std(seed_ic, ddof=1)),
                           sleeve_sharpe_seeds=sharpes, product_sharpe_t=float(np.mean(prod)),
                           standalone_sharpe_t=float(np.mean(stand)), sources=srcs)
    deep = {f: v for f, v in fams.items() if f in P.DEEP}
    chosen, log, excluded = S.shortlist(deep)
    # linear benchmarks on T
    lin = ridge_values()
    best_linear = max([("LINEAR", fams["LINEAR"]["t_ic5"])] + [(k, v["t_ic"]) for k, v in lin["ridge"].items()],
                      key=lambda x: x[1])
    best_deep = max(v["t_ic5"] for v in deep.values())
    rec = dict(families=detail, shortlist=chosen, slot_log=log, gate_excluded=excluded,
               best_linear=dict(name=best_linear[0], t_ic=best_linear[1]),
               linear_competitive=bool(best_linear[1] >= best_deep - S.DELTA), best_deep_t_ic5=best_deep,
               tcn_is_finalist="TCN" in chosen, ridge=lin)
    save("phase3_shortlist.json", rec)
    return rec


def ridge_values():
    from research.thesis_experimental_study.ridge import ALPHAS, VARIANTS

    out = {}
    for v in VARIANTS:
        for a in ALPHAS:
            src = dict(kind="ridge", variant=v, alpha=a)
            per = per_seed_t([src])[0]
            out[f"{v}@a{a:g}"] = dict(variant=v, alpha=a, t_ic=float(np.mean(list(per.values()))), fold_ic=list(per.values()))
    mom = {}
    for ch in ("return_24h_rank", "return_168h_rank"):
        per = per_seed_t([dict(kind="momentum", channel=ch)])[0]
        mom[ch] = dict(t_ic=float(np.mean(list(per.values()))), fold_ic=list(per.values()))
    best = max(out.items(), key=lambda kv: kv[1]["t_ic"])
    return dict(ridge=out, best_ridge=best[0], momentum=mom,
                best_momentum=max(mom.items(), key=lambda kv: kv[1]["t_ic"])[0])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("what", choices=["p3", "shortlist", "ridge"])
    x = a.parse_args()
    if x.what == "p3":
        t, b = phase3()
        print(t[["config", "E_star", "t_ic", "seed_sd", "t_ic_hist_epochs", "parameters"]].to_string())
    elif x.what == "shortlist":
        r = shortlist()
        print(json.dumps({k: r[k] for k in ("shortlist", "slot_log", "gate_excluded", "best_linear", "linear_competitive")}, indent=1))
    else:
        r = ridge_values()
        print(json.dumps({k: v["t_ic"] for k, v in r["ridge"].items()}, indent=0), r["best_ridge"], r["momentum"])


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ phase 4 / 5 planners and selectors

DIMS = ("hidden", "blocks", "kernel", "dil", "dropout", "layers", "head", "dmodel", "heads", "ffn", "pos", "width")


def dim_of(name):
    for d in sorted(DIMS, key=len, reverse=True):
        if name.startswith(d):
            return d
    raise KeyError(name)


def finalist_refs():
    sl = json.loads((OUT / "phase3_shortlist.json").read_text())
    info = json.loads((OUT / "phase3_screening.json").read_text())["best_of_budget"]
    refs = {}
    for fam in sl["shortlist"]:
        spec = C.read_json(C.ART / "specs" / f"{info[fam]['runs'][0]}.json")
        refs[fam] = dict(config=info[fam]["config"], runs=info[fam]["runs"], model=spec["model"], lr=spec["lr"])
    return sl, refs


def curve_spec(fam, model, lr, label, **kw):
    return P.spec(fam, model, lr=lr, epochs=P.CURVE, folds=C.TUNE_FOLDS, stage="STUDY", label=label, **kw)


def plan_phase4a():
    sl, refs = finalist_refs()
    jobs = []
    for fam, r in refs.items():
        for name, model in P.sweeps(fam, r["model"]).items():
            s = curve_spec(fam, model, r["lr"], f"P4 sweep {fam} {name} around {r['config']}")
            jobs.append(dict(kind="runs", runs=O.ensure(f"P4_{fam}_{name}", s, range(3)), family=fam, variant=name))
    if "TCN" not in sl["shortlist"]:
        ref = P.FAMILY["TCN"]["M"]
        for name in ("hidden8", "hidden32", "hidden64", "blocks2", "blocks4"):
            s = curve_spec("TCN", P.sweeps("TCN", ref)[name], 1e-3, f"P4T limited TCN study {name}")
            jobs.append(dict(kind="runs", runs=O.ensure(f"P4T_TCN_{name}", s, range(3)), family="TCN", variant=name))
    return O.write_queue("P4a_sweeps", jobs, 7.0 * len(refs) + (2.0 if "TCN" not in sl["shortlist"] else 0.0))


def value_of(ids):
    return S.config_value(ids) if technical_ok(ids) else None


def phase4a_select():
    sl, refs = finalist_refs()
    q = C.read_json(O.QUEUE / "P4a_sweeps.json")
    rec, jobs = {}, []
    for fam, r in refs.items():
        ref_v = S.config_value(r["runs"])
        cands = [dict(name="REF", model=r["model"], t_ic=ref_v["t_ic"], E_star=ref_v["E_star"], runs=r["runs"],
                      complexity=(describe_params(fam, r["model"]),))]
        best_dim = {}
        for j in q["jobs"]:
            if j.get("family") != fam or j["runs"][0].startswith("P4T_"):
                continue
            v = value_of(j["runs"])
            if v is None:
                continue
            model = C.read_json(C.ART / "specs" / f"{j['runs'][0]}.json")["model"]
            c = dict(name=j["variant"], model=model, t_ic=v["t_ic"], E_star=v["E_star"], runs=j["runs"],
                     complexity=(describe_params(fam, model),))
            cands.append(c)
            d = dim_of(j["variant"])
            if c["t_ic"] - ref_v["t_ic"] >= S.DELTA / 2 and (d not in best_dim or c["t_ic"] > best_dim[d]["t_ic"]):
                best_dim[d] = c
        combos = []
        ranked = sorted(best_dim.values(), key=lambda c: c["t_ic"])
        if len(ranked) >= 2:
            combos.append(("K1", ranked))
            if len(ranked) > 2:
                combos.append(("K2", ranked[-2:]))
        for cname, parts in combos:
            model = dict(r["model"])
            for c in parts:  # ascending improvement: the best dimension wins conflicts
                model.update({k: v for k, v in c["model"].items() if v != r["model"].get(k)})
            if fam == "TRANSFORMER" and model["d_model"] % model["heads"]:
                continue
            s = curve_spec(fam, model, r["lr"], f"P4 combination {cname} of {[c['name'] for c in parts]}")
            jobs.append(dict(kind="runs", runs=O.ensure(f"P4_{fam}_{cname}", s, range(3)), family=fam, variant=cname))
        rec[fam] = dict(ref=r["config"], ref_value=ref_v, candidates=[{k: v for k, v in c.items() if k != "runs"} for c in cands],
                        improving_dims={d: c["name"] for d, c in best_dim.items()},
                        combos=[[c["name"] for c in parts] for _, parts in combos])
    save("phase4a_selection.json", rec)
    if jobs:
        O.write_queue("P4b_combos", jobs, 3.0)
    return rec


def describe_params(fam, model, rep="F1", length=24):
    return P.describe(fam, model, rep, length)["parameters"]


def phase4_choose():
    """A* per finalist = SEL_SIMPLE over reference, sweeps and combinations (complexity = parameters)."""
    sl, refs = finalist_refs()
    a = json.loads((OUT / "phase4a_selection.json").read_text())
    out, jobs = {}, []
    for fam, r in refs.items():
        cands = [dict(c) for c in a[fam]["candidates"]]
        for cname in ("K1", "K2"):
            ids = list(group_runs(f"P4_{fam}_{cname}").values())
            if ids and technical_ok(ids[0]):
                v = S.config_value(ids[0])
                model = C.read_json(C.ART / "specs" / f"{ids[0][0]}.json")["model"]
                cands.append(dict(name=cname, model=model, t_ic=v["t_ic"], E_star=v["E_star"],
                                  complexity=(describe_params(fam, model),)))
        chosen, near = S.sel_simple(cands)
        best = max(cands, key=lambda c: c["t_ic"])
        out[fam] = dict(A_star=chosen, near_set=near, best_by_t_ic=best, lr=r["lr"])
        model = P.tcn_cover(chosen["model"]) if fam == "TCN" else chosen["model"]
        for L in (6, 12, 24, 48):
            s = curve_spec(fam, model, r["lr"], f"P4L sequence length {L} on common L48 support, {fam} A*={chosen['name']}",
                           length=L, common48=True)
            jobs.append(dict(kind="runs", runs=O.ensure(f"P4L_{fam}_L{L}", s, range(3)), family=fam, variant=f"L{L}"))
    save("phase4_A_star.json", out)
    O.write_queue("P4L_length", jobs, 3.0 * len(refs))
    return out


def phase4L_choose():
    a = json.loads((OUT / "phase4_A_star.json").read_text())
    out, jobs = {}, []
    for fam, r in a.items():
        cands = []
        for L in (6, 12, 24, 48):
            ids = list(group_runs(f"P4L_{fam}_L{L}").values())[0]
            v = S.config_value(ids)
            cands.append(dict(name=f"L{L}", L=L, t_ic=v["t_ic"], E_star=v["E_star"], complexity=(L,), fold_ic=v["fold_ic"]))
        chosen, near = S.sel_simple(cands)
        L = chosen["L"]
        model = r["A_star"]["model"]
        if fam == "TCN" and L == 48:
            model = P.tcn_cover(model)
        base = dict(length=L, common48=False)
        out[fam] = dict(L_star=L, near_set=near, candidates=cands, model=model, lr=r["lr"])
        variants = [("BASE", "F1", "L3")] + [(f"loss{l}", "F1", l) for l in ("L0", "L1", "L2")] + \
                   [(f"rep{f}", f, "L3") for f in ("F0", "F2", "F3", "F4", "F5")]
        for name, rep, loss in variants:
            s = curve_spec(fam, model, r["lr"], f"P5 {fam} {name} at A*, L*={L}", representation=rep, loss=loss, **base)
            jobs.append(dict(kind="runs", runs=O.ensure(f"P5_{fam}_{name}", s, range(3)), family=fam, variant=name))
    save("phase4_L_star.json", out)
    O.write_queue("P5_loss_rep", jobs, 6.0 * len(a))
    return out


P5_CHANNELS = {"F0": 22, "F1": 21, "F2": 29, "F3": 13, "F4": 19, "F5": 15}
LOSS_RANK = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}


def phase5_values(fam):
    res = {}
    for name in ["BASE", "lossL0", "lossL1", "lossL2", "repF0", "repF2", "repF3", "repF4", "repF5", "COMBO"]:
        g = list(group_runs(f"P5_{fam}_{name}").values())
        if not g or not technical_ok(g[0]):
            continue
        s = C.read_json(C.ART / "specs" / f"{g[0][0]}.json")
        v = S.config_value(g[0])
        res[name] = dict(name=name, rep=s["representation"], loss=s["loss"], t_ic=v["t_ic"], E_star=v["E_star"],
                         fold_ic=v["fold_ic"], seed_ic=v["seed_ic"], runs=g[0],
                         complexity=(P5_CHANNELS[s["representation"]], LOSS_RANK[s["loss"]]))
    return res


def phase5_combo():
    a = json.loads((OUT / "phase4_L_star.json").read_text())
    jobs = []
    for fam, r in a.items():
        v = phase5_values(fam)
        reps = [x for k, x in v.items() if k.startswith("rep")]
        losses = [x for k, x in v.items() if k.startswith("loss")]
        br, bl = max(reps, key=lambda x: x["t_ic"]), max(losses, key=lambda x: x["t_ic"])
        s = curve_spec(fam, r["model"], r["lr"], f"P5 interaction {br['rep']} x {bl['loss']}",
                       representation=br["rep"], loss=bl["loss"], length=r["L_star"], common48=False)
        jobs.append(dict(kind="runs", runs=O.ensure(f"P5_{fam}_COMBO", s, range(3)), family=fam, variant="COMBO"))
    O.write_queue("P5_combo", jobs, 2.0 * len(a))


def phase5_choose():
    a = json.loads((OUT / "phase4_L_star.json").read_text())
    out = {}
    for fam, r in a.items():
        v = phase5_values(fam)
        chosen, near = S.sel_simple(list(v.values()))
        out[fam] = dict(candidate=dict(family=fam, model=r["model"], lr=r["lr"], length=r["L_star"],
                                       representation=chosen["rep"], loss=chosen["loss"], E_star=chosen["E_star"],
                                       t_ic=chosen["t_ic"], runs=chosen["runs"], name=chosen["name"]),
                        near_set=near, values={k: {kk: vv for kk, vv in x.items() if kk != "runs"} for k, x in v.items()})
    save("phase5_selection.json", out)
    return out


# ------------------------------------------------------------------ phase 2 (representation on reference TCN)

P2_SOURCES = {"F0": lambda k: dict(kind="ablation", variant="A", seed=k),
              "F1": lambda k: dict(kind="ablation", variant="B", seed=k),
              "F2": lambda k: dict(kind="ablation", variant="C", seed=k),
              "F3": lambda k: dict(kind="run", run_id=f"P2_TCN_F3_HIST_s{k}"),
              "F4": lambda k: dict(kind="run", run_id=f"P2_TCN_F4_HIST_s{k}"),
              "F5": lambda k: dict(kind="run", run_id=f"P2_TCN_F5_HIST_s{k}")}


def phase2_table(folds, economics=True):
    rows = []
    for rep, mk in P2_SOURCES.items():
        for k in range(5):
            src = mk(k)
            tab = E.predictive(src, list(folds))
            for w, g in tab.groupby("window"):
                row = dict(representation=rep, channels=P5_CHANNELS[rep], seed_set=k, fold=int(w), mean_ic=float(g.ic.mean()),
                           median_ic=float(g.ic.median()), icir=float(g.ic.mean() / g.ic.std(ddof=1)),
                           positive_share=float((g.ic > 0).mean()), spread=float(g.spread.mean()))
                if economics:
                    d, st = E.economic_fold(src, int(w))
                    for layer in ("STANDALONE", "SLEEVE", "PRODUCT"):
                        row[f"sharpe_{layer}"] = E.sharpe(d[d.layer == layer].net.to_numpy())
                rows.append(row)
    return pd.DataFrame(rows)
