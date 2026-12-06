"""Phase 8b: final freeze, final (w6) training and the 2026 retrospective.

  freeze   after phase8_confirmation.json, before any 2026 access: FINAL_FREEZE.json (configurations, E*,
           seeds, deployment form ENS5, evaluation code hashes) + specs and queue FINAL_w6 (cap 3 h).
  eval26   after the queue: 2026 IC (execution_72h, >= 20 assets) and the frozen causal V1 economics
           (research.tcn_input_ablation.evaluate.final_sim / labels_2026, unchanged) for every seed, ENS5 of
           each group, the existing final TCN (A, 5 ablation seeds incl. A_1735), F1 (B), Ridge (w6), momentum.

2026 is a retrospective on a previously analysed period, not an independent test; nothing here feeds back
into any choice (the recommendation is fixed in phase8_confirmation.json before this module runs eval26).

python -m research.thesis_experimental_study.final freeze|eval26
"""

import json
import sys

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D
from research.thesis_experimental_study import evaluate as E
from research.thesis_experimental_study import plan as P
from research.thesis_experimental_study import orchestrate as O

A = C.ART / "analysis"
FREEZE = C.ART / "FINAL_FREEZE.json"
OUT = C.ART / "eval" / "final_2026"
SEEDS = (0, 1, 2, 3, 4)
EVAL_CODE = ("research/thesis_experimental_study/final.py", "research/thesis_experimental_study/evaluate.py",
             "research/tcn_input_ablation/evaluate.py", "research/tcn_l24_final_2026/causal_execution.py",
             "research/tcn_l24_final_2026/backtest.py", "research/tcn_l24_final_2026/evaluate_causal_execution.py")


def _j(p):
    return json.loads(p.read_text(encoding="utf-8"))


def freeze():
    conf = _j(A / "phase8_confirmation.json")
    fr = _j(E.CANDIDATES_FROZEN)
    rec = conf["final_decision"]["recommended"]
    groups = {}
    jobs = []
    trained = [n for n in fr["decision"]["final_decision_candidates"] if fr["groups"][n]["role"] == "candidate"]
    for name in trained:
        g = fr["groups"][name]
        s = P.spec(g["family"], g["model"], representation=g["representation"], length=g["length"], loss=g["loss"],
                   lr=g["lr"], epochs=dict(type="fixed", epochs={str(C.FINAL_WINDOW): int(g["E_star"])}),
                   folds=[C.FINAL_WINDOW], mode="final", stage="STUDY", label=f"final w6 {name} at E*")
        runs = O.ensure(f"F_{name}", s, SEEDS)
        jobs.append(dict(kind="runs", runs=runs))
        groups[name] = dict(config={k: g[k] for k in ("family", "model", "representation", "length", "loss", "lr", "E_star",
                                                   "parameters")},
                            runs=runs, seeds=[C.model_seed(C.FINAL_WINDOW, k) for k in SEEDS])
    jobs.append(dict(kind="ridge", variant="RIDGE_DH", folds=[C.FINAL_WINDOW], mode="final"))
    groups["RIDGE_BEST"] = dict(config=dict(variant="RIDGE_DH", alpha=1.0), runs=["RIDGE_DH_FINAL"])
    groups["MOMENTUM"] = dict(config=dict(channel="return_24h_rank"), runs=[])
    groups["TCN_REF_F0"] = dict(config="existing final TCN (ablation A, 5 seeds; A_s0 == EXISTING_FINAL_A_1735)",
                                runs=[f"ablation final A s{k}" for k in SEEDS])
    groups["TCN_REF_F1"] = dict(config="ablation B final fits", runs=[f"ablation final B s{k}" for k in SEEDS])
    body = dict(written_before_2026_access=True, recommended=rec, recommendation_source="analysis/phase8_confirmation.json",
                recommendation_sha256=C.sha(A / "phase8_confirmation.json"), groups=groups,
                deployment_form="ENS5: mean over the 5 seeds of the per-hour cross-sectional z-score of the scores",
                reporting="per seed and ENS5; IC on execution_72h (>= 20 assets); causal V1 SLEEVE/STANDALONE/PRODUCT",
                evaluation_code_sha256={p: C.sha(C.MAIN / p) for p in EVAL_CODE},
                note="2026 is a retrospective on a previously analysed period, not an independent test; no choice depends on it")
    C.write_json(FREEZE, body)
    O.write_queue("FINAL_w6", jobs, 3.0)
    print(json.dumps(dict(recommended=rec, groups=list(groups), jobs=len(jobs)), indent=1))


# ------------------------------------------------------------------ 2026


def _check_code():
    fz = _j(FREEZE)
    for p, digest in fz["evaluation_code_sha256"].items():
        if C.sha(C.MAIN / p) != digest:
            raise ValueError(f"evaluation code changed after FINAL_FREEZE: {p}")
    return fz


def _momentum_final(channel="return_24h_rank"):
    from research.tcn_input_ablation.variants import SPOT

    fold = D.final_fold()
    rows = D.load_rows("final")
    keys = rows.iloc[fold.evaluate][["timestamp", "symbol"]].reset_index(drop=True)
    win = np.load(D.frozen_windows_path("final"), mmap_mode="r")
    vals = np.load(D.base_array_path("final", "B"), mmap_mode="r")
    last = np.asarray(win[fold.evaluate])[:, -1]
    keys["score"] = np.asarray(vals[last, SPOT.index(channel)], dtype=np.float64)
    return keys


def _zscore_mean(parts):
    base = parts[0][["timestamp", "symbol"]]
    z = []
    for p in parts:
        m = base.merge(p, on=["timestamp", "symbol"], how="left", validate="one_to_one")
        g = m.groupby("timestamp").score
        z.append(((m.score - g.transform("mean")) / g.transform("std").replace(0, 1)).to_numpy())
    out = base.copy()
    out["score"] = np.nanmean(np.vstack(z), axis=0)
    return out


def sources():
    fz = _j(FREEZE)
    out = {}
    for name, g in fz["groups"].items():
        if name.startswith("CAND_"):
            seeds = [pd.read_parquet(C.RUNS / r / f"w{C.FINAL_WINDOW}" / "predictions.parquet") for r in g["runs"]]
            for k, p in enumerate(seeds):
                out[f"{name}_s{k}"] = p
            out[f"{name}_ENS5"] = _zscore_mean([p[["timestamp", "symbol", "score"]] for p in seeds])
    for v, name in (("A", "TCN_REF_F0"), ("B", "TCN_REF_F1")):
        seeds = [pd.read_parquet(C.ABL_ART / "runs" / "final" / v / f"s{k}" / "predictions.parquet")
                 .rename(columns={"score_TCN_L24": "score"}) for k in SEEDS]
        for k, p in enumerate(seeds):
            out[f"{name}_s{k}"] = p
        out[f"{name}_ENS5"] = _zscore_mean([p[["timestamp", "symbol", "score"]] for p in seeds])
    out["EXISTING_FINAL_A_1735"] = pd.read_parquet(C.FINAL_ART / "tcn_2026_predictions.parquet").rename(
        columns={"score_TCN_L24": "score"})
    out["RIDGE_BEST"] = pd.read_parquet(C.RUNS / "RIDGE_DH_FINAL" / f"w{C.FINAL_WINDOW}" / "predictions.parquet")
    out["MOMENTUM"] = _momentum_final()
    return {k: v[["timestamp", "symbol", "score"]].assign(timestamp=lambda d: pd.to_datetime(d.timestamp, utc=True)
                                                          .dt.as_unit("ns")) for k, v in out.items()}


def eval26():
    from research.tcn_input_ablation import evaluate as AE
    from research.tcn_l24_final_2026 import backtest as frozen
    from research.tcn_l24_final_2026 import evaluate_causal_execution as ev

    _check_code()
    OUT.mkdir(parents=True, exist_ok=False)
    preds = sources()
    panel = frozen.panel()
    market = frozen.Market(frozen.PERP, frozen.FUND, frozen.END)
    symbols = sorted(set().union(*(set(p.symbol) for p in preds.values())))
    prices, _, rates = ev.market_inputs(symbols, market)
    labels = AE.labels_2026()
    original = pd.read_parquet(frozen.OUT / "_work/daily_returns.parquet").set_index("date")
    original.index = pd.DatetimeIndex(original.index).as_unit("ns")
    trend = original.B_trend
    summary, daily_rows, ics = {}, [], []
    for tag, p in preds.items():
        pred = p.rename(columns={"score": "score_TCN_L24"})  # passed unfiltered to final_sim (as in the frozen stage)
        q = pred[pred.timestamp >= frozen.START].merge(labels, on=["timestamp", "symbol"], how="left", validate="one_to_one")
        ic = AE.spearman_by_timestamp(q, "score_TCN_L24", "execution_72h")
        spread = AE.quintile_spread(q, "score_TCN_L24", "execution_72h")
        ics.append(ic.assign(spread=spread.reindex(ic.index)).reset_index().assign(tag=tag))
        sim, alone, grid = AE.final_sim(pred, prices, rates, panel)
        rec = dict(predictive=dict(**AE.ic_summary(ic.ic), spread_mean=float(spread.mean()),
                                   labelled_rows=int(np.isfinite(q.execution_72h).sum())), layers={})
        for layer, dec, book in (("SLEEVE", sim.decisions, sim.book), ("STANDALONE", sim.decisions, alone)):
            d = book.ledger.net_return.resample("D").sum()
            d.index = pd.DatetimeIndex(d.index).as_unit("ns")
            rec["layers"][layer] = dict(metrics=AE.daily_metrics(d), trading=AE.trading(dec, book, grid, 304))
            daily_rows.append(pd.DataFrame(dict(tag=tag, layer=layer, date=d.index, net=d.to_numpy())))
            if layer == "SLEEVE":
                prod = AE.WA * d + AE.WB * trend.reindex(d.index).to_numpy()
                rec["layers"]["PRODUCT"] = dict(metrics=AE.daily_metrics(prod))
                daily_rows.append(pd.DataFrame(dict(tag=tag, layer="PRODUCT", date=prod.index, net=prod.to_numpy())))
        if tag == "EXISTING_FINAL_A_1735":
            arch = pd.read_parquet(C.MAIN / "artifacts/TCN_L24_CAUSAL_EXECUTION_V1/causal_tcn/ledger.parquet")
            mine = sim.book.ledger[arch.columns]
            rec["regression_vs_archived_V1_ledger_max_abs"] = float(np.nanmax(np.abs(arch.to_numpy(float) - mine.to_numpy(float))))
            rec["regression_index_equal"] = bool(arch.index.equals(mine.index))
        summary[tag] = rec
        print(tag, round(rec["predictive"]["mean_ic"], 5), round(rec["layers"]["SLEEVE"]["metrics"]["sharpe"], 3), flush=True)
    C.save_parquet(OUT / "daily_returns.parquet", pd.concat(daily_rows, ignore_index=True))
    C.save_parquet(OUT / "ic_by_timestamp.parquet", pd.concat(ics, ignore_index=True))
    C.write_json(OUT / "final_2026_summary.json", summary)


def main():
    {"freeze": freeze, "eval26": eval26}[sys.argv[1]]()


if __name__ == "__main__":
    main()
