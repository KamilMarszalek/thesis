"""Build EXPERIMENT_REGISTRY.csv from specs, run folders, ledgers and cached evaluations.

One row per (run, fold) for neural runs and per (variant, fold) for Ridge; failed / interrupted /
unstarted (NOT_RUN_BUDGET) attempts are listed too.  Regenerated from artifacts (never edited by hand).
"""

import json

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C

HYP = {"P2": "Q6/Q7 representation (F3-F5) on reference TCN", "P3": "Q1/Q2 family screening (common budget)",
       "P3b": "Q2 best-of-budget seeds 3-4", "P4": "Q3/Q4/Q5 finalist tuning / sequence length",
       "P4T": "Q3 limited TCN width/depth", "P5": "Q8/Q6/Q7 loss and representation of finalists",
       "K": "Q1-Q4 confirmation on w3-w5", "F": "final w6 training / 2026 retrospective", "SMOKE": "infrastructure"}


def phase_of(rid):
    return rid.split("_", 1)[0]


def rows():
    out = []
    specs = {p.stem: C.read_json(p) for p in sorted((C.ART / "specs").glob("*.json"))}
    for rid, s in specs.items():
        root = C.RUNS / rid
        for w in s["folds"]:
            d = root / f"w{w}"
            rec = dict(experiment_id=f"{rid}/w{w}", run_id=rid, phase=phase_of(rid), hypothesis=HYP.get(phase_of(rid), ""),
                       variant=rid.rsplit("_s", 1)[0], family=s["family"], model_config=json.dumps(s["model"], sort_keys=True),
                       data_config=json.dumps(dict(mode=s["mode"], representation=s["representation"], length=s["length"],
                                                   common48=s["common48"], loss=s["loss"], lr=s["lr"]), sort_keys=True),
                       epoch_rule=json.dumps(s["epochs"], sort_keys=True), fold=w, seed_set=s["seed_set"],
                       seed=C.model_seed(w, s["seed_set"]),
                       methodological_status=("tuning (T)" if w in C.TUNE_FOLDS else
                                              "confirmation (K)" if w in C.CONFIRM_FOLDS else "final w6"),
                       artifact_path=str(d))
            if (d / "fold.json").is_file():
                f = C.read_json(d / "fold.json")
                rec.update(technical_status="COMPLETED", parameters=f["parameters"], epochs=f["epochs"],
                           optimizer_steps=f["optimizer_steps_total"], train_seconds=f["train_seconds_total"],
                           inference_rows_per_second=f["inference_rows_per_second"],
                           cuda_peak_gb=f["cuda_peak_memory_bytes"] / 1e9, final_epoch_loss=f["final_epoch_mean_loss"],
                           curve_oof_ic=json.dumps(f["curve_oof_ic"]) if f.get("curve_oof_ic") else "",
                           curve_best_epoch=int(np.argmax(f["curve_oof_ic"]) + 1) if f.get("curve_oof_ic") else "")
            elif (d / "failure.json").is_file():
                rec.update(technical_status="FAILED: " + C.read_json(d / "failure.json")["error"][:200])
            elif d.exists():
                rec.update(technical_status="INTERRUPTED")
            else:
                rec.update(technical_status="NOT_STARTED")
            for old in sorted(root.glob(f"w{w}_interrupted_*")) if root.exists() else []:
                out.append(dict(rec, experiment_id=f"{rid}/{old.name}", technical_status="INTERRUPTED (kept)",
                                artifact_path=str(old)))
            out.append(rec)
    for p in sorted(C.RUNS.glob("RIDGE_*")):
        for d in sorted(p.glob("w*")):
            if not (d / "fold.json").is_file():
                continue
            f = C.read_json(d / "fold.json")
            out.append(dict(experiment_id=f"{p.name}/{d.name}", run_id=p.name, phase="RIDGE",
                            hypothesis="Q1 comparable linear benchmark", variant=p.name, family="RIDGE",
                            model_config=json.dumps(dict(alphas=f["alphas"], slots=f.get("slots"))),
                            data_config=json.dumps(dict(representation=f.get("representation"))), epoch_rule="closed form",
                            fold=f["window"], seed_set="", seed="", parameters=f["parameters"], epochs=0, optimizer_steps=0,
                            train_seconds=f["train_seconds_total"], technical_status="COMPLETED",
                            methodological_status=("tuning (T)" if f["window"] in C.TUNE_FOLDS else
                                                   "confirmation (K)" if f["window"] in C.CONFIRM_FOLDS else "final w6"),
                            artifact_path=str(d)))
    for led in sorted((C.ART / "queue").glob("*.ledger.jsonl")):
        for line in led.read_text(encoding="utf-8").splitlines():
            j = json.loads(line)
            if j["status"] == "NOT_RUN_BUDGET":
                out.append(dict(experiment_id=f"{j['job']}/*", run_id=j["job"], phase=phase_of(j["job"]),
                                technical_status="NOT_RUN_BUDGET", interpretation=f"queue {led.stem}: phase cap reached"))
    return pd.DataFrame(out)


def interpretations(df):
    """Attach the interpretation recorded by the analyses (ART/analysis/interpretations.json)."""
    path = C.ART / "analysis" / "interpretations.json"
    if path.is_file():
        m = json.loads(path.read_text(encoding="utf-8"))
        df["interpretation"] = [m.get(v, m.get(r, i if isinstance(i, str) else "")) for v, r, i in
                                zip(df.variant, df.run_id, df.get("interpretation", [""] * len(df)))]
    return df


def main():
    df = interpretations(rows())
    df.to_csv(C.ART / "EXPERIMENT_REGISTRY.csv", index=False)
    print(len(df), df.technical_status.value_counts().to_dict())


if __name__ == "__main__":
    main()
