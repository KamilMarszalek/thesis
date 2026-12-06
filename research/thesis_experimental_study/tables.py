"""Result tables required by the study specification, built from saved analysis outputs (no re-computation).

python -m research.thesis_experimental_study.tables
"""

import json
import re

import pandas as pd

from research.thesis_experimental_study import common as C

A = C.ART / "analysis"


def _j(name):
    return json.loads((A / name).read_text(encoding="utf-8"))


def feature_ablation():
    t = pd.read_csv(A / "phase2_T.csv").assign(split="T", stage="P2_TCN_reference")
    k = pd.read_csv(A / "phase2_K.csv").assign(split="K", stage="P2_TCN_reference")
    rows = [t, k]
    p5 = _j("phase5_selection.json")
    extra = []
    for fam, d in p5.items():
        for name, v in d["values"].items():
            if name == "BASE" or name.startswith("rep"):
                for f, ic in enumerate(v["fold_ic"]):
                    extra.append(dict(representation=v["rep"], channels=v["complexity"][0], seed_set="mean_3",
                                      fold=f, mean_ic=ic, split="T", stage=f"P5_{fam}_finalist",
                                      loss=v["loss"], E_star=v["E_star"]))
    rows.append(pd.DataFrame(extra))
    return pd.concat(rows, ignore_index=True)


def architecture_tuning():
    s = pd.read_csv(A / "phase3_screening.csv").assign(stage="P3_screening")
    s = s.rename(columns={"config": "variant"})
    w = pd.read_csv(A / "phase4a_sweeps.csv").assign(stage="P4a_sweep")
    w = w.rename(columns={"t_ic": "t_ic"})
    lstar = _j("phase4_L_star.json")
    lr = [dict(stage="P4L_length", family=fam, variant=c["name"], length=c["L"], t_ic=c["t_ic"], E_star=c["E_star"],
               fold_ic=json.dumps(c["fold_ic"]), in_near_set=c["name"] in d["near_set"],
               selected_A_star=c["L"] == d["L_star"])
          for fam, d in lstar.items() for c in d["candidates"]]
    astar = _j("phase4_A_star.json")
    return pd.concat([s, w, pd.DataFrame(lr)], ignore_index=True), astar


def tcn_architecture(arch):
    return arch[arch["family"] == "TCN"].reset_index(drop=True)


def loss_ablation():
    p5 = _j("phase5_selection.json")
    rows = []
    for fam, d in p5.items():
        for name, v in d["values"].items():
            kind = "combo" if name == "COMBO" else "base" if name == "BASE" else "loss" if name.startswith("loss") else "representation"
            rows.append(dict(family=fam, variant=name, kind=kind, representation=v["rep"], loss=v["loss"], t_ic=v["t_ic"],
                             E_star=v["E_star"], fold_ic=json.dumps(v["fold_ic"]), seed_ic=json.dumps(v["seed_ic"]),
                             delta_vs_base=v["t_ic"] - d["values"]["BASE"]["t_ic"],
                             in_near_set=name in d["near_set"], selected=name == d["candidate"]["name"]))
    return pd.DataFrame(rows)


def efficiency():
    rows = []
    for spec_path in sorted((C.ART / "specs").glob("*.json")):
        rid = spec_path.stem
        run = C.ART / "runs" / rid
        if not (run / "completed.json").exists():
            continue
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        for fj in sorted(run.glob("w*/fold.json")):
            f = json.loads(fj.read_text(encoding="utf-8"))
            rows.append(dict(run_id=rid, group=re.sub(r"_s\d+$", "", rid), family=spec["family"],
                             representation=spec.get("representation"), length=spec.get("length"), loss=spec.get("loss"),
                             fold=f["window"], parameters=f["parameters"], epochs=f["epochs"],
                             train_rows=f["train_rows"], train_seconds=f["train_seconds_total"],
                             seconds_per_epoch=f["train_seconds_total"] / max(1, f["epochs"]),
                             optimizer_steps=f["optimizer_steps_total"], inference_seconds=f["inference_seconds"],
                             inference_rows_per_second=f["inference_rows_per_second"],
                             cuda_peak_gb=f["cuda_peak_memory_bytes"] / 1e9, wall_seconds=f["wall_seconds"]))
    per_fold = pd.DataFrame(rows)
    agg = (per_fold.groupby(["group", "family", "representation", "length", "loss"], dropna=False)
           .agg(parameters=("parameters", "first"), folds=("fold", "count"), seconds_per_epoch=("seconds_per_epoch", "mean"),
                train_seconds_per_fold=("train_seconds", "mean"), inference_rows_per_second=("inference_rows_per_second", "median"),
                cuda_peak_gb=("cuda_peak_gb", "max"))
           .reset_index())
    return per_fold, agg


def main():
    feature_ablation().to_csv(C.ART / "FEATURE_ABLATION_RESULTS.csv", index=False)
    arch, _ = architecture_tuning()
    arch.to_csv(C.ART / "ARCHITECTURE_TUNING_RESULTS.csv", index=False)
    tcn_architecture(arch).to_csv(C.ART / "TCN_ARCHITECTURE_RESULTS.csv", index=False)
    loss_ablation().to_csv(C.ART / "LOSS_ABLATION_RESULTS.csv", index=False)
    per_fold, agg = efficiency()
    agg.to_csv(C.ART / "COMPUTATIONAL_EFFICIENCY.csv", index=False)
    per_fold.to_csv(A / "computational_efficiency_per_fold.csv", index=False)
    print("tables written", len(arch), len(agg))


if __name__ == "__main__":
    main()
