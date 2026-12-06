"""Phase 9: causality and regression audit of the study (read-only checks; writes audit/audit_checks.json).

python -m research.thesis_experimental_study.audit
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D

OUT = C.ART / "audit"
PREFLIGHT = ("BENCH_", "TIME_", "SMOKE_")


def ctime(p):
    return datetime.fromtimestamp(os.stat(p).st_ctime, tz=timezone.utc)


def _iso(t):
    return t.isoformat() if t is not None else None


def check(name, ok, **evidence):
    return dict(check=name, status="PASS" if ok else "FAIL", **evidence)


def protocol_integrity():
    fr = C.read_json(C.ART / "PROTOCOL_FREEZE.json")
    rows = [check("protocol_json_unchanged", C.sha(C.ART / "EXPERIMENT_PROTOCOL.json") == fr["protocol_json_sha256"]),
            check("protocol_md_unchanged", C.sha(C.ART / "EXPERIMENT_PROTOCOL.md") == fr["protocol_md_sha256"])]
    changed = {p: C.sha(C.MAIN / p) for p, d in fr["code_sha256"].items() if C.sha(C.MAIN / p) != d}
    rows.append(check("frozen_code_unchanged", not changed, changed=sorted(changed)))
    return rows, pd.Timestamp(fr["frozen_at_utc"])


def run_timeline(protocol_at):
    starts = {}
    for d in (C.RUNS).iterdir():
        s = d / "started.json"
        if s.is_file():
            starts[d.name] = ctime(s)
    study = {k: v for k, v in starts.items() if not k.startswith(PREFLIGHT)}
    early = sorted(k for k, v in study.items() if v < protocol_at)
    cand = ctime(C.ART / "CANDIDATES_FROZEN.json")
    k_runs = {k: v for k, v in study.items() if k.startswith("K_")}
    k_before = sorted(k for k, v in k_runs.items() if v < cand)
    # K-fold evaluation caches (predictive/economic/econ variants) created only after the candidate freeze
    k_files = [p for sub in ("predictive", "economic", "econ_variants") for p in (C.ART / "eval" / sub).glob("*__w[345]*")]
    k_eval_early = sorted(str(p.name) for p in k_files if ctime(p) < cand)
    first_k_eval = min((ctime(p) for p in k_files), default=None)
    return [check("study_runs_after_protocol_freeze", not early, early=early, runs=len(study)),
            check("K_runs_after_candidates_frozen", not k_before, k_runs=len(k_runs), before=k_before,
                  candidates_frozen_at=_iso(cand)),
            check("K_evaluation_after_candidates_frozen", not k_eval_early, files=len(k_files), early=k_eval_early[:20],
                  first_K_evaluation=_iso(first_k_eval))], cand


def curve_folds():
    bad = []
    for p in (C.ART / "specs").glob("*.json"):
        s = C.read_json(p)
        if s["epochs"]["type"] == "curve" and not set(s["folds"]) <= set(C.TUNE_FOLDS):
            bad.append(p.stem)
    return [check("learning_curves_on_tuning_folds_only", not bad, offending=bad)]


def seeds():
    bad, n = [], 0
    for fj in C.RUNS.glob("*/w*/fold.json"):
        rid = fj.parent.parent.name
        sp = C.ART / "specs" / f"{rid}.json"
        if not sp.is_file() or rid.startswith(PREFLIGHT):
            continue
        s, f = C.read_json(sp), C.read_json(fj)
        n += 1
        if "seed" in f and f["seed"] != C.model_seed(f["window"], s["seed_set"]):
            bad.append(rid)
    return [check("seed_convention_1729_w_1000k", not bad, folds_checked=n, offending=bad)]


def purge():
    rows = D.load_rows("cv", columns=("timestamp", "symbol"))
    ts = rows.timestamp.to_numpy()
    out = []
    for w in C.FOLDS:
        f = D.cv_fold(w)
        gap = (ts[f.evaluate].min() - ts[f.train].max()) / np.timedelta64(1, "h")
        out.append(dict(window=w, train_last=str(ts[f.train].max()), eval_first=str(ts[f.evaluate].min()), gap_hours=float(gap)))
    fr = D.load_rows("final", columns=("timestamp", "symbol")).timestamp.to_numpy()
    f = D.final_fold()
    # w6: inference rows start right after training (72 h persistence warm-up of the frozen V1 replay); the evaluated
    # period (IC and economics) starts at backtest.START = 2026-01-01, so the purge is measured to that point.
    from research.tcn_l24_final_2026 import backtest as frozen

    start = np.datetime64(pd.Timestamp(frozen.START).tz_convert(None))
    tl = pd.Timestamp(fr[f.train].max()).tz_convert(None).to_datetime64() if hasattr(fr[f.train].max(), "tz") else fr[f.train].max()
    gap = (start - np.datetime64(tl)) / np.timedelta64(1, "h")
    out.append(dict(window=6, train_last=str(fr[f.train].max()), inference_first=str(fr[f.evaluate].min()),
                    eval_first=str(frozen.START), gap_hours=float(gap),
                    note="rows 2025-12-28 23:00..2025-12-31 are persistence warm-up only; not evaluated"))
    return [check("purge_gap_at_least_73h", all(r["gap_hours"] >= 73 for r in out), folds=out)]


def final_order():
    fz, ev = C.ART / "FINAL_FREEZE.json", C.ART / "eval" / "final_2026"
    if not fz.is_file():
        return [check("final_freeze_before_2026", False, reason="FINAL_FREEZE.json missing")]
    rec = [check("final_freeze_before_2026_evaluation", (not ev.exists()) or ctime(fz) < ctime(ev),
                 final_freeze=_iso(ctime(fz)), eval_2026=_iso(ctime(ev)) if ev.exists() else None)]
    s = ev / "final_2026_summary.json"
    if s.is_file():
        d = C.read_json(s)
        e = d.get("EXISTING_FINAL_A_1735", {})
        rec.append(check("existing_final_tcn_reproduces_archived_V1_ledger",
                         e.get("regression_index_equal") is True and e.get("regression_vs_archived_V1_ledger_max_abs", 1) < 1e-9,
                         max_abs=e.get("regression_vs_archived_V1_ledger_max_abs")))
        a0, ex = d.get("TCN_REF_F0_s0"), e
        if a0:
            diff = abs(a0["layers"]["SLEEVE"]["metrics"]["sharpe"] - ex["layers"]["SLEEVE"]["metrics"]["sharpe"])
            rec.append(check("ablation_A_s0_equals_existing_final_2026", diff < 1e-3, sharpe_abs_diff=diff))
        rec.append(check("final_decision_fixed_before_2026",
                         ctime(C.ART / "analysis" / "phase8_confirmation.json") < ctime(ev)))
    return rec


def tests():
    out = []
    for name in ("study_tests_post.txt", "existing_causality_tests_post.txt", "input_ablation_tests_post.txt"):
        p = OUT / name
        txt = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        last = [ln for ln in txt.splitlines() if " passed" in ln or " failed" in ln]
        out.append(check(f"pytest_{name[:-4]}", "exit 0" in txt and not any("failed" in ln for ln in last),
                         summary=last[-1] if last else None))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, protocol_at = protocol_integrity()
    t, _ = run_timeline(protocol_at)
    rows += t + curve_folds() + seeds() + purge() + final_order() + tests()
    rec = dict(generated_utc=datetime.now(timezone.utc).isoformat(), checks=rows,
               passed=sum(r["status"] == "PASS" for r in rows), failed=sum(r["status"] == "FAIL" for r in rows))
    path = OUT / "audit_checks.json"
    path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["status"], r["check"])
    print(rec["passed"], "passed", rec["failed"], "failed")


if __name__ == "__main__":
    main()
