"""Spec writing per phase and the sequential, resumable GPU queue.

  python -B -m research.thesis_experimental_study.orchestrate plan <phase>     write specs + queue
  python -B -m research.thesis_experimental_study.orchestrate run <queue>      execute a queue

A queue (ART/queue/<name>.json) is an ordered list of jobs; a job is either a group of run ids of
one configuration (its seeds, one process) or a Ridge variant.  The runner skips completed jobs,
records every attempt in ART/queue/<name>.ledger.jsonl and stops starting new jobs once the
phase's wall-clock cap (protocol section 8) is reached; unstarted jobs are then NOT_RUN_BUDGET.
"""

import argparse
import json
import subprocess
import sys
import time

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import plan as P

PY = str(C.MAIN / ".venv" / "Scripts" / "python.exe")
QUEUE = C.ART / "queue"
LOGS = C.ART / "logs"


def config_key(spec):
    s = {k: v for k, v in spec.items() if k not in ("stage", "label", "seed_set", "folds")}
    return C.sha_json(s)[:12]


def existing_specs():
    out = {}
    for p in sorted((C.ART / "specs").glob("*.json")):
        out[p.stem] = C.read_json(p)
    return out


def find_runs(spec, seeds):
    """Existing run ids with the same configuration and fold set for the given seed sets."""
    key, found = config_key(spec), {}
    for rid, s in existing_specs().items():
        if config_key(s) == key and set(spec["folds"]) <= set(s["folds"]) and s["seed_set"] in seeds:
            found.setdefault(s["seed_set"], rid)
    return found


def ensure(prefix, spec, seeds):
    """Run ids for `seeds`; reuse identical configurations, else write new specs."""
    have = find_runs(spec, seeds)
    ids = []
    for k in seeds:
        if k in have:
            ids.append(have[k])
            continue
        rid = f"{prefix}_s{k}"
        P.write_spec(rid, dict(spec, seed_set=int(k)))
        ids.append(rid)
    return ids


def write_queue(name, jobs, cap_hours):
    path = QUEUE / f"{name}.json"
    rec = dict(name=name, cap_hours=cap_hours, jobs=jobs)
    if path.is_file():
        if C.read_json(path) != rec:
            raise ValueError(f"queue {name} exists with different content")
        return path
    return C.write_json(path, rec)


# ------------------------------------------------------------------ phase plans (2, 3, ridge)


def plan_phase2():
    jobs = []
    for rep in ("F3", "F4", "F5"):
        s = P.spec("TCN", P.FAMILY["TCN"]["M"], representation=rep, epochs=P.HIST, folds=C.FOLDS,
                   stage="STUDY", label=f"P2 representation {rep} on the reference TCN (historical recipe)")
        jobs.append(dict(kind="runs", runs=ensure(f"P2_TCN_{rep}_HIST", s, range(5))))
    return write_queue("P2_representation", jobs, 3.0)


def plan_phase3():
    jobs = []
    order = ("LINEAR", "MLP", "LSTM", "GRU", "TCN", "TRANSFORMER")  # cheap first; all are run
    for fam in order:
        for cap, lr in P.SCREEN[fam]:
            s = P.spec(fam, P.FAMILY[fam][cap], lr=lr, epochs=P.CURVE, folds=C.TUNE_FOLDS, stage="STUDY",
                       label=f"P3 screening {fam} {cap} {P.lr_tag(lr)}")
            jobs.append(dict(kind="runs", runs=ensure(f"P3_{fam}_{cap}_{P.lr_tag(lr)}", s, range(3))))
    return write_queue("P3_screening", jobs, 9.0)


def plan_ridge():
    from research.thesis_experimental_study.ridge import VARIANTS

    jobs = [dict(kind="ridge", variant=v, folds=list(C.FOLDS), mode="cv") for v in VARIANTS]
    return write_queue("RIDGE_cv", jobs, 2.0)


PLANS = {"P2": plan_phase2, "P3": plan_phase3, "RIDGE": plan_ridge}


# ------------------------------------------------------------------ runner


def job_done(job):
    if job["kind"] == "runs":
        return all((C.RUNS / r / "completed.json").is_file() for r in job["runs"])
    root = C.RUNS / (job["variant"] + ("_FINAL" if job.get("mode") == "final" else ""))
    folds = job["folds"] if job.get("mode") != "final" else [6]
    return all((root / f"w{w}" / "fold.json").is_file() for w in folds)


def job_cmd(job):
    if job["kind"] == "runs":
        return [PY, "-B", "-m", "research.thesis_experimental_study.train", *job["runs"]]
    return [PY, "-B", "-m", "research.thesis_experimental_study.ridge", job["variant"], "--folds",
            *map(str, job["folds"]), "--mode", job.get("mode", "cv")]


def job_name(job):
    return job["runs"][0].rsplit("_s", 1)[0] if job["kind"] == "runs" else job["variant"] + "_" + job.get("mode", "cv")


def run_queue(name):
    q = C.read_json(QUEUE / f"{name}.json")
    ledger = QUEUE / f"{name}.ledger.jsonl"
    spent = 0.0
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            spent += json.loads(line).get("seconds", 0.0)
    LOGS.mkdir(parents=True, exist_ok=True)
    for job in q["jobs"]:
        if job_done(job):
            continue
        if spent >= q["cap_hours"] * 3600:
            with ledger.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(job=job_name(job), status="NOT_RUN_BUDGET", seconds=0.0,
                                        spent_hours=spent / 3600)) + "\n")
            continue
        t0 = time.time()
        log = LOGS / f"{job_name(job)}.{int(t0)}.log"
        with log.open("x", encoding="utf-8") as f:
            rc = subprocess.call(job_cmd(job), cwd=C.MAIN, stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        spent += dt
        status = "COMPLETED" if rc == 0 and job_done(job) else "FAILED"
        with ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(job=job_name(job), status=status, returncode=rc, seconds=dt, log=str(log),
                                    finished=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n")
        print(json.dumps(dict(job=job_name(job), status=status, minutes=round(dt / 60, 1),
                              spent_hours=round(spent / 3600, 2))), flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["plan", "run"])
    a.add_argument("name")
    x = a.parse_args()
    if x.action == "plan":
        print(PLANS[x.name]())
    else:
        for n in x.name.split(","):
            run_queue(n)


if __name__ == "__main__":
    sys.exit(main())
