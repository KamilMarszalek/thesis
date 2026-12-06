"""Train one run specification on a set of folds (one fresh process per call).

A run spec (JSON, written once by the planner) fixes: family + model kwargs, representation,
sequence length (+ common L48 support), loss, optimiser, epoch rule, seed set, mode.

Epoch rules
  fixed  {"type": "fixed", "epochs": {w: E}}           historical recipe: train the full outer
                                                          training window for E epochs
  es     {"type": "es", "max": 20, "patience": 5}       inner split (last 90 days of the outer
         training window, 73 h purge): train inner-train up to `max` epochs, inner-validation
         Rank IC (score vs raw training label, >= 20 assets) after every epoch, stop after
         `patience` epochs without improvement, E* = first argmax; then re-initialise with the
         same seed and refit the full outer training window for exactly E* epochs.
  curve  {"type": "curve", "max": 12}                   tuning folds only (w0..w2): train the
         full outer window for `max` epochs and score the OOF rows after every epoch
         (scores_by_epoch.npy).  Epoch selection happens later, across folds and seeds, on the
         tuning folds only; confirmation folds and 2026 always use a fixed epoch count.
Within a fold, the evaluated rows never influence that fold's checkpoint (es/fixed); curve
snapshots are tuning data by construction.

Everything not in the spec is the frozen TCN recipe: batcher.build_plan (whole timestamps,
16 384-row budget, plan seed 1729), AdamW(lr, wd 1e-4), clip 1.0, float32, last-epoch weights,
per-fold archived winsor bounds of the training label.

Output: RUNS/<run_id>/w<w>/{epochs.jsonl, model.pt, predictions.parquet, fold.json}; a fold is
skipped when fold.json exists, so an interrupted run resumes at the next fold.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D
from research.thesis_experimental_study import losses as LS
from research.thesis_experimental_study import models as M


def spec_path(run_id):
    return C.ART / "specs" / f"{run_id}.json"


def check_protocol(spec):
    """Runs of the study proper require the frozen protocol and unchanged frozen code."""
    if spec.get("stage") == "BENCHMARK":
        return None
    proto = C.ART / "EXPERIMENT_PROTOCOL.json"
    rec = C.read_json(C.ART / "PROTOCOL_FREEZE.json")
    if C.sha(proto) != rec["protocol_json_sha256"]:
        raise ValueError("protocol changed after freeze")
    for path, digest in rec["code_sha256"].items():
        if C.sha(C.MAIN / path) != digest:
            raise ValueError(f"code differs from frozen protocol: {path}")
    return rec["protocol_json_sha256"]


def ic_by_timestamp(stamps_ns, scores, labels, min_assets=20):
    """Spearman per timestamp (average ranks) -> mean IC over timestamps with >= min_assets."""
    f = pd.DataFrame(dict(t=stamps_ns, s=scores, y=labels))
    f = f[np.isfinite(f.y)]
    g = f.groupby("t", sort=False)
    f["n"] = g.s.transform("size")
    f = f[f.n >= min_assets]
    g = f.groupby("t", sort=False)
    f["rs"] = g.s.rank(method="average")
    f["ry"] = g.y.rank(method="average")
    g = f.groupby("t", sort=False)
    ms, my = g.rs.transform("mean"), g.ry.transform("mean")
    f["xy"], f["xx"], f["yy"] = (f.rs - ms) * (f.ry - my), (f.rs - ms) ** 2, (f.ry - my) ** 2
    s = f.groupby("t", sort=False)[["xy", "xx", "yy"]].sum()
    ic = (s.xy / np.sqrt(s.xx * s.yy)).where((s.xx > 0) & (s.yy > 0)).dropna()
    return float(ic.mean()), int(len(ic))


class Context:
    """GPU-resident source values and windows for one (mode, representation, length)."""

    def __init__(self, spec, torch):
        self.torch = torch
        mode, rep, length = spec["mode"], spec["representation"], int(spec["length"])
        common48 = bool(spec.get("common48", False))
        self.values_np = D.load_values(mode, rep)
        win, support = D.windows(mode, length, common48=common48)
        self.support = support
        self.rows = D.load_rows(mode)
        self.stamps_ns = pd.DatetimeIndex(self.rows.timestamp).as_unit("ns").asi8
        self.labels = self.rows.exec_train_raw.to_numpy(np.float64)
        self.values = torch.as_tensor(self.values_np, device="cuda:0")
        self.windows_np = win
        self.windows = torch.as_tensor(np.asarray(win), device="cuda:0")
        self.width, self.length = self.values_np.shape[1], length
        self.input_record = dict(values=str(D.base_array_path(mode, D.REPRESENTATIONS[rep]["base"])),
                                 columns=D.REPRESENTATIONS[rep]["cols"], channels=D.REPRESENTATIONS[rep]["channels"],
                                 windows=("frozen L24" if (length == 24 and not common48) else
                                          str(D.long_windows_path(mode, 48)) + f" last {length} slots"),
                                 common48=common48)

    def batch(self, origin_rows_gpu):
        idx = self.windows[origin_rows_gpu].long()
        return self.values[idx]  # [B, L, C]

    def check_rows(self, rows):
        w = np.asarray(self.windows_np[rows])
        if (w < 0).any():
            raise AssertionError("an origin without a complete window entered a fold")
        if not self.rows.input_ready.to_numpy()[rows].all():
            raise AssertionError("origin not input_ready")


def fit(ctx, spec, train_rows, epochs, seed, bounds, log, phase, val_rows=None, patience=None, on_epoch=None):
    """Train from scratch; returns (model, history, stats).  With val_rows: track inner IC,
    stop after `patience` epochs without improvement and return the best epoch number."""
    torch = ctx.torch
    from research.xsec_ranking import batcher

    train = ctx.rows.iloc[train_rows]
    if not train.timestamp.is_monotonic_increasing:
        raise AssertionError("training rows must be in canonical order")
    sizes = train.groupby("timestamp", sort=True).size().to_numpy(dtype=np.int64)
    offsets = batcher.offsets_of(sizes)
    y = np.clip(ctx.labels[train_rows], *bounds)
    loss_name = spec["loss"]
    std = None
    if loss_name == "L0":
        std = (float(y.mean()), float(y.std()))
        y = (y - std[0]) / std[1]
    targets = y.astype(np.float32)
    if not np.isfinite(targets).all():
        raise AssertionError("nonfinite target")
    tgt = torch.as_tensor(targets, device="cuda:0")
    rows_gpu = torch.as_tensor(np.asarray(train_rows, dtype=np.int64), device="cuda:0")
    plan = batcher.build_plan(sizes, epochs=epochs, budget=C.ROW_BUDGET, seed=C.BATCH_SEED)
    if not batcher.check_plan(plan, sizes)["every_timestamp_once_per_epoch"]:
        raise AssertionError("plan check failed")
    torch.manual_seed(seed)
    model = M.build(spec["family"], ctx.width, ctx.length, **spec["model"]).to("cuda:0")
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec.get("weight_decay", 1e-4))
    hist, best, best_ep, steps, nonfinite = [], -np.inf, 0, 0, 0
    t0 = time.perf_counter()
    for ep in range(epochs):
        es = time.perf_counter()
        model.train()
        losses, seen, gmax = [], 0, 0.0
        for b in plan[ep]:
            local = batcher.rows_of(b, offsets, sizes)
            lt = torch.as_tensor(local, device="cuda:0")
            x = ctx.batch(rows_gpu[lt])
            grid, mask = LS.padded_index(sizes[b], torch.device("cuda:0"))
            score = model(x).squeeze(-1)
            loss = LS.loss_value(loss_name, LS.pad(score, grid, mask), LS.pad(tgt[lt], grid, mask), mask)
            if not bool(torch.isfinite(loss)):
                nonfinite += 1
                raise RuntimeError(f"nonfinite loss {phase} epoch {ep + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.get("clip", 1.0))
            if not bool(torch.isfinite(gn)):
                raise RuntimeError(f"nonfinite gradient {phase} epoch {ep + 1}")
            gmax = max(gmax, float(gn))
            opt.step()
            steps += 1
            losses.append(float(loss.item()))
            seen += len(local)
        if seen != len(train):
            raise AssertionError("epoch did not visit every row once")
        rec = dict(phase=phase, epoch=ep + 1, mean_loss=float(np.mean(losses)), steps=len(plan[ep]),
                   max_grad_norm_preclip=gmax, seconds=time.perf_counter() - es)
        if val_rows is not None:
            s = score_rows(ctx, model, val_rows)
            ic, n = ic_by_timestamp(ctx.stamps_ns[val_rows], s, ctx.labels[val_rows])
            rec.update(inner_val_ic=ic, inner_val_timestamps=n)
            if ic > best:
                best, best_ep = ic, ep + 1
        if on_epoch is not None:
            rec.update(on_epoch(model, ep + 1))
        hist.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if val_rows is not None and patience is not None and ep + 1 - best_ep >= patience:
            break
    torch.cuda.synchronize()
    stats = dict(seconds=time.perf_counter() - t0, steps=steps, epochs_run=len(hist), target_standardization=std,
                 rows=int(len(train)), timestamps=int(len(sizes)), best_epoch=best_ep if val_rows is not None else None,
                 best_inner_val_ic=float(best) if val_rows is not None else None)
    return model, hist, stats


def score_rows(ctx, model, rows):
    torch = ctx.torch
    model.eval()
    out = []
    rows_gpu = torch.as_tensor(np.asarray(rows, dtype=np.int64), device="cuda:0")
    with torch.no_grad():
        for off in range(0, len(rows), C.EVAL_BATCH):
            out.append(model(ctx.batch(rows_gpu[off: off + C.EVAL_BATCH])).squeeze(-1).double().cpu().numpy())
    model.train()
    s = np.concatenate(out) if out else np.zeros(0)
    if not np.isfinite(s).all():
        raise AssertionError("nonfinite score")
    return s


def run_fold(ctx, spec, w, out):
    torch = ctx.torch
    fold = D.final_fold(ctx.support) if spec["mode"] == "final" else D.cv_fold(w, ctx.support)
    ctx.check_rows(fold.train)
    ctx.check_rows(fold.evaluate)
    seed = C.model_seed(w, spec["seed_set"])
    rule = spec["epochs"]
    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        es_stats, inner, curve, on_epoch = None, None, None, None
        if rule["type"] == "fixed":
            epochs = int(rule["epochs"][str(w)])
        elif rule["type"] == "curve":
            if spec["mode"] != "cv" or w not in C.TUNE_FOLDS:
                raise AssertionError("learning curves are allowed on tuning folds only")
            from research.thesis_experimental_study import labels as LB

            eval_label = LB.load()[fold.evaluate]
            curve = np.zeros((int(rule["max"]), len(fold.evaluate)), dtype=np.float32)

            def on_epoch(model, e):
                s = score_rows(ctx, model, fold.evaluate)
                curve[e - 1] = s.astype(np.float32)
                ic, n = ic_by_timestamp(ctx.stamps_ns[fold.evaluate], s, eval_label)
                ic_tr, _ = ic_by_timestamp(ctx.stamps_ns[fold.evaluate], s, ctx.labels[fold.evaluate])
                return dict(oof_ic_execution_72h=ic, oof_ic_train_label=ic_tr, oof_timestamps=n)

            epochs = int(rule["max"])
        else:
            itr, iva, inner = C.inner_split(ctx.rows.timestamp.to_numpy(), fold.train)
            _, _, es_stats = fit(ctx, spec, itr, int(rule["max"]), seed, fold.bounds, log, "inner",
                                 val_rows=iva, patience=int(rule["patience"]))
            epochs = int(es_stats["best_epoch"])
            if epochs < 1:
                raise AssertionError("no epoch selected")
        model, hist, stats = fit(ctx, spec, fold.train, epochs, seed, fold.bounds, log, "refit" if es_stats else "fit",
                                 on_epoch=on_epoch)
    if curve is not None:
        C.save_npy(out / "scores_by_epoch.npy", curve)
    ck = out / "model.pt"
    with ck.open("xb") as f:
        torch.save(model.state_dict(), f)
    scorer = M.build(spec["family"], ctx.width, ctx.length, **spec["model"]).to("cuda:0")
    scorer.load_state_dict(torch.load(ck, map_location="cuda:0", weights_only=True), strict=True)
    torch.cuda.synchronize()
    i0 = time.perf_counter()
    s = score_rows(ctx, scorer, fold.evaluate)
    torch.cuda.synchronize()
    infer_s = time.perf_counter() - i0
    ev = ctx.rows.iloc[fold.evaluate][["timestamp", "symbol"]].reset_index(drop=True)
    ev["origin_index"] = fold.evaluate.astype(np.int64)
    ev["window"] = w
    ev["score"] = s
    C.save_parquet(out / "predictions.parquet", ev)
    nparam = M.parameter_count(scorer)
    rec = dict(window=w, seed=seed, epochs=epochs, parameters=nparam, describe=M.describe(
        spec["family"], ctx.width, ctx.length, **spec["model"]), train_rows=int(len(fold.train)),
        eval_rows=int(len(fold.evaluate)), winsor_bounds=list(fold.bounds), inner_split=inner, es=es_stats,
        fit=stats, final_epoch_mean_loss=hist[-1]["mean_loss"],
        optimizer_steps_total=int(stats["steps"] + (es_stats["steps"] if es_stats else 0)),
        train_seconds_total=float(stats["seconds"] + (es_stats["seconds"] if es_stats else 0)),
        inference_seconds=infer_s, inference_rows_per_second=float(len(fold.evaluate) / max(infer_s, 1e-9)),
        cuda_peak_memory_bytes=int(torch.cuda.max_memory_allocated()), wall_seconds=time.perf_counter() - t_all,
        curve_epochs=int(rule["max"]) if curve is not None else None,
        curve_oof_ic=[h.get("oof_ic_execution_72h") for h in hist] if curve is not None else None,
        checkpoint_sha256=C.sha(ck), predictions_sha256=C.sha(out / "predictions.parquet"))
    C.write_json(out / "fold.json", rec)
    return rec


_CTX = {}


def context(spec, torch):
    """One GPU context per (mode, representation, length, support) and process."""
    key = (spec["mode"], spec["representation"], int(spec["length"]), bool(spec.get("common48", False)))
    if key not in _CTX:
        _CTX.clear()
        torch.cuda.empty_cache()
        _CTX[key] = Context(spec, torch)
    return _CTX[key]


def run(run_id, folds=None, spec=None, root=None):
    import torch

    spec = spec or C.read_json(spec_path(run_id))
    proto_sha = check_protocol(spec)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    torch.backends.mha.set_fastpath_enabled(False)  # same code path in train and eval
    root = Path(root or C.RUNS) / run_id
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "started.json").exists():
        C.write_json(root / "started.json", dict(run_id=run_id, spec=spec, spec_sha256=C.sha_json(spec),
                                                 protocol_sha256=proto_sha, runtime=C.torch_settings(torch),
                                                 environment=C.env_record(), trainer_sha256=C.sha(__file__)))
    folds = folds if folds is not None else spec["folds"]
    ctx = None
    for w in folds:
        out = root / f"w{w}"
        if (out / "fold.json").is_file():
            continue
        if out.exists():  # interrupted attempt: keep it, retry beside it
            out.rename(root / f"w{w}_interrupted_{int(time.time())}")
        out.mkdir(parents=True)
        if ctx is None:
            ctx = context(spec, torch)
        try:
            rec = run_fold(ctx, spec, int(w), out)
            print(json.dumps(dict(run=run_id, window=w, epochs=rec["epochs"], params=rec["parameters"],
                                  train_s=round(rec["train_seconds_total"], 1))), flush=True)
        except Exception as e:
            C.write_json(out / "failure.json", dict(type=type(e).__name__, error=str(e), traceback=traceback.format_exc()))
            raise
    done = all((root / f"w{w}" / "fold.json").is_file() for w in spec["folds"])
    if done and not (root / "completed.json").exists():
        recs = [C.read_json(root / f"w{w}" / "fold.json") for w in spec["folds"]]
        C.write_json(root / "completed.json", dict(status="COMPLETED", run_id=run_id, folds=list(spec["folds"]),
                                                   parameters=recs[0]["parameters"],
                                                   train_seconds=sum(r["train_seconds_total"] for r in recs),
                                                   optimizer_steps=sum(r["optimizer_steps_total"] for r in recs)))
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_ids", nargs="+")
    p.add_argument("--folds", type=int, nargs="*")
    a = p.parse_args()
    for rid in a.run_ids:  # several runs (e.g. the seeds of one configuration) share one process
        run(rid, a.folds)


if __name__ == "__main__":
    sys.exit(main())
