"""Closed-form Ridge benchmarks on exactly the deep models' rows, inputs and training labels.

  RIDGE_DH      the 21 F1 channels of the decision hour (last window slot)
  RIDGE_L6/L12  the flattened last 6 / 12 hours of the F1 window
  RIDGE_SEQ     the flattened 24 x 21 F1 window (the same information the deep models receive)
  RIDGE_*_F3 / RIDGE_SEQ_F2  the same on the SPOT_ONLY / MASKS representations
All variants use the frozen L24 support (identical origins).

Per fold: features standardised with the fold's training-row mean / sd (training rows only), an
unpenalised intercept, target = exec_train_raw clipped to the fold's archived winsor bounds (the
deep models' target), beta(alpha) = (X'X + alpha * n * I)^-1 X'y on standardised X.
All alphas of the grid are solved from one X'X; OOF scores of every alpha are stored
(scores_by_alpha.npy) and the alpha is chosen on the tuning folds only.  Deterministic; no seed.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
VARIANTS = {"RIDGE_DH": (1, "F1"), "RIDGE_L6": (6, "F1"), "RIDGE_L12": (12, "F1"), "RIDGE_SEQ": (24, "F1"),
            "RIDGE_DH_F3": (1, "F3"), "RIDGE_SEQ_F3": (24, "F3"), "RIDGE_SEQ_F2": (24, "F2")}


def design(values, windows, rows, slots, torch):
    """float64 [n, slots * C] on GPU, chronological slot order, for the given origin rows."""
    idx = torch.as_tensor(np.asarray(windows[rows])[:, 24 - slots:].astype(np.int64), device="cuda:0")
    return values[idx].reshape(len(rows), -1).double()


def run(variant, folds, out_root=None, stage=None, mode="cv"):
    import torch

    slots, rep = VARIANTS[variant]
    torch.set_num_threads(1)
    values_np = D.load_values(mode, rep)
    values = torch.as_tensor(values_np, device="cuda:0")
    windows = np.load(D.frozen_windows_path(mode), mmap_mode="r")
    rows = D.load_rows(mode)
    labels = rows.exec_train_raw.to_numpy(np.float64)
    root = (out_root or C.RUNS) / (variant + ("_FINAL" if mode == "final" else ""))
    root.mkdir(parents=True, exist_ok=True)
    for w in folds:
        out = root / f"w{w}"
        if (out / "fold.json").is_file():
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        fold = D.final_fold() if mode == "final" else D.cv_fold(w)
        y = torch.as_tensor(np.clip(labels[fold.train], *fold.bounds), device="cuda:0")
        p = slots * values_np.shape[1]
        s1 = torch.zeros(p, dtype=torch.float64, device="cuda:0")
        s2 = torch.zeros(p, p, dtype=torch.float64, device="cuda:0")
        n = len(fold.train)
        for o in range(0, n, 200_000):
            x = design(values, windows, fold.train[o: o + 200_000], slots, torch)
            s1 += x.sum(0)
            s2 += x.T @ x
        mu = s1 / n
        cov = s2 / n - torch.outer(mu, mu)
        sd = torch.sqrt(torch.clamp(torch.diag(cov), min=0))
        sd = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
        corr = cov / torch.outer(sd, sd)  # (X_std' X_std) / n
        xy = torch.zeros(p, dtype=torch.float64, device="cuda:0")
        ym = y.mean()
        for o in range(0, n, 200_000):
            x = (design(values, windows, fold.train[o: o + 200_000], slots, torch) - mu) / sd
            xy += x.T @ (y[o: o + 200_000] - ym)
        xy /= n
        betas = torch.stack([torch.linalg.solve(corr + a * torch.eye(p, dtype=torch.float64, device="cuda:0"), xy)
                             for a in ALPHAS])
        scores = []
        for o in range(0, len(fold.evaluate), 200_000):
            x = (design(values, windows, fold.evaluate[o: o + 200_000], slots, torch) - mu) / sd
            scores.append((x @ betas.T + ym).cpu().numpy())
        scores = np.concatenate(scores).T  # [alphas, n_eval]
        if not np.isfinite(scores).all():
            raise AssertionError("nonfinite ridge score")
        C.save_npy(out / "scores_by_alpha.npy", scores.astype(np.float64))
        ev = rows.iloc[fold.evaluate][["timestamp", "symbol"]].reset_index(drop=True)
        ev["origin_index"] = fold.evaluate.astype(np.int64)
        ev["window"] = w
        ev["score"] = scores[ALPHAS.index(1.0)]
        C.save_parquet(out / "predictions.parquet", ev)
        rec = dict(window=w, variant=variant, slots=slots, representation=rep, alphas=list(ALPHAS), features=p, train_rows=n,
                   eval_rows=int(len(fold.evaluate)), winsor_bounds=list(fold.bounds), parameters=p + 1,
                   train_seconds_total=time.perf_counter() - t0, optimizer_steps_total=0,
                   coef_norms=[float(torch.linalg.norm(b)) for b in betas],
                   predictions_sha256=C.sha(out / "predictions.parquet"),
                   scores_sha256=C.sha(out / "scores_by_alpha.npy"))
        C.write_json(out / "fold.json", rec)
        print(json.dumps(dict(variant=variant, window=w, seconds=round(rec["train_seconds_total"], 1))), flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("variant", choices=sorted(VARIANTS))
    a.add_argument("--folds", type=int, nargs="+", required=True)
    a.add_argument("--mode", choices=["cv", "final"], default="cv")
    x = a.parse_args()
    run(x.variant, x.folds, mode=x.mode)


if __name__ == "__main__":
    main()
