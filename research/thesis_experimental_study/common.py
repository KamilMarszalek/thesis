"""Paths, frozen bindings, fold geometry and small helpers for THESIS-EXPERIMENTAL-STUDY.

The study reuses the frozen six-fold replication of TCN_L24 (inputs, folds, labels, per-fold
winsor bounds) and the variant arrays of TCN_L24_INPUT_REPRESENTATION_ABLATION.  Nothing here
writes over an existing file: all writers use exclusive create.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from research.tcn_input_ablation import common as AB

MAIN = AB.MAIN
ART = MAIN / "artifacts" / "THESIS_EXPERIMENTAL_STUDY"
DATA = MAIN / "data" / "processed" / "thesis_experimental_study"
RUNS = ART / "runs"

REPL = AB.REPL
REPL_CONTRACT = AB.REPL_CONTRACT
ABL_ART = AB.ART
ABL_DATA = AB.DATA
FINAL_ART = AB.FINAL_ART
FINAL_DATA = AB.FINAL_DATA

FOLDS = (0, 1, 2, 3, 4, 5)
# Tuning folds (all selection decisions) and confirmation folds (blinded until candidates freeze).
TUNE_FOLDS = (0, 1, 2)
CONFIRM_FOLDS = (3, 4, 5)
HIST_EPOCHS = (11, 8, 9, 8, 7, 15)
FINAL_WINDOW = 6
BATCH_SEED = 1729
ROW_BUDGET = 16384
EVAL_BATCH = 16384
PURGE_HOURS = 73
INNER_VAL_DAYS = 90
HOUR = pd.Timedelta(hours=1)

FOLD_SPAN = {
    0: ("2022-07-01", "2023-01-01"),
    1: ("2023-01-01", "2023-07-01"),
    2: ("2023-07-01", "2024-01-01"),
    3: ("2024-01-01", "2024-07-01"),
    4: ("2024-07-01", "2025-01-01"),
    5: ("2025-01-01", "2025-07-01"),
}


def model_seed(window, seed_set):
    """Same convention as the historical replication and the ablation: 1729 + w + 1000 k."""
    return 1729 + int(window) + 1000 * int(seed_set)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


read_json = AB.read_json
write_json = AB.write_json
save_npy = AB.save_npy
save_parquet = AB.save_parquet
module_at = AB.module_at
torch_settings = AB.torch_settings


def winsor_bounds():
    contract = read_json(REPL_CONTRACT)
    return {w: tuple(contract["training"]["winsor"]["windows"][w]["bounds"]) for w in FOLDS}


def final_winsor_bounds():
    final = read_json(FINAL_ART / "FINAL_TCN_TRAINING_PROTOCOL.json")
    return tuple(final["target"]["winsor_bounds"])


def inner_split(timestamps, train_idx):
    """Chronological inner split of one fold's training origins.

    inner validation = the last INNER_VAL_DAYS days of the outer training window,
    inner train      = training origins whose 73 h label window closes before it starts
                       (t < val_start - 73 h, the same purge rule as outer train / OOF).
    Returns (inner_train_idx, inner_val_idx, record).
    """
    ts = pd.DatetimeIndex(timestamps[train_idx])
    end_excl = ts.max() + HOUR
    val_start = end_excl - pd.Timedelta(days=INNER_VAL_DAYS)
    cut = val_start - pd.Timedelta(hours=PURGE_HOURS)
    tr = train_idx[np.asarray(ts < cut)]
    va = train_idx[np.asarray(ts >= val_start)]
    rec = dict(outer_train_first=str(ts.min()), outer_train_last=str(ts.max()),
               inner_train_last=str(pd.DatetimeIndex(timestamps[tr]).max()),
               inner_val_first=str(val_start), inner_val_last=str(ts.max()),
               inner_train_rows=int(len(tr)), inner_val_rows=int(len(va)),
               purged_rows=int(len(train_idx) - len(tr) - len(va)))
    return tr, va, rec


def env_record():
    import platform
    import sys

    rec = dict(python=sys.version, platform=platform.platform())
    for mod in ("numpy", "pandas", "torch", "pyarrow", "scipy", "sklearn"):
        try:
            rec[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            rec[mod] = f"unavailable: {type(e).__name__}"
    rec["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return rec
