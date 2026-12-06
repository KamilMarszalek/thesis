"""Evaluation label (execution_72h, data/processed/xsec4) aligned to the CV rows table.

Built once, after the protocol freeze rules for blinding are in place; the trainer never reads
it.  Values come from the same files and the same exact (timestamp, symbol) join as the frozen
ablation evaluation (research.tcn_input_ablation.evaluate.cv_labels).
"""

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D

LABEL_FILE = C.DATA / "cv" / "eval_label_execution_72h.npy"


def build():
    from research.tcn_input_ablation.evaluate import cv_labels

    rows = D.load_rows("cv", ("timestamp", "symbol"))
    lab = cv_labels()
    q = rows.merge(lab, on=["timestamp", "symbol"], how="left", validate="one_to_one")
    arr = q.execution_72h.to_numpy(np.float64)
    C.save_npy(LABEL_FILE, arr)
    rec = dict(rows=int(len(arr)), finite=int(np.isfinite(arr).sum()), sha256=C.sha(LABEL_FILE),
               source="research.tcn_input_ablation.evaluate.cv_labels (xsec4 execution_72h, 2022-07..2025-06)")
    C.write_json(C.ART / "inputs" / "eval_label_build.json", rec)
    return rec


def load():
    return np.load(LABEL_FILE)


if __name__ == "__main__":
    print(build())
