"""Stage I0: build and verify the study's derived inputs (never over a frozen file).

  windows   L = 48 same-asset exact-hour windows for cv and final; the builder must reproduce the
            frozen L = 24 windows bit for bit before anything is written; the last 24 slots of
            every valid L = 48 window must equal the frozen L = 24 window of the same origin
  checks    representation columns equal the frozen arrays; label array alignment record
"""

import argparse
import json

import numpy as np

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D


def stage_windows():
    rec = {}
    for mode in ("cv", "final"):
        frozen = np.asarray(np.load(D.frozen_windows_path(mode), mmap_mode="r"))
        w24 = D.build_windows(mode, 24)
        same24 = bool(np.array_equal(frozen, w24))
        if not same24:
            raise AssertionError(f"{mode}: builder does not reproduce the frozen L24 windows")
        w48 = D.build_windows(mode, 48)
        v48 = w48[:, 0] >= 0
        if not np.array_equal(w48[v48, 24:], frozen[v48]):
            raise AssertionError(f"{mode}: L48 suffix differs from frozen L24")
        if (w48[v48] < 0).any() or not (w48[~v48] == -1).all():
            raise AssertionError("partial window")
        path = C.save_npy(D.long_windows_path(mode, 48), w48)
        rows = D.load_rows(mode, ("timestamp", "symbol", "input_ready"))
        ready = rows.input_ready.to_numpy()
        rec[mode] = dict(builder_reproduces_frozen_L24_bitwise=same24, frozen_L24_sha256=C.sha(D.frozen_windows_path(mode)),
                         L48_valid_rows=int(v48.sum()), L24_valid_rows=int((frozen[:, 0] >= 0).sum()),
                         L48_valid_and_input_ready=int((v48 & ready).sum()),
                         input_ready_rows=int(ready.sum()), L48_suffix_equals_L24=True,
                         L48_path=str(path), L48_sha256=C.sha(path))
        if mode == "cv":
            for w in C.FOLDS:
                f = D.cv_fold(w)
                rec[mode][f"w{w}"] = dict(train=int(len(f.train)), train_L48=int(v48[f.train].sum()),
                                          oof=int(len(f.evaluate)), oof_L48=int(v48[f.evaluate].sum()))
        else:
            f = D.final_fold()
            rec[mode]["w6"] = dict(train=int(len(f.train)), train_L48=int(v48[f.train].sum()),
                                   infer=int(len(f.evaluate)), infer_L48=int(v48[f.evaluate].sum()))
    C.write_json(C.ART / "inputs" / "windows_build.json", rec)
    print(json.dumps(rec, indent=1))


def stage_checks():
    rec = {}
    for mode in ("cv", "final"):
        b = np.load(D.base_array_path(mode, "B"), mmap_mode="r")
        a = np.load(D.base_array_path(mode, "A"), mmap_mode="r")
        r = {}
        for key, spec in D.REPRESENTATIONS.items():
            v = D.load_values(mode, key)
            if spec["base"] == "B" and spec["cols"] is not None:
                same = bool(np.array_equal(v.view(np.uint32), np.asarray(b[:, spec["cols"]]).view(np.uint32)))
            else:
                src = np.load(D.base_array_path(mode, spec["base"]), mmap_mode="r")
                same = bool(np.array_equal(v.view(np.uint32), np.asarray(src).view(np.uint32)))
            r[key] = dict(width=int(v.shape[1]), channels=spec["channels"], equals_frozen_columns_bitwise=same,
                          base_sha256=C.sha(D.base_array_path(mode, spec["base"])))
        r["F1_equals_F0_first21_bitwise"] = bool(np.array_equal(np.asarray(a[:, :21]).view(np.uint32),
                                                                np.asarray(b).view(np.uint32)))
        rec[mode] = r
    C.write_json(C.ART / "inputs" / "representation_checks.json", rec)
    print(json.dumps(rec, indent=1)[:3000])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["windows", "checks"])
    {"windows": stage_windows, "checks": stage_checks}[p.parse_args().stage]()
