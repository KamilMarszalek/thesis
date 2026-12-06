"""Configuration space, run naming and spec writing of THESIS-EXPERIMENTAL-STUDY.

Everything an experiment can be is defined here before the protocol freeze; later phases only
*select* among these definitions with the frozen rules (select.py).
"""

import copy

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D
from research.thesis_experimental_study import models as M

DEFAULTS = dict(representation="F1", length=24, loss="L3", lr=1e-3, weight_decay=1e-4, clip=1.0)
CURVE = dict(type="curve", max=12)
HIST = dict(type="fixed", epochs={str(w): e for w, e in enumerate(C.HIST_EPOCHS)})

# Phase 3 screening: three capacities per family (S ~1.5-2.8k, M ~5k = TCN-matched, L ~18-20k)
# at lr 1e-3 plus M at lr 3e-4.  LINEAR has one capacity (two learning rates).
FAMILY = {
    "TCN": {"S": dict(hidden=8, dilations=[1, 2, 4], kernel=3, head=16, dropout=0.1),
            "M": dict(hidden=16, dilations=[1, 2, 4], kernel=3, head=16, dropout=0.1),
            "L": dict(hidden=32, dilations=[1, 2, 4], kernel=3, head=16, dropout=0.1)},
    "LSTM": {"S": dict(hidden=16, layers=1, head=16, dropout=0.1),
             "M": dict(hidden=24, layers=1, head=16, dropout=0.1),
             "L": dict(hidden=56, layers=1, head=16, dropout=0.1)},
    "GRU": {"S": dict(hidden=16, layers=1, head=16, dropout=0.1),
            "M": dict(hidden=32, layers=1, head=16, dropout=0.1),
            "L": dict(hidden=64, layers=1, head=16, dropout=0.1)},
    "TRANSFORMER": {"S": dict(d_model=8, layers=2, heads=2, ffn=16, head=16, dropout=0.1, pos="sinusoidal"),
                    "M": dict(d_model=16, layers=2, heads=2, ffn=32, head=16, dropout=0.1, pos="sinusoidal"),
                    "L": dict(d_model=32, layers=2, heads=4, ffn=64, head=16, dropout=0.1, pos="sinusoidal")},
    "MLP": {"S": dict(hidden=[4], head=16, dropout=0.1),
            "M": dict(hidden=[10], head=16, dropout=0.1),
            "L": dict(hidden=[36], head=16, dropout=0.1)},
    "LINEAR": {"M": dict()},
}
DEEP = ("MLP", "LSTM", "GRU", "TCN", "TRANSFORMER")
SCREEN = {f: ([("S", 1e-3), ("M", 1e-3), ("L", 1e-3), ("M", 3e-4)] if f != "LINEAR" else [("M", 1e-3), ("M", 3e-4)])
          for f in FAMILY}


def lr_tag(lr):
    return {1e-3: "lr1e-3", 3e-4: "lr3e-4", 1e-4: "lr1e-4"}.get(lr, f"lr{lr:g}")


def spec(family, model, *, representation="F1", length=24, loss="L3", lr=1e-3, weight_decay=1e-4,
         epochs=CURVE, seed_set=0, folds=C.TUNE_FOLDS, mode="cv", common48=False, stage="STUDY", label=""):
    return dict(stage=stage, label=label, mode=mode, family=family, model=copy.deepcopy(model),
                representation=representation, length=int(length), common48=bool(common48), loss=loss, lr=float(lr),
                weight_decay=float(weight_decay), clip=1.0, epochs=copy.deepcopy(epochs), seed_set=int(seed_set),
                folds=[int(w) for w in folds])


def write_spec(run_id, s):
    """Exclusive create; an existing spec must be identical (resume), never overwritten."""
    path = C.ART / "specs" / f"{run_id}.json"
    if path.is_file():
        if C.read_json(path) != s:
            raise ValueError(f"spec {run_id} exists with different content")
        return path
    return C.write_json(path, s)


def describe(family, model, representation="F1", length=24):
    return M.describe(family, D.REPRESENTATIONS[representation]["width"], length, **model)


# ---------------------------------------------------------------- Phase 4 sweeps (one at a time)


def _variant(ref, **kw):
    v = copy.deepcopy(ref)
    v.update(kw)
    return v


def sweeps(family, ref):
    """{name: model kwargs} one-at-a-time variants around the reference (max 12)."""
    out = {}
    if family == "TCN":
        for h in (8, 16, 32, 64):
            out[f"hidden{h}"] = _variant(ref, hidden=h)
        for name, d in (("blocks2", [1, 2]), ("blocks3", [1, 2, 4]), ("blocks4", [1, 2, 4, 8])):
            out[name] = _variant(ref, dilations=d)
        for k in (2, 3, 5):
            out[f"kernel{k}"] = _variant(ref, kernel=k)
        out["dil111"] = _variant(ref, dilations=[1] * len(ref["dilations"]))
        for p in (0.0, 0.1, 0.2):
            out[f"dropout{p:g}"] = _variant(ref, dropout=p)
    elif family in ("LSTM", "GRU"):
        for h in (16, 32, 64, 128):
            out[f"hidden{h}"] = _variant(ref, hidden=h)
        for n in (1, 2, 3):
            out[f"layers{n}"] = _variant(ref, layers=n)
        for p in (0.0, 0.1, 0.2):
            out[f"dropout{p:g}"] = _variant(ref, dropout=p)
        for hd in (0, 16, 32):
            out[f"head{hd}"] = _variant(ref, head=hd)
    elif family == "TRANSFORMER":
        d = ref["d_model"]
        for dm in (16, 32, 64):
            heads = ref["heads"] if dm % ref["heads"] == 0 else 2
            out[f"dmodel{dm}"] = _variant(ref, d_model=dm, heads=heads, ffn=2 * dm)
        for n in (1, 2, 3):
            out[f"layers{n}"] = _variant(ref, layers=n)
        for h in (1, 2, 4):
            if d % h == 0:
                out[f"heads{h}"] = _variant(ref, heads=h)
        out["ffn4x"] = _variant(ref, ffn=4 * d)
        for p in (0.0, 0.1, 0.2):
            out[f"dropout{p:g}"] = _variant(ref, dropout=p)
        out["pos_learned"] = _variant(ref, pos="learned")
        for hd in (0, 32):
            out[f"head{hd}"] = _variant(ref, head=hd)
    elif family == "MLP":
        w = ref["hidden"][0]
        for n in (1, 2, 3):
            out[f"layers{n}"] = _variant(ref, hidden=[w] * n)
        for h in (4, 10, 36, 128):
            out[f"width{h}"] = _variant(ref, hidden=[h] * len(ref["hidden"]))
        for p in (0.0, 0.1, 0.2):
            out[f"dropout{p:g}"] = _variant(ref, dropout=p)
        for hd in (0, 16, 32):
            out[f"head{hd}"] = _variant(ref, head=hd)
    # drop variants identical to the reference
    uniq = {}
    for k, v in out.items():
        if v != ref and v not in uniq.values():
            uniq[k] = v
    if len(uniq) > 14:
        raise AssertionError("sweep budget exceeded")
    return uniq


def tcn_cover(model, length=48):
    """TCN used in the sequence-length study: doubling dilations until the RF covers `length`."""
    k = model["kernel"]
    dil = []
    while 1 + sum(2 * (k - 1) * d for d in dil) < length:
        dil.append(2 ** len(dil))
    if len(dil) < len(model["dilations"]):
        dil = [2 ** i for i in range(len(model["dilations"]))]
    return _variant(model, dilations=dil)


def configurations_record():
    rec = {"defaults": DEFAULTS, "curve": CURVE, "historical_epochs": HIST, "screen": {}, "sweep_examples": {}}
    for fam, cfgs in FAMILY.items():
        rec["screen"][fam] = {}
        for cap, lr in SCREEN[fam]:
            rec["screen"][fam][f"{cap}_{lr_tag(lr)}"] = dict(model=cfgs[cap], lr=lr, **describe(fam, cfgs[cap]))
        if fam != "LINEAR":
            rec["sweep_examples"][fam] = {k: dict(model=v, **describe(fam, v)) for k, v in sweeps(fam, cfgs["M"]).items()}
    return rec
