"""Inputs of the study: representations F0..F5, sequence windows, rows, folds, GPU residency.

Representations (column subsets of frozen arrays; no value is recomputed here):
  F0 BASELINE           13 spot + 8 regime + constant metrics_available   22  (frozen A array)
  F1 NO_CONSTANT        13 spot + 8 regime                                21  (ablation B array)
  F2 MISSINGNESS_MASKS  F1 + 8 availability masks (lag 48 h)              29  (ablation C array)
  F3 SPOT_ONLY          13 spot                                           13  (F1[:, :13])
  F4 SPOT_BTC           13 spot + 6 BTC regime                            19  (F1[:, :19])
  F5 SPOT_ETH           13 spot + 2 ETH regime                            15  (F1[:, 13 spot, 19, 20])

Windows: L = 24 uses the frozen builder indices.  L in {6, 12, 48} uses a same-asset exact-hour
window built from the frozen source keys (build_windows below), validated against the frozen
L = 24 indices bit for bit.  The sequence-length study uses the common support of L = 48 and
slices the last L slots, so every length sees the same origins.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.tcn_input_ablation.variants import MASKS, REGIME8, SPOT

REPRESENTATIONS = {
    "F0": dict(name="BASELINE", base="A", cols=None, channels=[*SPOT, *REGIME8, "metrics_available"]),
    "F1": dict(name="NO_CONSTANT", base="B", cols=None, channels=[*SPOT, *REGIME8]),
    "F2": dict(name="MISSINGNESS_MASKS", base="C", cols=None, channels=[*SPOT, *REGIME8, *MASKS]),
    "F3": dict(name="SPOT_ONLY", base="B", cols=list(range(13)), channels=list(SPOT)),
    "F4": dict(name="SPOT_BTC", base="B", cols=list(range(19)), channels=[*SPOT, *REGIME8[:6]]),
    "F5": dict(name="SPOT_ETH", base="B", cols=[*range(13), 19, 20], channels=[*SPOT, *REGIME8[6:]]),
}
for _k, _r in REPRESENTATIONS.items():
    _r["width"] = len(_r["channels"])


def base_array_path(mode, base):
    if mode == "cv":
        return C.REPL / "tcn_source_values.npy" if base == "A" else C.ABL_DATA / "cv" / f"values_{base}.npy"
    return C.FINAL_DATA / "final_source_values.npy" if base == "A" else C.ABL_DATA / "final" / f"values_{base}.npy"


def load_values(mode, rep):
    spec = REPRESENTATIONS[rep]
    arr = np.load(base_array_path(mode, spec["base"]), mmap_mode="r")
    if spec["cols"] is None:
        out = np.ascontiguousarray(arr)
    else:
        out = np.ascontiguousarray(arr[:, spec["cols"]])
    if out.dtype != np.float32 or out.shape[1] != spec["width"]:
        raise ValueError((rep, out.dtype, out.shape))
    return out


def keys_path(mode):
    return C.REPL / "tcn_source_keys.parquet" if mode == "cv" else C.FINAL_DATA / "final_source_keys.parquet"


def rows_path(mode):
    return C.REPL / "tcn_eligibility_and_supervision.parquet" if mode == "cv" else C.FINAL_DATA / "final_rows.parquet"


def frozen_windows_path(mode):
    return C.REPL / "tcn_window_indices.npy" if mode == "cv" else C.FINAL_DATA / "final_window_indices.npy"


def load_rows(mode, columns=("timestamp", "symbol", "input_ready", "exec_train_raw")):
    rows = pd.read_parquet(rows_path(mode), columns=list(columns))
    rows["timestamp"] = pd.to_datetime(rows.timestamp, utc=True).dt.as_unit("ns")
    return rows


def build_windows(mode, length):
    """Same-asset exact-hour windows over the frozen source rows (int32 [N_rows, length]).

    An origin row (timestamp t, symbol s) gets source positions of (s, t-length+1h .. t) when
    every one of those hourly records exists exactly once in the source and all 22 frozen
    values of each are finite; otherwise -1 in every slot.  No filling, lagging or label use.
    """
    keys = pd.read_parquet(keys_path(mode), columns=["timestamp", "symbol"])
    src_t = pd.DatetimeIndex(pd.to_datetime(keys.timestamp, utc=True)).as_unit("ns").asi8
    values22 = np.load(base_array_path(mode, "A"), mmap_mode="r")
    finite = np.ones(len(keys), dtype=bool)
    for s in range(0, len(keys), 1_000_000):
        finite[s : s + 1_000_000] = np.isfinite(np.asarray(values22[s : s + 1_000_000])).all(axis=1)
    rows = load_rows(mode, ("timestamp", "symbol"))
    org_t = pd.DatetimeIndex(rows.timestamp).as_unit("ns").asi8
    return window_core(src_t, keys.symbol.to_numpy(), finite, org_t, rows.symbol.to_numpy(), length)


def window_core(src_t, src_sym, finite, org_t, org_sym, length):
    """Pure core of build_windows (arrays in, int32 [n_origins, length] out)."""
    hour = 3_600_000_000_000
    out = np.full((len(org_t), length), -1, dtype=np.int32)
    src_groups = pd.Series(np.arange(len(src_t))).groupby(src_sym).indices
    org_groups = pd.Series(np.arange(len(org_t))).groupby(org_sym).indices
    offsets = np.arange(length - 1, -1, -1, dtype=np.int64) * hour
    for sym, oi in org_groups.items():
        si = src_groups.get(sym)
        if si is None:
            continue
        si = si[np.argsort(src_t[si], kind="stable")]
        st = src_t[si]
        dup = np.zeros(len(st), dtype=bool)
        if len(st) > 1:
            d = st[1:] == st[:-1]
            dup[1:] |= d
            dup[:-1] |= d
        req = org_t[oi][:, None] - offsets[None, :]
        pos = np.searchsorted(st, req)
        clipped = pos.clip(max=len(st) - 1)
        hit = (pos < len(st)) & (st[clipped] == req)
        sel = si[clipped]
        ok = hit.all(axis=1) & finite[sel].all(axis=1) & ~dup[clipped].any(axis=1)
        out[oi[ok]] = sel[ok].astype(np.int32)
    return out


def long_windows_path(mode, length):
    return C.DATA / mode / f"windows_L{length}.npy"


@dataclass
class FoldData:
    """Row positions of one fold (into the rows table) and its winsor bounds."""

    window: int
    train: np.ndarray
    evaluate: np.ndarray
    bounds: tuple


def cv_fold(w, support=None):
    tr = np.load(C.REPL / f"train_origin_indices_w{w}.npy")
    ev = np.load(C.REPL / f"oof_origin_indices_w{w}.npy")
    if support is not None:
        tr, ev = tr[support[tr]], ev[support[ev]]
    return FoldData(w, tr, ev, C.winsor_bounds()[w])


def final_fold(support=None):
    tr = np.load(C.FINAL_DATA / "final_train_idx.npy")
    ev = np.load(C.FINAL_DATA / "final_infer_idx.npy")
    if support is not None:
        tr, ev = tr[support[tr]], ev[support[ev]]
    return FoldData(C.FINAL_WINDOW, tr, ev, C.final_winsor_bounds())


def windows(mode, length, common48=False):
    """(indices [N_rows, length] int32, support mask or None).

    common48=True: windows are the last `length` slots of the L=48 windows and the support is
    the L=48-valid rows (identical origins for every length).
    """
    if not common48 and length == 24:
        return np.load(frozen_windows_path(mode), mmap_mode="r"), None
    if not common48 and length < 24:  # suffix of the frozen L24 windows, same support
        return np.ascontiguousarray(np.asarray(np.load(frozen_windows_path(mode), mmap_mode="r"))[:, 24 - length:]), None
    w48 = np.load(long_windows_path(mode, 48), mmap_mode="r")
    support = np.asarray(w48[:, 0]) >= 0
    if common48:
        return np.ascontiguousarray(np.asarray(w48)[:, 48 - length:]), support
    if length == 48:
        return w48, None
    raise ValueError("lengths other than 24/48 are used only on the common L48 support")
