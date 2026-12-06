"""Predictive and economic evaluation of any score source on the frozen CV folds.

Sources (dicts, see `predictions`):
  run       {"kind": "run", "run_id": id, "epoch": E|None}   study runs; curve runs need epoch
  ridge     {"kind": "ridge", "variant": "RIDGE_DH|RIDGE_SEQ", "alpha": a}
  ablation  {"kind": "ablation", "variant": "A|B|C", "seed": k}  TCN_L24 input ablation runs
  momentum  {"kind": "momentum", "channel": "return_24h_rank|return_168h_rank"} decision hour
  hist      {"kind": "hist", "name": "RIDGE_XSEC6|MLP_XSEC_DL1|EXEC_RANK"} historical benchmarks,
            restricted to the study's OOF keys (coverage recorded)

Predictive metrics use execution_72h (xsec4) exactly as the frozen ablation evaluation:
Spearman per timestamp (average ranks) over rows with a finite label, >= 20 such rows.
Economics: research.tcn_input_ablation.evaluate.simulate_fold (TCN_L24_CAUSAL_EXECUTION_V1),
each fold from a flat book; STANDALONE, SLEEVE (+B3 50/50) and PRODUCT (+TREND 0.67/0.33).

Blinding: confirmation folds (w3..w5) are refused until CANDIDATES_FROZEN.json exists.
Results are cached under ART/eval/<kind>/<tag>.parquet (exclusive create).
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import data as D
from research.thesis_experimental_study import labels as LB

EVAL = C.ART / "eval"
CANDIDATES_FROZEN = C.ART / "CANDIDATES_FROZEN.json"
MIN_IC = 20
_ROWS = None
_LABEL = None


def rows():
    global _ROWS
    if _ROWS is None:
        _ROWS = D.load_rows("cv", ("timestamp", "symbol"))
    return _ROWS


def eval_label():
    global _LABEL
    if _LABEL is None:
        _LABEL = LB.load()
    return _LABEL


def guard(folds):
    if any(w in C.CONFIRM_FOLDS for w in folds) and not CANDIDATES_FROZEN.is_file():
        raise PermissionError("confirmation folds are blinded until CANDIDATES_FROZEN.json exists")


def tag_of(source):
    k = source["kind"]
    if k == "run":
        return f"{source['run_id']}" + (f"@E{source['epoch']}" if source.get("epoch") else "")
    if k == "ridge":
        return f"{source['variant']}@a{source['alpha']:g}"
    if k == "ablation":
        return f"ABL_{source['variant']}_s{source['seed']}"
    if k == "momentum":
        return f"MOM_{source['channel']}"
    if k == "hist":
        return f"HIST_{source['name']}"
    if k == "ensemble":
        return source["tag"]
    raise KeyError(k)


def _keys(w):
    ev = D.cv_fold(w).evaluate
    r = rows().iloc[ev][["timestamp", "symbol"]].reset_index(drop=True)
    r["origin_index"] = ev.astype(np.int64)
    r["window"] = w
    return r


def predictions(source, w):
    """DataFrame(timestamp, symbol, origin_index, window, score) for fold w (study OOF keys)."""
    guard([w])
    k = source["kind"]
    if k == "run":
        d = C.RUNS / source["run_id"] / f"w{w}"
        p = pd.read_parquet(d / "predictions.parquet")
        if source.get("epoch"):
            sc = np.load(d / "scores_by_epoch.npy", mmap_mode="r")
            p["score"] = np.asarray(sc[int(source["epoch"]) - 1], dtype=np.float64)
        return p
    if k == "ridge":
        from research.thesis_experimental_study.ridge import ALPHAS

        d = C.RUNS / source["variant"] / f"w{w}"
        p = pd.read_parquet(d / "predictions.parquet")
        p["score"] = np.load(d / "scores_by_alpha.npy")[ALPHAS.index(float(source["alpha"]))]
        return p
    if k == "ablation":
        p = pd.read_parquet(C.ABL_ART / "runs" / "cv" / source["variant"] / f"s{source['seed']}" / "predictions.parquet")
        p = p[p.window == w].rename(columns={"score_TCN_L24": "score"})
        return p[["timestamp", "symbol", "origin_index", "window", "score"]].reset_index(drop=True)
    if k == "momentum":
        from research.tcn_input_ablation.variants import SPOT

        keys = _keys(w)
        win = np.load(D.frozen_windows_path("cv"), mmap_mode="r")
        vals = np.load(D.base_array_path("cv", "B"), mmap_mode="r")
        last = np.asarray(win[keys.origin_index.to_numpy()])[:, -1]
        keys["score"] = np.asarray(vals[last, SPOT.index(source["channel"])], dtype=np.float64)
        return keys
    if k == "hist":
        keys = _keys(w)
        if source["name"] in ("RIDGE_XSEC6", "MLP_XSEC_DL1"):
            h = pd.read_parquet(C.MAIN / "artifacts/xsec_dl1/ridge_matched_predictions.parquet")
            col = "ridge" if source["name"] == "RIDGE_XSEC6" else "mlp"
            h = h[h.window == w][["timestamp", "symbol", col]].rename(columns={col: "score"})
        else:
            h = pd.read_parquet(C.REPL / "exec_rank_completed_causal_oof.parquet")
            h = h[["timestamp", "symbol", "score_EXEC"]].rename(columns={"score_EXEC": "score"})
        h["timestamp"] = pd.to_datetime(h.timestamp, utc=True).dt.as_unit("ns")
        return keys.merge(h, on=["timestamp", "symbol"], how="inner", validate="one_to_one")
    if k == "ensemble":
        parts = [predictions(s, w) for s in source["members"]]
        base = parts[0][["timestamp", "symbol", "origin_index", "window"]].copy()
        z = []
        for p in parts:
            if not p.origin_index.equals(base.origin_index):
                raise AssertionError("ensemble members have different keys")
            g = p.groupby("timestamp").score
            z.append(((p.score - g.transform("mean")) / g.transform("std").replace(0, 1)).to_numpy())
        base["score"] = np.mean(z, axis=0)
        return base
    raise KeyError(k)


# ------------------------------------------------------------------ predictive


def per_timestamp(frame):
    """Per-timestamp IC, quintile spread and tail diagnostics on execution_72h."""
    y = eval_label()[frame.origin_index.to_numpy()]
    f = pd.DataFrame(dict(t=frame.timestamp.to_numpy(), w=frame.window.to_numpy(), s=frame.score.to_numpy(), y=y))
    f = f[np.isfinite(f.y)]
    g = f.groupby("t", sort=True)
    f["n"] = g.s.transform("size")
    f = f[f.n >= MIN_IC].copy()
    g = f.groupby("t", sort=True)
    f["rs"] = g.s.rank(method="average")
    f["ry"] = g.y.rank(method="average")
    f["rf"] = g.s.rank(method="first")
    ms, my = g.rs.transform("mean"), g.ry.transform("mean")
    f["xy"], f["xx"], f["yy"] = (f.rs - ms) * (f.ry - my), (f.rs - ms) ** 2, (f.ry - my) ** 2
    k = np.floor(0.2 * f.n)
    f["top"] = f.rf > f.n - k
    f["bot"] = f.rf <= k
    f["ydm"] = f.y - g.y.transform("mean")
    s = f.groupby("t", sort=True).agg(xy=("xy", "sum"), xx=("xx", "sum"), yy=("yy", "sum"), n=("n", "first"),
                                      w=("w", "first"))
    out = pd.DataFrame(index=s.index)
    out["window"] = s.w.astype(int)
    out["n"] = s.n.astype(int)
    out["ic"] = (s.xy / np.sqrt(s.xx * s.yy)).where((s.xx > 0) & (s.yy > 0))
    out["top_excess"] = f[f.top].groupby("t").ydm.mean()
    out["bottom_excess"] = f[f.bot].groupby("t").ydm.mean()
    out["spread"] = out.top_excess - out.bottom_excess
    tails = f[f.top | f.bot]
    gt = tails.groupby("t")
    rs2, ry2 = gt.s.rank(), gt.y.rank()
    tt = pd.DataFrame(dict(t=tails.t, a=rs2 - rs2.groupby(tails.t).transform("mean"), b=ry2 - ry2.groupby(tails.t).transform("mean")))
    agg = tt.assign(ab=tt.a * tt.b, aa=tt.a ** 2, bb=tt.b ** 2).groupby("t")[["ab", "aa", "bb"]].sum()
    out["tail_ic"] = (agg.ab / np.sqrt(agg.aa * agg.bb)).where((agg.aa > 0) & (agg.bb > 0))
    return out.reset_index().rename(columns={"t": "timestamp"})


def ic_summary(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(timestamps=0)
    return dict(timestamps=int(len(v)), mean_ic=float(v.mean()), median_ic=float(np.median(v)), std_ic=float(v.std(ddof=1)),
                icir_hourly=float(v.mean() / v.std(ddof=1)), positive_fraction=float((v > 0).mean()),
                q05=float(np.quantile(v, 0.05)), q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)),
                q95=float(np.quantile(v, 0.95)))


def predictive(source, folds):
    """Cached per-timestamp table for a source over `folds`."""
    guard(folds)
    tag = tag_of(source)
    parts = []
    for w in folds:
        path = EVAL / "predictive" / f"{tag}__w{w}.parquet"
        if not path.is_file():
            frame = predictions(source, w)
            tab = per_timestamp(frame)
            tab["scored_rows"] = len(frame)
            C.save_parquet(path, tab)
        parts.append(pd.read_parquet(path))
    return pd.concat(parts, ignore_index=True)


def predictive_summary(table):
    rec = dict(pooled=ic_summary(table.ic), spread_mean=float(table.spread.mean()),
               top_excess_mean=float(table.top_excess.mean()), bottom_excess_mean=float(table.bottom_excess.mean()),
               tail_ic_mean=float(table.tail_ic.mean()))
    rec["folds"] = {int(w): dict(**ic_summary(g.ic), spread_mean=float(g.spread.mean()))
                    for w, g in table.groupby("window")}
    return rec


# ------------------------------------------------------------------ economics


def market(w):
    # Local cache written by this function only (exclusive create) from the frozen klines/funding
    # files; never read from any other source, so unpickling it carries no external input.
    path = C.DATA / "econ_cache" / f"market_w{w}.pkl"
    if not path.is_file():
        from research.tcn_input_ablation import evaluate as AE

        lo, hi = AE.fold_bounds(w)
        symbols = sorted(_keys(w).symbol.unique())
        prices, funding = AE.cv_market(symbols, lo, hi)
        panel = AE.b3_panel(lo, hi)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            pickle.dump(dict(prices=prices, funding=funding, panel=panel, symbols=symbols), f)
    with path.open("rb") as f:
        return pickle.load(f)


def trend_daily():
    from research.tcn_input_ablation import evaluate as AE

    if C.sha(AE.TREND_DEV) != AE.TREND_DEV_SHA:
        raise ValueError("TREND dev daily changed")
    t = pd.read_csv(AE.TREND_DEV, index_col=0, parse_dates=True)["trend"]
    t.index = pd.to_datetime(t.index, utc=True).as_unit("ns")
    return t


def economic_fold(source, w, delay_hours=0):
    """Daily net returns per layer + trading stats for one fold (cached)."""
    guard([w])
    from research.tcn_input_ablation import evaluate as AE

    tag = tag_of(source) + (f"__delay{delay_hours}" if delay_hours else "")
    path = EVAL / "economic" / f"{tag}__w{w}.parquet"
    stats_path = path.with_suffix(".json")
    if not path.is_file():
        pred = predictions(source, w).rename(columns={"score": "score_TCN_L24"})
        if delay_hours:
            pred["timestamp"] = pred.timestamp + pd.Timedelta(hours=delay_hours)
        mk = market(w)
        if not set(pred.symbol) <= set(mk["symbols"]):
            raise AssertionError("source symbols outside the cached market")
        res, missing = AE.simulate_fold(pred, w, (mk["prices"], mk["funding"]), mk["panel"])
        trend = trend_daily()
        rows_ = []
        stats = dict(missing_b3_rows=int(missing))
        for layer in ("STANDALONE", "SLEEVE"):
            d = res[layer]["daily"]
            rows_.append(pd.DataFrame(dict(layer=layer, date=d.index, net=d.to_numpy())))
            stats[layer] = res[layer]["trading"]
            h = res[layer]["hourly"]
            stats[layer]["mean_gross_exposure"] = float(h.gross.mean())
            stats[layer]["mean_net_exposure"] = float(h.net.mean())
        sl = res["SLEEVE"]["daily"]
        tr = trend.reindex(pd.DatetimeIndex(sl.index).as_unit("ns"))
        if tr.isna().any():
            raise AssertionError("TREND gap")
        prod = AE.WA * sl + AE.WB * tr.to_numpy()
        rows_.append(pd.DataFrame(dict(layer="PRODUCT", date=prod.index, net=prod.to_numpy())))
        out = pd.concat(rows_, ignore_index=True)
        out["window"] = w
        C.save_parquet(path, out)
        hourly = pd.concat([res[l]["hourly"].reset_index().assign(layer=l) for l in ("STANDALONE", "SLEEVE")])
        C.save_parquet(path.with_name(path.stem + "__hourly.parquet"), hourly)
        C.write_json(stats_path, stats)
    return pd.read_parquet(path), C.read_json(stats_path)


def economic(source, folds, delay_hours=0):
    parts, stats = [], {}
    for w in folds:
        d, s = economic_fold(source, w, delay_hours)
        parts.append(d)
        stats[w] = s
    return pd.concat(parts, ignore_index=True), stats


def daily_metrics(r):
    from research.tcn_l24_final_2026 import evaluate_causal_execution as ev

    return ev.metrics(pd.Series(np.asarray(r, dtype=float), index=getattr(r, "index", None)).astype(float))


def sharpe(r):
    r = np.asarray(r, dtype=float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(365)) if r.std(ddof=1) > 0 else float("nan")


# ------------------------------------------------------------------ uncertainty


def ic_diff_bootstrap(a, b, block=336, resamples=1000, seed=0):
    """Paired 336 h circular block bootstrap of mean(a - b) on aligned per-timestamp IC series."""
    from research.xsec.metrics import block_bootstrap_ic

    d = (a - b).dropna()
    return block_bootstrap_ic(d, block=block, resamples=resamples, seed=seed)


def sharpe_diff_bootstrap(by_fold_a, by_fold_b):
    """Paired circular 20-day block bootstrap within folds (frozen replication helper): B - A."""
    code = C.REPL.parents[1] / "research" / "xsec_tcn_l24_control_completion_replication1" / "economic_helpers.py"
    fb = C.module_at(code, "replication_economic_helpers").fold_bootstrap
    return fb(by_fold_a, by_fold_b)
