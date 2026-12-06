"""FORWARD-SHADOW-1 monthly pipeline (followup/FORWARD_SHADOW_PROTOCOL.md, frozen in FORWARD_SHADOW_FREEZE.json).

Nothing frozen is modified.  The frozen 2026 modules carry END = 2026-11-01 as a module constant, so the few
functions that read raw data up to a date (observations, market_inputs, labels_2026, final_sim) are repeated here
with the end as a parameter; every gate below proves the repetition equal to the frozen original on 2026-01..10.

Inputs of a month M (the frozen tcn_l24_final_2026.prepare pipeline, one month at a time):
  universe   holdout.universe_members(daily dirs, M_end), development digest must reproduce
  base 13    holdout.build_panel over [M - 1464 h, M_end), rows of M (FORWARD-1 monthly builder recipe)
  regime 9   regime.engineer over all BTC/ETH metrics archives; row u - 48 h, exact join, no fill
  origins    member days of M x 24 hours; windows = verified sequences.build_windows (sha 06ae2670...)
             on the history of each symbol; input_ready = VALID and >= 20 VALID per timestamp
Every arm reads the same 22-channel source rows: F0 = all 22, F1 = first 21, F5 = spot 13 + ETH 2, L6 = last 6
slots of the L24 window, Ridge = F1 at the decision hour, momentum = return_24h_rank at the decision hour.

Stages
  gate G1|G2|G3|G4   protocol section 5 on data <= 2026-10-31 (writes gates/G*.json; STOP on failure)
  bootstrap          state S_2026-10 = the frozen 2026-01..10 predictions of every arm (eval/final_2026 sources)
  predict M          stage 1: inputs + predictions of all arms for month M, hashed before any label of M exists
  evaluate M         stage 2: labels, IC, continuous V1 replay from 2026-01-01 to M_end, sealed state S_M
  decide 1|2         Look 1 (6 months, descriptive) / Look 2 (12 months, decision rule a + b)
  download-metrics M BTC/ETH metrics archives of month M (network; only with the author's authorization)
Months >= 2026-11 are read only when listed in --authorized (one explicit author authorization per month).

python -m research.thesis_experimental_study.forward_shadow gate G1
python -m research.thesis_experimental_study.forward_shadow predict 2026-11 --authorized 2026-11
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.thesis_experimental_study import common as C

ROOT = C.ART / "followup" / "forward_shadow"
FREEZE = C.ART / "followup" / "FORWARD_SHADOW_FREEZE.json"
RAW = C.MAIN / "data" / "raw"
F1RAW = RAW / "forward1"
METRICS_FWD = RAW / "forward_shadow_metrics"
H = pd.Timedelta(hours=1)
START = pd.Timestamp("2026-01-01", tz="UTC")
REF_END = pd.Timestamp("2026-11-01", tz="UTC")
FIRST = "2026-11"
LAST = "2027-10"        # last month of the test (Look 2)
LAST_INPUT = LAST       # predictions are produced for test months only; M+1 data of the last month is read for labels
REF_MONTHS = tuple(f"2026-{m:02d}" for m in range(1, 11))
WARM_HOURS = 1464
MIN_ASSETS = 20
LABEL_EXTRA = pd.Timedelta(days=4)  # month M is evaluated with data to the 4th day of M+1 (protocol section 3)
SEEDS = (0, 1, 2, 3, 4)
GROUPS = ("CAND_GRU", "CAND_TCN", "TCN_REF_F0", "TCN_REF_F1")
REPLAY_TAGS = ("EXISTING_FINAL_A_1735", "CAND_GRU_ENS5", "CAND_TCN_ENS5", "TCN_REF_F0_ENS5", "TCN_REF_F1_ENS5",
               "RIDGE_BEST", "MOMENTUM", *[f"CAND_GRU_s{k}" for k in SEEDS])
INCUMBENT, CHALLENGER = "EXISTING_FINAL_A_1735", "CAND_GRU_ENS5"
LAYERS = ("SLEEVE", "STANDALONE")


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------ months, authorization, raw locations


def bounds(month):
    m0 = pd.Timestamp(month + "-01", tz="UTC")
    return m0, m0 + pd.offsets.MonthBegin(1)


def next_month(month):
    return bounds(month)[1].strftime("%Y-%m")


def months_between(first, last):
    out, m = [], first
    while m <= last:
        out.append(m)
        m = next_month(m)
    return out


def require(month, authorized):
    if month >= FIRST and month not in set(authorized):
        raise Refused(f"{month} is forward-test data: explicit author authorization required (nothing was read)")


def raw_dirs(through, authorized=()):
    """Raw directories holding data up to month `through` (frozen order; archive before gap-fill)."""
    fwd = months_between("2026-09", through)
    for m in fwd:
        require(m, authorized)
    later = [m for m in fwd if m >= FIRST]
    d = dict(
        daily=[RAW / "xsec0/spot_1d", RAW / "holdout1/spot_1d"] + [F1RAW / m / "spot_1d" for m in fwd],
        hourly=[RAW / "xsec1/spot_1h", RAW / "holdout1/spot_1h"] + [F1RAW / m / "spot_1h" for m in fwd],
        perp=[RAW / "xsec2/klines", RAW / "holdout1/um_klines", F1RAW / "2026-09/um_klines", F1RAW / "2026-10/um_klines",
              F1RAW / "2026-10/um_klines_rest_gapfill"] + [F1RAW / m / "um_klines" for m in later],
        fund=[RAW / "xsec2/funding", RAW / "holdout1/funding"] + [F1RAW / m / "funding" for m in fwd],
    )
    missing = [str(p) for v in d.values() for p in v if not p.is_dir()]
    if missing:
        raise FileNotFoundError(f"raw directories missing (download first, with authorization): {missing}")
    return d


# ------------------------------------------------------------------ small io helpers (exclusive create)


def _ns(s):
    return pd.to_datetime(s, utc=True).dt.as_unit("ns") if isinstance(s, pd.Series) else pd.DatetimeIndex(s).as_unit("ns")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    return C.sha(path)


def write_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        frame.to_parquet(f, index=False)
    return C.sha(path)


def write_npy(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.save(f, arr, allow_pickle=False)
    return C.sha(path)


def frame_digest(df):
    return C.sha_json(dict(cols=[str(c) for c in df.columns], h=pd.util.hash_pandas_object(df, index=False).sum().item()))


# ------------------------------------------------------------------ regime (BTC/ETH metrics)


def metric_paths(last_day):
    from research.tcn_l24_final_2026 import regime as R

    days = [] if last_day < pd.Timestamp("2026-11-01") else pd.date_range("2026-11-01", last_day, freq="D").strftime("%Y-%m-%d").tolist()
    out = {}
    for s in R.SYMBOLS:
        out[s] = ([R.OLD_RAW / s / f"{s}-metrics-{d}.zip" for d in R.OLD_DAYS]
                  + [R.NEW_RAW / s / f"{s}-metrics-{d}.zip" for d in R.NEW_DAYS]
                  + [METRICS_FWD / s / f"{s}-metrics-{d}.zip" for d in days])
    return out, days


def regime_table(through_month, authorized=()):
    """Frozen regime engineering over every archive to the end of `through_month`; prefix must equal the frozen file."""
    from research.tcn_l24_final_2026 import regime as R

    require(through_month, authorized) if through_month >= FIRST else None
    m0, m1 = bounds(through_month)
    last = (m1 - pd.Timedelta(days=1)).tz_localize(None)
    paths, fwd_days = metric_paths(last)
    need_until = (m1 - pd.Timedelta(hours=49)).tz_localize(None).normalize()
    absent = [str(p) for s in R.SYMBOLS for p, d in zip(paths[s][-len(fwd_days):] if fwd_days else [], fwd_days)
              if not p.exists() and pd.Timestamp(d) <= need_until]
    if absent:
        provider_missing = set()
        for m in months_between(FIRST, through_month):
            man = METRICS_FWD / f"download_manifest_{m}.json"
            if man.is_file():
                provider_missing |= {r["path"] for r in json.loads(man.read_text(encoding="utf-8"))["files"] if r.get("http") == 404}
        unexplained = [p for p in absent if p not in provider_missing]
        if unexplained:
            raise FileNotFoundError(f"metrics archives missing and not recorded as provider-missing: {unexplained[:5]}")
    full = R.engineer(R.hourly("BTCUSDT", [p for p in paths["BTCUSDT"] if p.exists()]),
                      R.hourly("ETHUSDT", [p for p in paths["ETHUSDT"] if p.exists()]))
    frozen = pd.read_parquet(C.FINAL_DATA / "market_regime_features_2020_2026.parquet")
    head = full[full.timestamp < REF_END].reset_index(drop=True)
    if not head.equals(frozen):
        raise AssertionError("STOP: regime prefix (< 2026-11-01) differs from the frozen regime file")
    return full[full.timestamp < m1].reset_index(drop=True), dict(prefix_equals_frozen_bitwise=True,
                                                                  absent_provider_days=len(absent), rows=int((full.timestamp < m1).sum()))


def download_metrics(month, authorized=()):
    """BTC/ETH daily metrics archives of a forward month (Binance Vision, provider checksum recorded)."""
    import requests

    from research.tcn_l24_final_2026 import regime as R

    require(month, authorized)
    m0, m1 = bounds(month)
    days = pd.date_range(m0.tz_localize(None), (m1 - pd.Timedelta(days=1)).tz_localize(None), freq="D").strftime("%Y-%m-%d")
    sess = requests.Session()
    sess.headers["User-Agent"] = "research-client/1.0"
    recs = []
    for s in R.SYMBOLS:
        for d in days:
            p = METRICS_FWD / s / f"{s}-metrics-{d}.zip"
            u = R.URL.format(s=s, d=d)
            rec = dict(symbol=s, date=d, url=u, path=str(p))
            if p.exists():
                rec["status"] = "exists"
                recs.append(rec)
                continue
            r = sess.get(u, timeout=(5, 60))
            c = sess.get(u + ".CHECKSUM", timeout=(5, 60))
            rec["http"] = r.status_code
            if r.status_code == 200:
                import hashlib

                rec["sha256"] = hashlib.sha256(r.content).hexdigest()
                rec["provider_checksum"] = c.text.split()[0] if c.status_code == 200 else None
                rec["checksum_match"] = rec["sha256"] == rec["provider_checksum"]
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as fh:
                    fh.write(r.content)
            recs.append(rec)
    write_json(METRICS_FWD / f"download_manifest_{month}.json",
               dict(month=month, utc=datetime.now(UTC).isoformat(), files=recs))
    return recs


# ------------------------------------------------------------------ global source rows (reference + sealed months)


class Source:
    """Reference source rows (final_source_*, rows < 2026-11-01) followed by the sealed forward months, in order."""

    def __init__(self, months=()):
        k = pd.read_parquet(C.FINAL_DATA / "final_source_keys.parquet")
        k["timestamp"] = _ns(k.timestamp)
        parts_k, parts_v = [k[["timestamp", "symbol", "source_valid"]]], [np.load(C.FINAL_DATA / "final_source_values.npy", mmap_mode="r")]
        self.months = []
        for m in months:
            d = ROOT / "months" / m / "inputs"
            rows = pd.read_parquet(d / "source_rows.parquet")
            rows["timestamp"] = _ns(rows.timestamp)
            parts_k.append(rows[["timestamp", "symbol", "source_valid"]])
            parts_v.append(np.load(d / "source_values.npy"))
            self.months.append(m)
        self.offsets = np.cumsum([0] + [len(p) for p in parts_k])
        self.keys = pd.concat(parts_k, ignore_index=True)
        self.values = parts_v[0] if len(parts_v) == 1 else np.concatenate([np.asarray(v) for v in parts_v])

    def gather(self, idx):
        idx = np.asarray(idx)
        return np.asarray(self.values[idx.reshape(-1)]).reshape(*idx.shape, 22)


# ------------------------------------------------------------------ inputs of one month


def month_inputs(month, source, dirs, regime, month_gids=None):
    """Source rows, origins and global window indices of `month` (frozen prepare.py semantics)."""
    from research.tcn_l24_final_2026 import prepare as PR
    from research.xsec import holdout

    seq = PR.load_seq()
    m0, m1 = bounds(month)
    members = holdout.universe_members(dirs["daily"], m1)
    freeze = C.read_json(C.MAIN / "artifacts/xsec1/universe_freeze.json")
    if holdout.membership_digest(holdout.development_slice(members)) != freeze["universe_sha256"]:
        raise AssertionError("STOP: the frozen universe no longer reproduces its development digest")
    membership = {s: set(p.date) for s, p in members.groupby("symbol")}
    liquidity = {s: dict(zip(p.date, p.median_quote_volume_30d, strict=True)) for s, p in members.groupby("symbol")}
    available = {p.stem for d in dirs["hourly"] for p in Path(d).glob("*.parquet")}
    symbols = sorted(set(membership) & available)
    panel, pstats = holdout.build_panel(symbols, membership, liquidity, dirs["hourly"], start=m0 - H * WARM_HOURS, end=m1)
    f = panel[(panel.index >= m0) & (panel.index < m1)].reset_index()
    f["timestamp"] = _ns(f.timestamp)
    src = f[["timestamp", "symbol", *PR.BASE]].sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    lag = pd.DataFrame({"timestamp": pd.DatetimeIndex(src.timestamp) - pd.Timedelta(hours=48)}).merge(
        regime[["timestamp", *PR.MACRO]], on="timestamp", how="left", sort=False, validate="many_to_one")[PR.MACRO]
    for c in PR.MACRO:
        src[c] = lag[c].to_numpy(dtype=np.float32)
    src["available_at"] = src.timestamp + H - pd.Timedelta(milliseconds=1)
    src["source_valid"] = np.isfinite(src[PR.FEATURES].to_numpy(dtype=np.float32)).all(axis=1)
    values = np.ascontiguousarray(src[PR.FEATURES].to_numpy(dtype="<f4"))
    gids = np.arange(source.offsets[-1], source.offsets[-1] + len(src), dtype=np.int64) if month_gids is None else np.asarray(month_gids, np.int64)
    # origins: member days of the month x 24 hours
    mem = members[(members.date >= m0) & (members.date < m1)][["date", "symbol"]]
    mem = mem.assign(date=_ns(pd.to_datetime(mem.date, utc=True)))
    stamps = np.repeat(mem.date.astype("int64").to_numpy(), 24) + np.tile(np.arange(24, dtype=np.int64) * 3_600_000_000_000, len(mem))
    origins = pd.DataFrame({"timestamp": pd.to_datetime(stamps, utc=True), "symbol": np.repeat(mem.symbol.to_numpy(), 24)})
    origins["timestamp"] = _ns(origins.timestamp)
    origins = origins.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    # window context: history rows of the last 24 h plus the first ever row of every symbol (sets 'asset history'),
    # then the month rows; identical to giving build_windows the full history (it only reads the 24 requested slots
    # and the first timestamp of the symbol)
    hist_gid = np.flatnonzero((source.keys.timestamp < m0).to_numpy())
    hist = source.keys.iloc[hist_gid].reset_index(drop=True)
    recent = (hist.timestamp >= m0 - pd.Timedelta(hours=24)).to_numpy()
    first = np.zeros(len(hist), dtype=bool)
    first[hist.groupby("symbol", sort=False).timestamp.idxmin().to_numpy()] = True
    take = recent | first
    ctx_gid = np.concatenate([hist_gid[take], gids])
    ctx = pd.concat([hist[take][["timestamp", "symbol", "source_valid"]].reset_index(drop=True),
                     src[["timestamp", "symbol", "source_valid"]]], ignore_index=True)
    ctx_vals = np.concatenate([np.asarray(source.values[hist_gid[take]]), values])
    for j, c in enumerate(PR.FEATURES):
        ctx[c] = ctx_vals[:, j]
    ctx["available_at"] = ctx.timestamp + H - pd.Timedelta(milliseconds=1)
    idx = np.full((len(origins), 24), -1, dtype=np.int64)
    reasons = np.full(len(origins), "UNVISITED", dtype="U40")
    by = ctx.groupby("symbol", sort=False).indices
    for sym, oi in origins.groupby("symbol", sort=False).indices.items():
        si = np.asarray(by.get(sym, []), dtype=np.int64)
        plan = seq.build_windows(ctx.iloc[si], origins.iloc[oi], PR.FEATURES)
        good = plan.eligible
        idx[np.asarray(oi)[good]] = ctx_gid[si[plan.indices[good]]]
        reasons[oi] = plan.reasons
    if (reasons == "UNVISITED").any():
        raise AssertionError("unvisited origin")
    origins["temporal_reason"] = reasons
    origins["lag48_temporal_eligible"] = reasons == "VALID"
    origins["input_ready"] = origins.lag48_temporal_eligible & (
        origins.groupby("timestamp").lag48_temporal_eligible.transform("sum") >= MIN_ASSETS)
    panel_rows = f[["timestamp", "symbol", "return_168h_rank"]].sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    stats = dict(member_days=int(len(mem)), source_rows=int(len(src)), origins=int(len(origins)), input_ready=int(origins.input_ready.sum()),
                 hours_with_input_ready=int(origins[origins.input_ready].timestamp.nunique()),
                 reasons=origins.temporal_reason.value_counts().astype(int).to_dict(), panel=pstats)
    return dict(src=src[["timestamp", "symbol", "source_valid"]], values=values, origins=origins, windows=idx, panel=panel_rows,
                gids=gids, stats=stats)


# ------------------------------------------------------------------ arms: model loading and scoring


def _check(path, digest):
    if C.sha(path) != digest:
        raise AssertionError(f"STOP: checkpoint differs from FORWARD_SHADOW_FREEZE: {path}")


def load_arms(device="cuda:0"):
    """{tag: scorer(X24 float32 [n, 24, 22]) -> float64 [n]} for every seed-level arm (identities checked)."""
    import torch

    from research.tcn_input_ablation import common as AC
    from research.thesis_experimental_study import data as D
    from research.thesis_experimental_study import models as M
    from research.thesis_experimental_study import train as TR

    fz = C.read_json(FREEZE)["arms"]
    torch.set_num_threads(1)
    arch = AC.module_at(AC.MODEL_SOURCE, "ablation_arch")
    scorers = {}

    def tcn22(model, width, batch):
        def f(x):
            out = []
            with torch.no_grad():
                for o in range(0, len(x), batch):
                    xb = np.ascontiguousarray(x[o:o + batch, :, :width].transpose(0, 2, 1))
                    out.append(model(torch.as_tensor(xb, dtype=torch.float32, device=device)).squeeze(-1).cpu().numpy().astype(np.float64))
            return np.concatenate(out) if out else np.zeros(0)
        return f

    def tcn(width, ck):
        m = arch.TCNRankNet(in_channels=width, hidden_channels=16, sequence_length=24, dilations=[1, 2, 4], dropout=0.1).to(device)
        m.load_state_dict(torch.load(ck, map_location=device, weights_only=True), strict=True)
        m.eval()
        return m

    done = C.read_json(C.FINAL_ART / "training_completed.json")
    _check(Path(done["checkpoint"]), fz["INCUMBENT_EXISTING_FINAL_A_1735"]["checkpoint_sha256"])
    scorers["EXISTING_FINAL_A_1735"] = tcn22(tcn(22, Path(done["checkpoint"])), 22, 4096)
    for v, g, width in (("A", "TCN_REF_F0", 22), ("B", "TCN_REF_F1", 21)):
        for k in SEEDS:
            ck = C.ABL_ART / "runs" / "final" / v / f"s{k}" / "model_w6.pt"
            _check(ck, fz[f"{g}_ENS5"][f"s{k}"]["model_w6.pt"])
            scorers[f"{g}_s{k}"] = tcn22(tcn(width, ck), width, AC.EVAL_BATCH)
    for g in ("CAND_GRU", "CAND_TCN"):
        for k in SEEDS:
            run = f"F_{g}_s{k}"
            spec = C.read_json(TR.spec_path(run))
            ck = C.RUNS / run / "w6" / "model.pt"
            _check(ck, fz[f"{g}_ENS5"][f"s{k}"])
            rep = D.REPRESENTATIONS[spec["representation"]]
            cols = list(range(22)) if rep["base"] == "A" else (list(range(21)) if rep["cols"] is None else rep["cols"])
            L = int(spec["length"])
            m = M.build(spec["family"], len(cols), L, **spec["model"]).to(device)
            m.load_state_dict(torch.load(ck, map_location=device, weights_only=True), strict=True)
            m.eval()

            def f(x, m=m, cols=cols, L=L):
                out = []
                with torch.no_grad():
                    for o in range(0, len(x), C.EVAL_BATCH):
                        xb = np.ascontiguousarray(x[o:o + C.EVAL_BATCH, 24 - L:, :][:, :, cols])
                        out.append(m(torch.as_tensor(xb, dtype=torch.float32, device=device)).squeeze(-1).double().cpu().numpy())
                return np.concatenate(out) if out else np.zeros(0)
            scorers[f"{g}_s{k}"] = f
    mu, sd, beta, ym = ridge_coefficients(device)

    def ridge(x):
        z = torch.as_tensor(np.ascontiguousarray(x[:, -1, :21]), device=device).double()
        return (((z - mu) / sd) @ beta + ym).cpu().numpy()
    scorers["RIDGE_BEST"] = ridge
    scorers["MOMENTUM"] = lambda x: np.asarray(x[:, -1, 2], dtype=np.float64)
    return scorers


def ridge_coefficients(device="cuda:0"):
    """RIDGE_DH alpha 1 on the frozen w6 training rows, recomputed with the exact arithmetic of ridge.run (the fit
    stored only scores); G2 proves the recomputed coefficients reproduce the frozen 2026 Ridge scores."""
    import torch

    from research.thesis_experimental_study import data as D
    from research.thesis_experimental_study import ridge as RG

    slots, rep = RG.VARIANTS["RIDGE_DH"]
    values_np = D.load_values("final", rep)
    values = torch.as_tensor(values_np, device=device)
    windows = np.load(D.frozen_windows_path("final"), mmap_mode="r")
    labels = D.load_rows("final").exec_train_raw.to_numpy(np.float64)
    fold = D.final_fold()
    y = torch.as_tensor(np.clip(labels[fold.train], *fold.bounds), device=device)
    p = slots * values_np.shape[1]
    s1 = torch.zeros(p, dtype=torch.float64, device=device)
    s2 = torch.zeros(p, p, dtype=torch.float64, device=device)
    n = len(fold.train)
    for o in range(0, n, 200_000):
        x = RG.design(values, windows, fold.train[o: o + 200_000], slots, torch)
        s1 += x.sum(0)
        s2 += x.T @ x
    mu = s1 / n
    cov = s2 / n - torch.outer(mu, mu)
    sd = torch.sqrt(torch.clamp(torch.diag(cov), min=0))
    sd = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
    corr = cov / torch.outer(sd, sd)
    xy = torch.zeros(p, dtype=torch.float64, device=device)
    ym = y.mean()
    for o in range(0, n, 200_000):
        x = (RG.design(values, windows, fold.train[o: o + 200_000], slots, torch) - mu) / sd
        xy += x.T @ (y[o: o + 200_000] - ym)
    xy /= n
    beta = torch.linalg.solve(corr + 1.0 * torch.eye(p, dtype=torch.float64, device=device), xy)
    return mu, sd, beta, ym


def score_all(scorers, x24, keys):
    """Seed-level predictions + ENS5 per group; frames (timestamp, symbol, score) in key order."""
    from research.thesis_experimental_study import final as FN

    out = {}
    for tag, f in scorers.items():
        s = f(x24)
        if not np.isfinite(s).all():
            raise AssertionError(f"nonfinite score {tag}")
        out[tag] = keys[["timestamp", "symbol"]].reset_index(drop=True).assign(score=s)
    for g in GROUPS:
        out[f"{g}_ENS5"] = FN._zscore_mean([out[f"{g}_s{k}"] for k in SEEDS])
    return out


# ------------------------------------------------------------------ labels, market, replay (end as a parameter)


def observations(sources, symbol, columns, start, end):
    """evaluate_causal_execution.observations with the end as a parameter (same priority and stable sort)."""
    parts = [pd.read_parquet(Path(s) / f"{symbol}.parquet", columns=columns) for s in sources if (Path(s) / f"{symbol}.parquet").is_file()]
    if not parts:
        return None
    frame = pd.concat(parts)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
    frame = frame[frame.index < end]
    return frame if start is None else frame[frame.index >= start]


def labels(symbols, hourly_dirs, start, end):
    """labels_2026 on [start, end): execution_72h from the frozen outcomes() on the hourly spot grid."""
    from research.scripts.build_xsec4_targets import outcomes
    from research.xsec.panel import on_grid

    parts = []
    for s in sorted(symbols):
        bars = observations(hourly_dirs, s, ["open", "high", "low", "close", "quote_volume", "trades_count"], start, end)
        if bars is None or not len(bars):
            continue
        wide = on_grid(bars, start, end)
        if wide is None:
            continue
        o = outcomes(wide)[["execution_72h"]].rename_axis("timestamp").reset_index()
        parts.append(o.assign(symbol=s))
    lab = pd.concat(parts, ignore_index=True)
    lab["timestamp"] = _ns(lab.timestamp)
    return lab


def market(symbols, dirs, end):
    """(prices on the hourly grid [START, end), funding rate frames): market_inputs with the end as a parameter."""
    from research.xsec import futures

    grid = pd.date_range(START, end, freq="h", inclusive="left", name="timestamp").as_unit("ns")
    prices, funding = {}, {}
    for s in symbols:
        bars = observations(dirs["perp"], s, ["open", "high", "low", "close"], START, end)
        if bars is not None and len(bars):
            prices[s] = futures.on_hourly_grid(bars, START, end).close.reindex(grid)
        rates = observations(dirs["fund"], s, ["last_funding_rate", "funding_interval_hours"], None, end)
        if rates is not None:
            funding[s] = rates
    return pd.DataFrame(prices, index=grid), funding


def replay(pred, prices, rates, panel, end):
    """final_sim with the end as a parameter: SLEEVE and STANDALONE books of the frozen V1 execution."""
    import dataclasses

    from research.tcn_l24_final_2026 import causal_execution as causal

    s = pred[["timestamp", "symbol", "score"]].rename(columns={"score": causal.PRED})
    s = s.merge(panel[["timestamp", "symbol", "return_168h_rank"]], on=["timestamp", "symbol"], how="left",
                validate="one_to_one").set_index("timestamp").sort_index(kind="mergesort").dropna(subset=["return_168h_rank"])
    events = causal.CausalFundingEvents(rates)
    sim = causal.simulate(s, prices, events, START, end)
    grid = pd.date_range(START, end, freq="h", inclusive="left", name="timestamp")
    alone = causal.run_targets(dataclasses.replace(sim.decisions, blended=sim.decisions.sized), prices, events, grid)
    return sim, alone


def daily(book):
    d = book.ledger.net_return.resample("D").sum()
    d.index = pd.DatetimeIndex(d.index).as_unit("ns")
    return d


def reference_panel(extra=()):
    """Frozen 2026 panel (warm-up + 2026-01..10) + panel rows of sealed forward months (return_168h_rank)."""
    from research.tcn_l24_final_2026 import backtest as frozen

    p = frozen.panel().reset_index()[["timestamp", "symbol", "return_168h_rank"]]
    p["timestamp"] = _ns(p.timestamp)
    parts = [p] + [pd.read_parquet(ROOT / "months" / m / "inputs" / "panel_rows.parquet").assign(timestamp=lambda d: _ns(d.timestamp)) for m in extra]
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(["timestamp", "symbol"]).any():
        raise AssertionError("duplicate panel keys")
    return out


# ------------------------------------------------------------------ gates (protocol section 5)


def gate_G1():
    """Inputs of 2026-01..10 rebuilt month by month = final_source_* / final_rows / final_window_indices (bitwise)."""
    from research.tcn_l24_final_2026 import prepare as PR

    dirs = raw_dirs("2026-10")
    regime, rstat = regime_table("2026-10")
    source = Source()
    rows = pd.read_parquet(C.FINAL_DATA / "final_rows.parquet", columns=["timestamp", "symbol", "temporal_reason", "lag48_temporal_eligible", "input_ready"])
    rows["timestamp"] = _ns(rows.timestamp)
    win = np.load(C.FINAL_DATA / "final_window_indices.npy", mmap_mode="r")
    out = dict(gate="G1", regime=rstat, months={})
    ok_all = True
    for m in REF_MONTHS:
        m0, m1 = bounds(m)
        ref_sel = np.flatnonzero(((source.keys.timestamp >= m0) & (source.keys.timestamp < m1)).to_numpy())
        res = month_inputs(m, source, dirs, regime, month_gids=ref_sel)
        ref_keys = source.keys.iloc[ref_sel].reset_index(drop=True)
        keys_eq = bool(len(res["src"]) == len(ref_keys) and (res["src"].timestamp.values == ref_keys.timestamp.values).all()
                       and (res["src"].symbol.values == ref_keys.symbol.values).all())
        vals_eq = keys_eq and bool(np.array_equal(res["values"].view(np.uint32), np.asarray(source.values[ref_sel]).view(np.uint32)))
        valid_eq = keys_eq and bool((res["src"].source_valid.values == ref_keys.source_valid.values).all())
        rsel = np.flatnonzero(((rows.timestamp >= m0) & (rows.timestamp < m1)).to_numpy())
        rr = rows.iloc[rsel].reset_index(drop=True)
        o = res["origins"]
        okeys = bool(len(o) == len(rr) and (o.timestamp.values == rr.timestamp.values).all() and (o.symbol.values == rr.symbol.values).all())
        flags = okeys and all(bool((o[c].values == rr[c].values).all()) for c in ("temporal_reason", "lag48_temporal_eligible", "input_ready"))
        widx = okeys and bool(np.array_equal(res["windows"], np.asarray(win[rsel]).astype(np.int64)))
        ready = o.input_ready.to_numpy() if okeys else np.zeros(0, bool)
        tens = okeys and bool(np.array_equal(source.gather(res["windows"][ready]).view(np.uint32),
                                              source.gather(np.asarray(win[rsel])[ready].astype(np.int64)).view(np.uint32)))
        rec = dict(source_keys_equal=keys_eq, source_values_bitwise=vals_eq, source_valid_equal=valid_eq, origin_keys_equal=okeys,
                   origin_flags_equal=flags, window_indices_equal=widx, input_ready_tensors_bitwise=tens, rows=int(len(res["src"])),
                   origins=int(len(o)), input_ready=int(o.input_ready.sum()))
        rec["passed"] = all(v for v in rec.values() if isinstance(v, bool))
        ok_all &= rec["passed"]
        out["months"][m] = rec
        print(m, rec, flush=True)
    out["passed"] = bool(ok_all)
    out["features"] = list(PR.FEATURES)
    _gate_write("G1", out)
    if not ok_all:
        raise SystemExit("G1 FAILED: STOP")  # noqa


def gate_G2():
    """Arm predictions for the frozen inference rows (2025-12-28 23:00 .. 2026-10-31) = eval/final_2026 sources."""
    from research.thesis_experimental_study import final as FN

    source = Source()
    rows = pd.read_parquet(C.FINAL_DATA / "final_rows.parquet", columns=["timestamp", "symbol"])
    rows["timestamp"] = _ns(rows.timestamp)
    ii = np.load(C.FINAL_DATA / "final_infer_idx.npy")
    win = np.asarray(np.load(C.FINAL_DATA / "final_window_indices.npy", mmap_mode="r")[ii]).astype(np.int64)
    keys = rows.iloc[ii].reset_index(drop=True)
    x = source.gather(win)
    preds = score_all(load_arms(), x, keys)
    ref = FN.sources()
    out = dict(gate="G2", tolerance=1e-6, rows=int(len(keys)), arms={})
    ok = True
    for tag, p in preds.items():
        r = ref[tag].merge(p, on=["timestamp", "symbol"], how="outer", suffixes=("_ref", "_new"), indicator=True)
        both = r[r._merge == "both"]
        d = float(np.max(np.abs(both.score_ref - both.score_new))) if len(both) else float("nan")
        rec = dict(rows_ref=int(len(ref[tag])), rows_new=int(len(p)), only_ref=int((r._merge == "left_only").sum()),
                   only_new=int((r._merge == "right_only").sum()), max_abs_diff=d, bitwise=bool(len(both) and (both.score_ref.values == both.score_new.values).all()))
        rec["passed"] = bool(rec["only_ref"] == 0 and rec["only_new"] == 0 and d <= 1e-6)
        ok &= rec["passed"]
        out["arms"][tag] = rec
        print(tag, rec, flush=True)
    out["passed"] = bool(ok)
    _gate_write("G2", out)
    if not ok:
        raise SystemExit("G2 FAILED: STOP")


def gate_G3():
    """Replay with the end as a parameter = eval/final_2026 daily returns of every replayed arm; incumbent hourly
    ledger = archived V1 ledger; extending the end by a month does not change the earlier daily returns."""
    from research.thesis_experimental_study import final as FN
    from research.tcn_l24_final_2026 import backtest as frozen

    dirs = raw_dirs("2026-10")
    if [str(p) for p in dirs["perp"]] != [str(p) for p in frozen.PERP] or [str(p) for p in dirs["fund"]] != [str(p) for p in frozen.FUND]:
        raise AssertionError("raw market directories differ from the frozen backtest lists")
    ref = FN.sources()
    panel = reference_panel()
    symbols = sorted(set().union(*(set(p.symbol) for p in ref.values())))
    prices, rates = market(symbols, dirs, REF_END)
    ev = pd.read_parquet(C.ART / "eval" / "final_2026" / "daily_returns.parquet")
    ev["date"] = _ns(ev.date)
    out = dict(gate="G3", arms={})
    ok = True
    for tag in REPLAY_TAGS:
        sim, alone = replay(ref[tag], prices, rates, panel, REF_END)
        rec = {}
        for layer, book in (("SLEEVE", sim.book), ("STANDALONE", alone)):
            d = daily(book)
            e = ev[(ev.tag == tag) & (ev.layer == layer)].set_index("date").net
            rec[layer] = dict(days=int(len(d)), index_equal=bool(d.index.equals(e.index)),
                              max_abs_diff=float(np.max(np.abs(d.to_numpy() - e.reindex(d.index).to_numpy()))),
                              bitwise=bool(np.array_equal(d.to_numpy(), e.reindex(d.index).to_numpy())))
        if tag == INCUMBENT:
            arch = pd.read_parquet(C.MAIN / "artifacts/TCN_L24_CAUSAL_EXECUTION_V1/causal_tcn/ledger.parquet")
            mine = sim.book.ledger[arch.columns]
            rec["archived_V1_ledger_max_abs"] = float(np.nanmax(np.abs(arch.to_numpy(float) - mine.to_numpy(float))))
            rec["archived_V1_ledger_index_equal"] = bool(arch.index.equals(mine.index))
        if tag in (INCUMBENT, CHALLENGER):  # append-only behaviour: a shorter end reproduces the prefix
            short, _ = replay(ref[tag], prices.loc[prices.index < pd.Timestamp("2026-10-01", tz="UTC")], rates, panel,
                              pd.Timestamp("2026-10-01", tz="UTC"))
            a, b = daily(short.book), daily(sim.book)
            rec["prefix_2026_01_09_max_abs_diff"] = float(np.max(np.abs(a.to_numpy() - b.reindex(a.index).to_numpy())))
        good = all(r["index_equal"] and r["max_abs_diff"] <= 1e-12 for r in (rec["SLEEVE"], rec["STANDALONE"]))
        if tag == INCUMBENT:
            good &= rec["archived_V1_ledger_max_abs"] <= 1e-12 and rec["archived_V1_ledger_index_equal"]
        rec["passed"] = bool(good)
        ok &= good
        out["arms"][tag] = rec
        print(tag, json.dumps(rec, default=str), flush=True)
    out["passed"] = bool(ok)
    out["note"] = "prefix check is reported (append-only months never recompute sealed months); not part of the tolerance"
    _gate_write("G3", out)
    if not ok:
        raise SystemExit("G3 FAILED: STOP")


def gate_G4():
    """Labels of 2026-01..10 computed month by month (end = M_end + 4 days, capped at the data) = labels_2026()."""
    from research.tcn_input_ablation import evaluate as AE

    dirs = raw_dirs("2026-10")
    ref = AE.labels_2026()
    syms = sorted(ref.symbol.unique())
    out = dict(gate="G4", months={})
    ok = True
    for m in REF_MONTHS:
        m0, m1 = bounds(m)
        lab = labels(syms, dirs["hourly"], m0, min(m1 + LABEL_EXTRA, REF_END))
        lab = lab[(lab.timestamp >= m0) & (lab.timestamp < m1)].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        r = ref[(ref.timestamp >= m0) & (ref.timestamp < m1)].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        keys = bool(len(lab) == len(r) and (lab.timestamp.values == r.timestamp.values).all() and (lab.symbol.values == r.symbol.values).all())
        bits = keys and bool(np.array_equal(lab.execution_72h.to_numpy().view(np.uint64), r.execution_72h.to_numpy().view(np.uint64)))
        rec = dict(rows=int(len(lab)), keys_equal=keys, values_bitwise=bits, finite=int(np.isfinite(lab.execution_72h).sum()))
        rec["passed"] = bool(keys and bits)
        ok &= rec["passed"]
        out["months"][m] = rec
        print(m, rec, flush=True)
    out["passed"] = bool(ok)
    _gate_write("G4", out)
    if not ok:
        raise SystemExit("G4 FAILED: STOP")


DRY = {"on": False}
SCRATCH = Path("C:/Users/kamil/AppData/Local/Temp/claude/s/748628753821/scratchpad/forward_shadow_dry")


def _gate_write(name, out):
    """Official gate record (exclusive create); a dry run (--dry, development of this module) writes to scratch."""
    if DRY["on"]:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        (SCRATCH / f"{name}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return
    out["pipeline_code_sha256"] = C.sha(Path(__file__))
    write_json(ROOT / "gates" / f"{name}.json", out)


def gates_passed():
    for g in ("G1", "G2", "G3", "G4"):
        p = ROOT / "gates" / f"{g}.json"
        if not p.is_file() or not json.loads(p.read_text(encoding="utf-8"))["passed"]:
            return False
    return True


# ------------------------------------------------------------------ bootstrap state and the monthly two-stage run


def state_path(month):
    return ROOT / "states" / f"S_{month}.json"


def load_state(month):
    p = state_path(month)
    rec = json.loads(p.read_text(encoding="utf-8"))
    for rel, digest in rec["files"].items():
        if C.sha(ROOT / rel) != digest:
            raise AssertionError(f"STOP: sealed file changed: {rel}")
    return rec, C.sha(p)


def bootstrap():
    """S_2026-10: frozen 2026 predictions of every arm (warm-up from 2025-12-28 23:00), gates G1-G4 recorded."""
    from research.thesis_experimental_study import final as FN

    if not gates_passed():
        raise Refused("gates G1-G4 must pass first")
    ref = FN.sources()
    files = {}
    for tag, p in sorted(ref.items()):
        rel = f"bootstrap/predictions/{tag}.parquet"
        files[rel] = write_parquet(ROOT / rel, p.sort_values(["timestamp", "symbol"]).reset_index(drop=True))
    for g in ("G1", "G2", "G3", "G4"):
        files[f"gates/{g}.json"] = C.sha(ROOT / "gates" / f"{g}.json")
    files["../FORWARD_SHADOW_FREEZE.json"] = C.sha(FREEZE)
    rec = dict(state="S_2026-10", month="2026-10", previous_state_sha256=None, created_utc=datetime.now(UTC).isoformat(),
               predictions_through=str(REF_END - H), sealed_months=[], pipeline_code_sha256=C.sha(Path(__file__)), files=files,
               note="bootstrap: 2026-01..10 is the replay warm-up (protocol section 4); no evaluation month sealed")
    write_json(state_path("2026-10"), rec)
    print(json.dumps(dict(state="S_2026-10", sha=C.sha(state_path("2026-10"))), indent=1))


def _prev_month(month):
    m0, _ = bounds(month)
    return (m0 - pd.Timedelta(days=1)).strftime("%Y-%m")


def predict(month, authorized):
    """Stage 1 of month M: inputs and predictions of all arms, written and hashed before any label of M exists."""
    require(month, authorized)
    if month < FIRST or month > LAST_INPUT:
        raise Refused(f"forward months are {FIRST}..{LAST_INPUT}")
    prev = _prev_month(month)
    prev_rec, prev_sha = load_state(prev) if prev < FIRST else _stage1(prev)  # chain: S_2026-10 -> stage1 -> stage1 ...
    out = ROOT / "months" / month
    if (out / "stage1.json").exists():
        raise FileExistsError(f"stage 1 of {month} already sealed")
    if (out / "stage2.json").exists() or (out / "labels.parquet").exists():
        raise AssertionError("STOP: labels of the month exist before its predictions")
    sealed_inputs = months_between(FIRST, prev) if prev >= FIRST else []
    dirs = raw_dirs(month, authorized)
    regime, rstat = regime_table(month, authorized)
    source = Source(sealed_inputs)
    res = month_inputs(month, source, dirs, regime)
    files = {}
    base = f"months/{month}/inputs"
    files[f"{base}/source_rows.parquet"] = write_parquet(ROOT / base / "source_rows.parquet", res["src"])
    files[f"{base}/source_values.npy"] = write_npy(ROOT / base / "source_values.npy", res["values"])
    files[f"{base}/origins.parquet"] = write_parquet(ROOT / base / "origins.parquet", res["origins"])
    files[f"{base}/windows.npy"] = write_npy(ROOT / base / "windows.npy", res["windows"])
    files[f"{base}/panel_rows.parquet"] = write_parquet(ROOT / base / "panel_rows.parquet", res["panel"])
    source = Source(sealed_inputs + [month])
    ready = res["origins"].input_ready.to_numpy()
    keys = res["origins"][ready].reset_index(drop=True)
    preds = score_all(load_arms(), source.gather(res["windows"][ready]), keys)
    for tag, p in sorted(preds.items()):
        rel = f"months/{month}/predictions/{tag}.parquet"
        files[rel] = write_parquet(ROOT / rel, p)
    rec = dict(month=month, stage=1, previous=(f"S_{prev}" if prev < FIRST else f"stage1 {prev}"), previous_sha256=prev_sha,
               created_utc=datetime.now(UTC).isoformat(),
               authorized=sorted(set(authorized)), pipeline_code_sha256=C.sha(Path(__file__)), regime=rstat, inputs=res["stats"],
               prediction_rows=int(len(keys)), prediction_hours=int(keys.timestamp.nunique()),
               min_assets_per_hour=int(keys.groupby("timestamp").size().min()) if len(keys) else 0, files=files,
               note="predictions sealed before any label or economic result of this month was computed")
    write_json(out / "stage1.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "files"}, indent=1, default=str))


def _predictions(tag, months):
    parts = [pd.read_parquet(ROOT / "bootstrap" / "predictions" / f"{tag}.parquet")]
    parts += [pd.read_parquet(ROOT / "months" / m / "predictions" / f"{tag}.parquet") for m in months]
    p = pd.concat(parts, ignore_index=True)
    p["timestamp"] = _ns(p.timestamp)
    if p.duplicated(["timestamp", "symbol"]).any():
        raise AssertionError("duplicate prediction keys")
    return p


def _stage1(month):
    p = ROOT / "months" / month / "stage1.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    for rel, digest in rec["files"].items():
        if C.sha(ROOT / rel) != digest:
            raise AssertionError(f"STOP: stage-1 file changed: {rel}")
    return rec, C.sha(p)


def evaluate(month, authorized):
    """Stage 2 of month M: labels (data to M_end + 4 days), IC, continuous replay 2026-01-01..M_end, state S_M."""
    from research.tcn_input_ablation import evaluate as AE

    nxt = next_month(month)
    require(month, authorized)
    require(nxt, authorized)
    if month < FIRST or month > LAST:
        raise Refused(f"evaluation months are {FIRST}..{LAST}")
    if (ROOT / "months" / month / "stage2.json").exists():
        raise FileExistsError(f"{month} already sealed")
    s1, s1_sha = _stage1(month)
    if nxt <= LAST and not (ROOT / "months" / nxt / "stage1.json").is_file():
        raise Refused(f"predictions of {nxt} must be sealed before {month} is labelled with {nxt} data")
    prev = _prev_month(month)
    prev_rec, prev_sha = load_state(prev)  # S_(M-1); evaluations are sealed in calendar order
    out = ROOT / "months" / month
    m0, m1 = bounds(month)
    months = months_between(FIRST, month)
    dirs = raw_dirs(nxt, authorized)
    files = {}
    # labels and IC on the month's rows
    preds = {t: _predictions(t, months) for t in sorted({*REPLAY_TAGS, *[f"{g}_s{k}" for g in GROUPS for k in SEEDS]})}
    rows_m = {t: p[(p.timestamp >= m0) & (p.timestamp < m1)] for t, p in preds.items()}
    syms = sorted(set().union(*(set(p.symbol) for p in rows_m.values())))
    lab = labels(syms, dirs["hourly"], m0, m1 + LABEL_EXTRA)
    lab = lab[(lab.timestamp >= m0) & (lab.timestamp < m1)].reset_index(drop=True)
    files[f"months/{month}/labels.parquet"] = write_parquet(out / "labels.parquet", lab)
    ics, summary = [], {}
    for tag, p in rows_m.items():
        q = p.rename(columns={"score": "s"}).merge(lab, on=["timestamp", "symbol"], how="left", validate="one_to_one")
        ic = AE.spearman_by_timestamp(q, "s", "execution_72h")
        spread = AE.quintile_spread(q, "s", "execution_72h")
        ics.append(ic.assign(spread=spread.reindex(ic.index)).reset_index().assign(tag=tag))
        summary[tag] = dict(predictive=dict(mean_ic=float(ic.ic.mean()), timestamps=int(ic.ic.notna().sum()),
                                            labelled_rows=int(np.isfinite(q.execution_72h).sum())))
    ic_all = pd.concat(ics, ignore_index=True)
    files[f"months/{month}/ic_by_timestamp.parquet"] = write_parquet(out / "ic_by_timestamp.parquet", ic_all)
    # continuous replay from 2026-01-01 (2026-01..10 = warm-up) to the end of the month
    panel = reference_panel(months)
    symbols = sorted(set().union(*(set(preds[t].symbol) for t in REPLAY_TAGS)))
    prices, rates = market(symbols, dirs, m1)
    daily_rows = []
    for tag in REPLAY_TAGS:
        sim, alone = replay(preds[tag], prices, rates, panel, m1)
        for layer, book in (("SLEEVE", sim.book), ("STANDALONE", alone)):
            d = daily(book)
            daily_rows.append(pd.DataFrame(dict(tag=tag, layer=layer, date=d.index, net=d.to_numpy())))
            led = book.ledger[(book.ledger.index >= m0) & (book.ledger.index < m1)]
            summary[tag].setdefault("layers", {})[layer] = dict(
                month_return=float(d[(d.index >= m0) & (d.index < m1)].sum()), traded=float(led.traded.sum()),
                fees=float(led.cost.sum()), funding=float(led.funding.sum()), mean_gross=float(led.gross.mean()),
                mean_net=float(led.net.mean()))
    dd = pd.concat(daily_rows, ignore_index=True)
    # append-only: sealed months are never recomputed; the replay's view of them is compared and reported
    ref = pd.read_parquet(C.ART / "eval" / "final_2026" / "daily_returns.parquet")[["tag", "layer", "date", "net"]]
    ref["date"] = _ns(ref.date)
    sealed = pd.concat([ref, _sealed_daily(months[:-1])], ignore_index=True) if months[:-1] else ref
    j = sealed.merge(dd, on=["tag", "layer", "date"], suffixes=("_sealed", "_now"))
    prefix = float(np.max(np.abs(j.net_sealed - j.net_now))) if len(j) else 0.0
    month_daily = dd[(dd.date >= m0) & (dd.date < m1)].reset_index(drop=True)
    files[f"months/{month}/daily_returns.parquet"] = write_parquet(out / "daily_returns.parquet", month_daily)
    trend = _trend(month)
    if trend is not None:
        files[f"months/{month}/trend_daily.parquet"] = write_parquet(out / "trend_daily.parquet", trend)
    rec = dict(month=month, stage=2, stage1_sha256=s1_sha, previous_state_sha256=prev_sha, created_utc=datetime.now(UTC).isoformat(),
               pipeline_code_sha256=C.sha(Path(__file__)), label_end=str(m1 + LABEL_EXTRA), summary=summary,
               replay_prefix_max_abs_diff_vs_sealed=prefix, trend_available=trend is not None, files=files)
    write_json(out / "stage2.json", rec)
    files_state = {**prev_rec["files"], **s1["files"], **files, f"months/{month}/stage1.json": s1_sha,
                   f"months/{month}/stage2.json": C.sha(out / "stage2.json")}
    write_json(state_path(month), dict(state=f"S_{month}", month=month, previous_state_sha256=prev_sha,
                                       created_utc=datetime.now(UTC).isoformat(), sealed_months=months,
                                       pipeline_code_sha256=C.sha(Path(__file__)), files=files_state))
    print(json.dumps(dict(month=month, state_sha=C.sha(state_path(month)), prefix=prefix,
                          ic={t: summary[t]["predictive"]["mean_ic"] for t in (INCUMBENT, CHALLENGER)},
                          sleeve={t: summary[t]["layers"]["SLEEVE"]["month_return"] for t in (INCUMBENT, CHALLENGER)}), indent=1))


def _sealed_daily(months):
    parts = [pd.read_parquet(ROOT / "months" / m / "daily_returns.parquet") for m in months]
    return pd.concat(parts, ignore_index=True).assign(date=lambda d: _ns(d.date)) if parts else None


def _trend(month):
    """TREND sleeve daily of the month from the FORWARD-1 product segments, when that pipeline has sealed it."""
    from research.tcn_l24_final_2026 import backtest as frozen

    p = frozen.SEG / f"P_ledger_{month}.parquet"
    if not p.is_file():
        return None
    t = pd.read_parquet(p)
    return pd.DataFrame(dict(date=_ns(pd.Series(pd.DatetimeIndex(t.index))), trend=t.B.to_numpy()))


# ------------------------------------------------------------------ looks (protocol sections 3 and 6)


def decide(look):
    """Look 1: descriptive after 6 months; Look 2: decision rule (a) + (b) after 12 months (2026-11..2027-10)."""
    from research.thesis_experimental_study import evaluate as E

    n = {1: 6, 2: 12}[int(look)]
    months = months_between(FIRST, "2027-10")[:n]
    for m in months:
        load_state(m)
    ic = pd.concat([pd.read_parquet(ROOT / "months" / m / "ic_by_timestamp.parquet") for m in months], ignore_index=True)
    a = ic[ic.tag == CHALLENGER].set_index("timestamp").ic
    b = ic[ic.tag == INCUMBENT].set_index("timestamp").ic
    j = pd.concat([a.rename("c"), b.rename("i")], axis=1).dropna()
    boot = E.ic_diff_bootstrap(j.c, j.i, block=336, resamples=2000, seed=0)
    d = _sealed_daily(months)
    sl = {t: d[(d.tag == t) & (d.layer == "SLEEVE")].set_index("date").net for t in (INCUMBENT, CHALLENGER)}
    sh = {t: E.sharpe(s) for t, s in sl.items()}
    rec = dict(look=int(look), months=months, ic_challenger=float(a.mean()), ic_incumbent=float(b.mean()), delta_ic_bootstrap=boot,
               sleeve_sharpe=sh)
    if int(look) == 2:
        rec["rule_a"] = bool(boot["lower"] > -0.005)
        rec["rule_b"] = bool(sh[CHALLENGER] >= sh[INCUMBENT] - 0.10)
        rec["recommendation"] = "REPLACE (author decides)" if rec["rule_a"] and rec["rule_b"] else "KEEP INCUMBENT"
    write_json(ROOT / f"LOOK_{int(look)}.json", rec)
    print(json.dumps(rec, indent=1, default=str))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["gate", "bootstrap", "predict", "evaluate", "decide", "download-metrics"])
    a.add_argument("arg", nargs="?")
    a.add_argument("--authorized", default="", help="comma-separated forward months the author has authorized")
    a.add_argument("--dry", action="store_true", help="gate development run: results to scratch, no record")
    x = a.parse_args()
    DRY["on"] = bool(x.dry)
    auth = [m for m in x.authorized.split(",") if m]
    if x.stage == "gate":
        {"G1": gate_G1, "G2": gate_G2, "G3": gate_G3, "G4": gate_G4}[x.arg]()
    elif x.stage == "bootstrap":
        bootstrap()
    elif x.stage == "predict":
        predict(x.arg, auth)
    elif x.stage == "evaluate":
        evaluate(x.arg, auth)
    elif x.stage == "decide":
        decide(x.arg)
    else:
        download_metrics(x.arg, auth)


if __name__ == "__main__":
    main()
