"""Synthetic checks of the PERSIST-1 score transforms (no study data is read)."""

import numpy as np
import pandas as pd
import pytest

from research.thesis_experimental_study import persist as P

H = pd.Timedelta(hours=1)


def _frame(seed=0, n_sym=5, hours=80, drop=((1, 30), (1, 31), (2, 50))):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2023-01-01", tz="UTC")
    rows = []
    for i in range(n_sym):
        for h in range(hours):
            if (i, h) in drop:
                continue
            rows.append(dict(timestamp=t0 + h * H, symbol=f"S{i}", score=rng.normal() * (i + 1), origin_index=len(rows)))
    f = pd.DataFrame(rows)
    return f.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # arbitrary row order


def _z(d):
    g = d.groupby("timestamp").v
    sd = g.transform("std").fillna(0.0).replace(0.0, 1.0)
    return (d.v - g.transform("mean")) / sd


def _ref_smooth(f, h):
    a = 1 - 2 ** (-1 / h)
    d = f.rename(columns={"score": "v"}).copy()
    d["v"] = _z(d)
    d = d.sort_values(["symbol", "timestamp"])
    out, prev = {}, {}
    for idx, r in d.iterrows():
        p = prev.get(r.symbol)
        m = r.v if p is None or p[0] != r.timestamp - H else (1 - a) * p[1] + a * r.v
        prev[r.symbol] = (r.timestamp, m)
        out[idx] = m
    d["v"] = pd.Series(out)
    return _z(d).reindex(f.index)


def _ref_innov(f, b):
    d = f.rename(columns={"score": "v"}).copy()
    d["v"] = _z(d)
    look = {(r.symbol, r.timestamp): r.v for r in d.itertuples()}
    d["v"] = [r.v + b * (r.v - look[(r.symbol, r.timestamp - 24 * H)]) if (r.symbol, r.timestamp - 24 * H) in look
              else r.v for r in d.itertuples()]
    return _z(d)


def test_z_moments_and_keys():
    f = _frame()
    out = P.transform(f, "Z", 0, 0)
    assert out[["timestamp", "symbol", "origin_index"]].equals(f[["timestamp", "symbol", "origin_index"]])
    g = out.groupby("timestamp").score
    assert np.allclose(g.mean(), 0, atol=1e-12)
    assert np.allclose(g.std(), 1, atol=1e-12)


def test_raw_is_identity():
    f = _frame()
    assert P.transform(f, "RAW", 0, 0).equals(f)


@pytest.mark.parametrize("h", [6, 24, 72])
def test_smooth_matches_reference_with_restart(h):
    f = _frame()
    assert np.allclose(P.transform(f, f"SMOOTH{h}", 0, 0).score, _ref_smooth(f, h), atol=1e-12)


@pytest.mark.parametrize("b", [0.5, 1.0, 2.0])
def test_innov_matches_reference(b):
    f = _frame()
    assert np.allclose(P.transform(f, f"INNOV{b:g}", 0, 0).score, _ref_innov(f, b), atol=1e-12)


def test_noise_deterministic_and_seeded():
    f = _frame()
    a = P.transform(f, "NOISE1", 2, 3).score
    assert np.array_equal(a, P.transform(f, "NOISE1", 2, 3).score)
    assert not np.allclose(a, P.transform(f, "NOISE1", 2, 4).score)
    assert not np.allclose(a, P.transform(f, "NOISE1", 3, 3).score)
    # row order of the input does not change the per-key value
    g = f.sample(frac=1.0, random_state=9).reset_index(drop=True)
    m = f.assign(a=a).merge(g.assign(b=P.transform(g, "NOISE1", 2, 3).score), on=["timestamp", "symbol"])
    assert np.allclose(m.a, m.b)


@pytest.mark.parametrize("v", ["Z", "SMOOTH24", "INNOV1"])
def test_causal_truncation(v):
    f = _frame()
    cut = f.timestamp.min() + 60 * H
    full = f.assign(t=P.transform(f, v, 0, 0).score)
    past = f[f.timestamp <= cut].reset_index(drop=True)
    part = past.assign(t=P.transform(past, v, 0, 0).score)
    m = full.merge(part, on=["timestamp", "symbol"])
    assert len(m) == len(past) and np.allclose(m.t_x, m.t_y, atol=1e-12)


def test_smoothing_raises_and_innovation_lowers_persistence():
    rng = np.random.default_rng(1)
    t0 = pd.Timestamp("2023-01-01", tz="UTC")
    base = rng.normal(size=30)
    rows = []
    x = base.copy()
    for h in range(400):
        x = 0.97 * x + 0.25 * rng.normal(size=30)
        rows += [dict(timestamp=t0 + h * H, symbol=f"S{i}", score=x[i]) for i in range(30)]
    f = pd.DataFrame(rows)
    per = {v: float(P.persistence_hourly(P.transform(f, v, 0, 0)).mean()) for v in ("Z", "SMOOTH72", "INNOV1", "NOISE1")}
    assert per["SMOOTH72"] > per["Z"] > per["INNOV1"]
    assert per["NOISE1"] < per["Z"]
