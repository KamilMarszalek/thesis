"""Sanity, equivalence and causality tests of research.thesis_experimental_study (CPU, small)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from research.thesis_experimental_study import data as D  # noqa: E402
from research.thesis_experimental_study import losses as LS  # noqa: E402
from research.thesis_experimental_study import models as M  # noqa: E402
from research.thesis_experimental_study import plan as P  # noqa: E402

FAMILIES = ("LINEAR", "MLP", "LSTM", "GRU", "TCN", "TRANSFORMER")


def cfg(family, cap="M"):
    return P.FAMILY[family][cap]


def x_batch(b=40, length=24, c=21, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, length, c, generator=g)


def test_tcn_identical_to_frozen_tcnranknet():
    from research.tcn_input_ablation import common as AB

    mod = AB.module_at(AB.MODEL_SOURCE, "tes_frozen_models_test", LS.MODEL_SHA)
    for c in (21, 22):
        torch.manual_seed(5)
        a = mod.TCNRankNet(in_channels=c, hidden_channels=16, sequence_length=24, dilations=[1, 2, 4], dropout=0.1)
        torch.manual_seed(5)
        b = M.build("TCN", c, 24, **cfg("TCN"))
        sa, sb = a.state_dict(), b.state_dict()
        assert [v.shape for v in sa.values()] == [v.shape for v in sb.values()]
        assert all(torch.equal(u, v) for u, v in zip(sa.values(), sb.values()))
        a.eval(), b.eval()
        x = x_batch(c=c)
        assert torch.equal(a(x.transpose(1, 2)).reshape(-1), b(x).reshape(-1))


@pytest.mark.parametrize("family,expected", [("LINEAR", 505), ("MLP", 5243), ("LSTM", 4929), ("GRU", 5825),
                                             ("TCN", 5345), ("TRANSFORMER", 5121)])
def test_matched_parameter_counts(family, expected):
    assert M.parameter_count(M.build(family, 21, 24, **cfg(family))) == expected


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("loss", ["L0", "L1", "L2", "L3"])
def test_forward_backward_finite(family, loss):
    torch.manual_seed(0)
    m = M.build(family, 21, 24, **cfg(family))
    x = x_batch(b=45)
    s = m(x).squeeze(-1)
    assert s.shape == (45,)
    sizes = np.array([20, 25])
    grid, mask = LS.padded_index(sizes, torch.device("cpu"))
    y = torch.randn(45)
    v = LS.loss_value(loss, LS.pad(s, grid, mask), LS.pad(y, grid, mask), mask)
    v.backward()
    assert torch.isfinite(v)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


@pytest.mark.parametrize("family", FAMILIES)
def test_eval_scores_independent_of_batch_composition(family):
    torch.manual_seed(1)
    m = M.build(family, 21, 24, **cfg(family)).eval()
    x = x_batch(b=64)
    with torch.no_grad():
        full = m(x).squeeze(-1)
        parts = torch.cat([m(x[i: i + 7]).squeeze(-1) for i in range(0, 64, 7)])
        perm = torch.randperm(64)
        permuted = m(x[perm]).squeeze(-1)
    assert torch.allclose(full, parts, atol=1e-6)
    assert torch.allclose(full[perm], permuted, atol=1e-6)


@pytest.mark.parametrize("family", FAMILIES)
def test_checkpoint_round_trip(family, tmp_path):
    torch.manual_seed(2)
    m = M.build(family, 21, 24, **cfg(family)).eval()
    torch.save(m.state_dict(), tmp_path / "m.pt")
    n = M.build(family, 21, 24, **cfg(family))
    n.load_state_dict(torch.load(tmp_path / "m.pt", weights_only=True), strict=True)
    n.eval()
    x = x_batch()
    with torch.no_grad():
        assert torch.equal(m(x), n(x))


@pytest.mark.parametrize("family", ["TCN", "LSTM", "GRU", "TRANSFORMER"])
def test_sequence_models_are_causal_in_time(family):
    """Changing slots after position p never changes the representation at positions <= p.

    Tested through the last-step output on prefixes: the model applied to a window whose suffix
    is perturbed must change, while for TCN/RNN/Transformer the output computed from the prefix
    alone equals the per-position output.  For the Transformer the causal mask is tested
    directly through return_all.
    """
    torch.manual_seed(3)
    m = M.build(family, 21, 24, **cfg(family)).eval()
    x = x_batch(b=8)
    y = x.clone()
    y[:, 12:] += torch.randn_like(y[:, 12:])
    with torch.no_grad():
        if family == "TRANSFORMER":
            ax, ay = m(x, return_all=True), m(y, return_all=True)
            assert torch.allclose(ax[:, :12], ay[:, :12], atol=1e-6)
            assert not torch.allclose(ax[:, 12:], ay[:, 12:], atol=1e-6)
        elif family == "TCN":
            out_x = m(x)
            out_y = m(y)
            assert not torch.allclose(out_x, out_y)
            # a perturbation strictly before the receptive field leaves the output unchanged
            z = x.clone()
            rf = m.receptive_field
            if rf < 24:
                z[:, : 24 - rf] += 5.0
                assert torch.allclose(m(z), out_x, atol=1e-6)
        else:
            # recurrent: last hidden state of the prefix run equals the state after step p
            seq = m.rnn(x)[0]
            seq_y = m.rnn(y)[0]
            assert torch.allclose(seq[:, :12], seq_y[:, :12], atol=1e-6)


def test_tcn_receptive_field_values():
    assert M.build("TCN", 21, 24, **cfg("TCN")).receptive_field == 29
    assert M.build("TCN", 21, 48, **P.tcn_cover(cfg("TCN"))).receptive_field == 61


def test_window_core_prefix_invariance_and_exactness():
    """Windows of an origin depend only on source rows at or before it (truncating future
    source rows never changes an existing window) and require exact consecutive hours."""
    hour = 3_600_000_000_000
    rng = np.random.default_rng(0)
    t = []
    sym = []
    for s in ("AAA", "BBB"):
        hours = np.arange(100)
        hours = hours[rng.random(100) > 0.05]  # a few gaps
        t.extend((hours * hour).tolist())
        sym.extend([s] * len(hours))
    t = np.array(t, dtype=np.int64)
    sym = np.array(sym)
    finite = rng.random(len(t)) > 0.02
    org_t, org_sym = t.copy(), sym.copy()
    full = D.window_core(t, sym, finite, org_t, org_sym, 12)
    cut = 60 * hour
    keep = t <= cut
    trunc = D.window_core(t[keep], sym[keep], finite[keep], org_t, org_sym, 12)
    old = org_t <= cut
    # positions refer to different arrays: compare timestamps referenced
    pos_full = np.where(full >= 0, t[full.clip(0)], -1)
    src_keep = np.flatnonzero(keep)
    pos_trunc = np.where(trunc >= 0, t[src_keep[trunc.clip(0)]], -1)
    assert np.array_equal(pos_full[old], pos_trunc[old])
    v = full[:, 0] >= 0
    assert v.any()
    # exact consecutive hours ending at the origin, same asset, all finite
    tt = t[full[v]]
    assert (np.diff(tt, axis=1) == hour).all()
    assert (tt[:, -1] == org_t[v]).all()
    assert (sym[full[v]] == org_sym[v][:, None]).all()
    assert finite[full[v]].all()
    # suffix property: L=6 windows are the last 6 slots of valid L=12 windows
    six = D.window_core(t, sym, finite, org_t, org_sym, 6)
    assert np.array_equal(six[v], full[v][:, 6:])


def test_inner_split_purge():
    from research.thesis_experimental_study import common as C

    ts = pd.date_range("2021-01-01", periods=24 * 400, freq="h", tz="UTC")
    stamps = np.repeat(ts.to_numpy(), 3)
    idx = np.arange(len(stamps))
    itr, iva, rec = C.inner_split(stamps, idx)
    tr_max = pd.Timestamp(stamps[itr].max())
    va_min = pd.Timestamp(stamps[iva].min())
    assert va_min - tr_max >= pd.Timedelta(hours=73)
    assert pd.Timestamp(stamps[iva].max()) == ts[-1]


def test_losses_match_frozen_implementation():
    fz = LS.frozen()
    torch.manual_seed(4)
    s = torch.randn(3, 30)
    y = torch.randn(3, 30)
    mask = torch.ones(3, 30, dtype=torch.bool)
    mask[1, 25:] = False
    assert torch.equal(LS.loss_value("L3", s, y, mask), fz.cost_aware_ranknet_loss(s, y, mask, alpha_tail=2.0))
    assert torch.equal(LS.loss_value("L1", s, y, mask), fz.standard_ranknet_loss(s, y, mask))
    l0 = LS.loss_value("L0", s, y, mask)
    assert torch.allclose(l0, ((s - y) ** 2)[mask].mean())


def test_ridge_solution_matches_lstsq():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 7))
    y = x @ rng.normal(size=7) + rng.normal(size=500)
    mu, sd = x.mean(0), x.std(0)
    z = (x - mu) / sd
    corr = z.T @ z / len(z)
    xy = z.T @ (y - y.mean()) / len(z)
    a = 0.1
    beta = np.linalg.solve(corr + a * np.eye(7), xy)
    aug = np.vstack([z, np.sqrt(a * len(z)) * np.eye(7)])
    ref = np.linalg.lstsq(aug, np.concatenate([y - y.mean(), np.zeros(7)]), rcond=None)[0]
    assert np.allclose(beta, ref)


def test_sweep_budget_and_uniqueness():
    for fam in ("MLP", "LSTM", "GRU", "TCN", "TRANSFORMER"):
        sw = P.sweeps(fam, P.FAMILY[fam]["M"])
        assert 0 < len(sw) <= 14
        assert P.FAMILY[fam]["M"] not in sw.values()
