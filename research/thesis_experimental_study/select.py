"""Frozen decision rules of THESIS-EXPERIMENTAL-STUDY (written before any study run).

Tuning value of a configuration (tuning folds T = w0, w1, w2 only)
  For every seed k and fold w the learning curve c[k, w, e] = mean hourly Rank IC (execution_72h,
  >= 20 assets) of the OOF scores after epoch e (train.py curve mode, fold.json curve_oof_ic).
  m[e] = mean over seeds and folds (folds equally weighted).  The 3-epoch centred moving average
  (2 points at the ends) is maximised; E* = first maximiser.  T-IC = m[E*].
  A configuration's runs are fixed-epoch (no curve) when its epochs rule is `fixed`; then
  T-IC = mean over seeds/folds of the fold IC recomputed from predictions (evaluate.py).

SEL_SIMPLE(candidates): best = max T-IC; near = {T-IC >= best - DELTA}; choose the lowest
  complexity tuple in `near` (ties: higher T-IC).  Used for every within-phase choice.

Shortlist (phase 3 -> 4): see `shortlist`.
Confirmation (phase 8, folds K = w3, w4, w5, unblinded only after CANDIDATES_FROZEN.json):
  see `final_decision`.
"""

import numpy as np

from research.thesis_experimental_study import common as C

DELTA = 0.003          # practical-equivalence margin of mean Rank IC on the tuning folds
NI_MARGIN = 0.005      # non-inferiority margin of mean Rank IC on the confirmation folds
SHARPE_GUARD = 0.10    # max tolerated SLEEVE Sharpe shortfall (point) for a recommendation
ALPHA = 0.05           # family-wise level (Holm) of the confirmatory tests
MAX_FINALISTS = 2


def curve_matrix(run_ids):
    """[seeds, folds, epochs] curve OOF IC of the given runs (one run id per seed)."""
    mats = []
    for rid in run_ids:
        per_fold = []
        for w in C.TUNE_FOLDS:
            rec = C.read_json(C.RUNS / rid / f"w{w}" / "fold.json")
            if rec.get("curve_oof_ic") is None:
                raise ValueError(f"{rid} w{w} has no learning curve")
            per_fold.append(rec["curve_oof_ic"])
        mats.append(per_fold)
    return np.asarray(mats, dtype=float)


def epoch_star(mat):
    m = np.asarray(mat, dtype=float).mean(axis=(0, 1))
    sm = np.array([m[max(0, e - 1): e + 2].mean() for e in range(len(m))])
    e = int(np.argmax(sm))  # first maximiser
    return e + 1, m, sm


def config_value(run_ids):
    """Tuning value of one configuration from its learning curves."""
    mat = curve_matrix(run_ids)
    e, m, sm = epoch_star(mat)
    at = mat[:, :, e - 1]
    return dict(E_star=e, t_ic=float(m[e - 1]), smoothed=float(sm[e - 1]), curve_mean=m.tolist(),
                fold_ic=at.mean(axis=0).tolist(), seed_ic=at.mean(axis=1).tolist(),
                seed_sd=float(at.mean(axis=1).std(ddof=1)) if len(at) > 1 else None,
                all_folds_positive=bool((at.mean(axis=0) > 0).all()), seeds=len(run_ids))


def sel_simple(cands):
    """cands: list of dict(name, t_ic, complexity tuple).  Returns (chosen, near-set names)."""
    best = max(c["t_ic"] for c in cands)
    near = [c for c in cands if c["t_ic"] >= best - DELTA]
    chosen = sorted(near, key=lambda c: (tuple(c["complexity"]), -c["t_ic"]))[0]
    return chosen, [c["name"] for c in near]


def shortlist(fams):
    """fams: {family: dict(t_ic5, fold_ic5 [3], technical_ok, sleeve_sharpe_t, parameters)}.

    Gates: technical_ok (every run of the family's screening completed with finite losses,
    gradients and scores) and a positive seed-averaged IC in every tuning fold.
    Slots (at most two, deep families only): among the remaining eligible families take the
    best t_ic5; the tied set is every family within DELTA of it; within the tied set choose the
    higher seed-averaged SLEEVE Sharpe on T, then the fewer parameters.
    """
    elig = {f: v for f, v in fams.items() if v["technical_ok"] and all(x > 0 for x in v["fold_ic5"])}
    chosen, log = [], []
    for slot in range(MAX_FINALISTS):
        rest = {f: v for f, v in elig.items() if f not in chosen}
        if not rest:
            break
        top = max(v["t_ic5"] for v in rest.values())
        tied = [f for f, v in rest.items() if v["t_ic5"] >= top - DELTA]
        pick = sorted(tied, key=lambda f: (-rest[f]["sleeve_sharpe_t"], rest[f]["parameters"]))[0]
        chosen.append(pick)
        log.append(dict(slot=slot + 1, best_t_ic5=top, tied=tied, chosen=pick))
    return chosen, log, sorted(set(fams) - set(elig))


# ------------------------------------------------------------------ uncertainty


def block_bootstrap(d, block=336, resamples=2000, seed=0):
    """Circular-free contiguous block bootstrap of the mean of a per-timestamp series
    (research.xsec.metrics.block_bootstrap_ic scheme) with a one-sided p-value P(mean <= 0)."""
    v = np.asarray(d, dtype=float)
    v = v[np.isfinite(v)]
    block = int(min(block, len(v)))
    sums = np.r_[0, np.cumsum(v)]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(v) - block + 1, size=(resamples, int(np.ceil(len(v) / block))))
    draws = (sums[starts + block] - sums[starts]).sum(axis=1) / (starts.shape[1] * block)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(mean=float(v.mean()), lower=float(lo), upper=float(hi), p_le_0=float((draws <= 0).mean()),
                n=int(len(v)), block=block, resamples=resamples, draws_sd=float(draws.std(ddof=1)))


def holm(pvals):
    """Holm step-down adjusted p-values (dict name -> p)."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m, run, out = len(names), 0.0, {}
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


FAMILY_RANK = {"MOMENTUM": 0, "RIDGE": 1, "LINEAR": 1, "MLP": 2, "GRU": 3, "LSTM": 3, "TCN": 3, "TRANSFORMER": 3}


def complexity(family, parameters):
    return (FAMILY_RANK[family], int(parameters))


def final_decision(ref, cands):
    """Pre-registered recommendation rule on the confirmation folds.

    ref / each cand: dict(name, family, parameters, d_ic (per-timestamp IC series of cand - ref,
    seed-averaged per hour, aligned), fold_d_ic [3], sleeve_sharpe, ref_sleeve_sharpe).
    A candidate more complex than the reference must show superiority: Holm-adjusted one-sided
    p < ALPHA, mean delta > 0 in >= 2 of 3 confirmation folds and SLEEVE Sharpe shortfall
    <= SHARPE_GUARD.  A candidate not more complex than the reference must show non-inferiority:
    lower 95 % bound of the delta > -NI_MARGIN and the same Sharpe guard.  Among qualifying
    candidates the lowest complexity wins (ties: larger mean delta).  None -> keep the reference.
    """
    p = {c["name"]: c["boot"]["p_le_0"] for c in cands}
    adj = holm(p) if p else {}
    rows = []
    for c in cands:
        more = complexity(c["family"], c["parameters"]) > complexity(ref["family"], ref["parameters"])
        guard = c["sleeve_sharpe"] >= c["ref_sleeve_sharpe"] - SHARPE_GUARD
        folds_pos = sum(x > 0 for x in c["fold_d_ic"])
        if more:
            ok = adj[c["name"]] < ALPHA and folds_pos >= 2 and guard
            test = "superiority"
        else:
            ok = c["boot"]["lower"] > -NI_MARGIN and guard
            test = "non-inferiority"
        rows.append(dict(name=c["name"], test=test, holm_p=adj.get(c["name"]), folds_positive=folds_pos,
                         sharpe_guard=bool(guard), qualifies=bool(ok), more_complex=bool(more)))
    q = [c for c, r in zip(cands, rows) if r["qualifies"]]
    if not q:
        return dict(recommended=ref["name"], reason="no candidate met its pre-registered test", tests=rows)
    q = sorted(q, key=lambda c: (complexity(c["family"], c["parameters"]), -c["boot"]["mean"]))
    current, steps = q[0], []
    for c in q[1:]:  # a more complex qualifier replaces a simpler one only by reliable superiority
        diff = (c["d_ic"] - current["d_ic"]).dropna()
        b = block_bootstrap(diff)
        fold_pos = sum(x - y > 0 for x, y in zip(c["fold_d_ic"], current["fold_d_ic"]))
        up = b["lower"] > 0 and fold_pos >= 2
        steps.append(dict(challenger=c["name"], incumbent=current["name"], boot=b, folds_positive=fold_pos, replaces=up))
        if up:
            current = c
    return dict(recommended=current["name"], reason="simplest qualifying candidate unless a more complex one is "
                "reliably better", tests=rows, simplicity_steps=steps)
