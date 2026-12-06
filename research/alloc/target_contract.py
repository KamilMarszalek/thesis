"""ALLOC-TARGET-REFREEZE-1: the causal marginal-portfolio-impact target, as executable contract.

Everything a later label run needs is here, and nothing that would produce a label on its own:

* `tilt_at` -- the frozen ALLOC mapping (research.alloc.mapping.allocate) applied to the MLP
  signal book at one decision timestamp only; p = 0.5 +/- 0.02 gives q = q0 +/- 0.01.
* `impulse_kernel` -- the exact desired-path difference caused by that one decision: rows
  t+2 .. t+13 move by 0.5 * (tilted - neutral) / 12 (0.5 = the frozen PORT blend ratio, 1/12 =
  the frozen sleeve average). Mathematically identical to re-running desired_portfolio on the
  tilted book; numerically it avoids the cumulative-sum residue that a full re-run leaves on
  every later row (ALLOC-EXEC-ALIGN-0), so the counterfactual paths differ only where the
  decision acts.
* `Engine` -- a transcription of the frozen tracking.TrackedBook loop (bookprobe.replay) with the
  canonical EVENT-INTERVAL / HELD-THROUGH funding of research.xsec.funding_events booked per
  step in the exact accumulation order of its method A. The complete Markov state carried from
  one step to the next is (quantity, last mark); desired path, prices, funding events, coverage,
  budget, cost and capital are exogenous. The engine starts from any carried state.
* `recouple` -- the variable response end: first step u >= t+14 (the impulse has left the
  desired stream) with L1 post-trade notional distance <= 1e-9 and identical last marks,
  confirmed for the next 24 steps; guard 2160 h after the first effect; development boundary.
* `counterfactual` -- one decision's PLUS / ZERO / MINUS branches from the neutral state carried
  into step t+2, with per-step differential accounting through tau and the frozen status codes.

Nothing reads 2026: funding files are scanned with a calc_time < 2026-01-01 filter.
"""

# ruff: noqa: E501
import numpy as np
import pandas as pd

from research.alloc import mapping
from research.xsec import blend
from research.xsec.funding_events import COMPLETE, HOUR_NS, FundingEvents, step_instants
from research.xsec.tracking import COST_ONE_WAY, PRIMARY_ANNUAL_TURNOVER, SLEEVES, hourly_budget

END = pd.Timestamp("2026-01-01", tz="UTC")
Q0 = 0.50
EPSILON_Q = 0.01
P_PLUS, P_ZERO, P_MINUS = 0.52, 0.50, 0.48  # frozen mapping: q = q0 + DELTA_MAX * (2p - 1)
DELTA_MAX = mapping.DELTA_MAX
PORT_RATIO = blend.RATIO
FIRST_EFFECT = 2  # desired rows t+2 .. t+13 (tracking.desired_portfolio: signals u-13 .. u-2)
IMPULSE_LAST = 13
RECOUPLING_TOLERANCE = 1e-9
CONFIRMATION_STEPS = 24
MAX_RESPONSE_SEARCH_HOURS = 2160
BUDGET = hourly_budget(PRIMARY_ANNUAL_TURNOVER)
COST = COST_ONE_WAY

STATUSES = ("VALID_POSITIVE", "VALID_NEGATIVE", "TIE", "NO_ACTIONABLE_BOOK", "RIGHT_CENSORED", "COMPUTE_CENSORED",
            "UNKNOWN_FUNDING", "MISSING_MARKET_DATA", "INVALID_COUNTERFACTUAL_STATE", "CAUSAL_SCORE_UNAVAILABLE",
            "B3_ANCHOR_UNAVAILABLE")


# ---------------------------------------------------------------------------------------------
# the action
# ---------------------------------------------------------------------------------------------
def actionable(sized_rows):
    """A decision is actionable iff the MLP signal book at t has a non-empty long and short leg."""
    if sized_rows is None or len(sized_rows) == 0:
        return False
    return bool((sized_rows.weight > 0).any() and (sized_rows.weight < 0).any())


def tilt_at(sized_rows, p):
    """Frozen ALLOC mapping on the rows of one decision timestamp (all rows share that timestamp)."""
    stamp = sized_rows.timestamp.iloc[0]
    return mapping.allocate(sized_rows, pd.Series({stamp: p}))


def action_audit(sized_rows, p):
    """Gross, names, signs, within-leg ratios and q before/after one tilt."""
    out = tilt_at(sized_rows, p)
    before, after = mapping.leg_gross(sized_rows).iloc[0], mapping.leg_gross(out).iloc[0]
    w0, w1 = sized_rows.weight.to_numpy(), out.weight.to_numpy()
    ratios = []
    for sign in (1.0, -1.0):
        leg = np.sign(w0) == sign
        if leg.sum() > 1:
            ratios.append(float(np.max(np.abs(w1[leg] / w1[leg].sum() - w0[leg] / w0[leg].sum()))))
    return dict(q0=float(before.q0), q=float(after.q0), gross_before=float(before.gross), gross_after=float(after.gross),
                gross_gap=float(abs(after.gross - before.gross)), names_equal=bool((out.symbol.to_numpy() == sized_rows.symbol.to_numpy()).all()),
                signs_equal=bool((np.sign(w1) == np.sign(w0)).all()), within_leg_share_gap=max(ratios) if ratios else 0.0,
                multiplier_long=float(w1[w0 > 0][0] / w0[w0 > 0][0]), multiplier_short=float(w1[w0 < 0][0] / w0[w0 < 0][0]))


def port_signal(mlp, b3):
    """Frozen blend: 0.5 * MLP + 0.5 * B3 on the union of (timestamp, symbol), no renormalisation."""
    return blend.blend_signal_weights(mlp, b3)


def impulse_kernel(neutral_rows, tilted_rows, columns):
    """Per-symbol change of each desired row t+2 .. t+13 caused by the decision at t."""
    delta = (tilted_rows.set_index("symbol").weight - neutral_rows.set_index("symbol").weight)
    return (PORT_RATIO * delta).reindex(columns).fillna(0.0).to_numpy(dtype=float) / SLEEVES


# ---------------------------------------------------------------------------------------------
# funding, firewalled
# ---------------------------------------------------------------------------------------------
class FirewalledFundingEvents(FundingEvents):
    """funding_events.FundingEvents with the < 2026 filter pushed into the scan."""

    def load(self, symbol):
        if symbol not in self._cache:
            path = self.directory / f"{symbol}.parquet"
            if not path.exists():
                self._cache[symbol] = None
            else:
                raw = pd.read_parquet(path, filters=[("calc_time", "<", self.end)]).sort_index()
                raw = raw[raw.index < self.end]
                hours = raw.funding_interval_hours.astype(float)
                hours = hours.fillna(hours.median()).fillna(8.0)
                self._cache[symbol] = (raw.index.as_unit("ns").asi8, raw.last_funding_rate.to_numpy(dtype=float), hours.to_numpy())
        return self._cache[symbol]


def funding_schedule(events, symbols, grid):
    """Per step, the (column, rate) settlements of method A in its accumulation order, and coverage."""
    edges = step_instants(grid)
    per_step = [[] for _ in range(len(edges))]
    for j, symbol in enumerate(symbols):
        times, rates = events.events_between(symbol, pd.Timestamp(edges[0] - HOUR_NS, tz="UTC"), pd.Timestamp(edges[-1], tz="UTC"))
        rows = np.searchsorted(edges, times, side="left")
        for u, rate in zip(rows, rates, strict=True):
            per_step[u].append((j, rate))
    schedule = [(np.array([c for c, _ in s], dtype=np.int64), np.array([r for _, r in s], dtype=float)) for s in per_step]
    known = events.coverage(symbols, grid) == COMPLETE
    return schedule, known


# ---------------------------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------------------------
class Engine:
    """Frozen TrackedBook step, canonical funding, resumable from (quantity, last)."""

    def __init__(self, desired, price, schedule, known, budget=BUDGET, cost_one_way=COST, capital=1.0):
        self.desired = np.asarray(desired, dtype=float)
        self.price = np.asarray(price, dtype=float)
        self.schedule, self.known = schedule, np.asarray(known, dtype=bool)
        self.budget, self.cost_one_way, self.capital = float(budget), float(cost_one_way), float(capital)
        self.hours, self.assets = self.price.shape

    def initial(self):
        return np.zeros(self.assets), np.full(self.assets, np.nan)

    def run(self, start, stop, quantity, last, kernel=None, kernel_rows=None, accounting=True, keep_states=False):
        """Steps start .. stop-1 from the carried (quantity, last). `kernel` is added to desired rows in `kernel_rows`."""
        stop = min(stop, self.hours)
        steps = max(stop - start, 0)
        quantity, last = quantity.copy(), last.copy()
        post = np.zeros((steps, self.assets))
        out = {k: np.zeros(steps) for k in ("price", "funding", "cost", "traded", "forced_traded", "alpha")}
        unknown_carried = np.zeros((steps, self.assets), dtype=bool)
        carried_notional = np.zeros((steps, self.assets))
        states = [] if keep_states else None
        kernel_rows = set(kernel_rows or ())
        for k, step in enumerate(range(start, stop)):
            if keep_states:
                states.append((quantity.copy(), last.copy()))
            current = self.price[step]
            tradable = np.isfinite(current) & (current > 0)
            previous_mark = last.copy()
            carried = quantity * np.where(np.isfinite(previous_mark), previous_mark, 0.0)  # held through (C_{u-1}, C_u]
            last = np.where(tradable, current, last)
            mark = np.where(np.isfinite(last), last, 0.0)
            moved = np.where(np.isfinite(previous_mark), mark - previous_mark, 0.0)
            price_pnl = float(quantity @ moved) if accounting else 0.0
            notional = quantity * mark
            stranded = (~tradable) & (quantity != 0)
            forced_notional = float(np.abs(notional[stranded]).sum())
            if forced_notional > 0:
                quantity = np.where(stranded, 0.0, quantity)
                notional = quantity * mark
            weights = notional / self.capital
            target = self.desired[step] + kernel if (kernel is not None and step in kernel_rows) else self.desired[step]
            gap = np.where(tradable, target - weights, 0.0)
            wanted = float(np.abs(gap).sum())
            alpha = 1.0 if wanted <= self.budget else self.budget / wanted
            trade = alpha * gap * self.capital
            traded = float(np.abs(trade).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                quantity = quantity + np.where(tradable, trade / np.where(mark > 0, mark, 1.0), 0.0)
            notional = quantity * mark
            post[k] = notional / self.capital
            out["alpha"][k] = alpha
            out["traded"][k] = (traded + forced_notional) / self.capital
            out["forced_traded"][k] = forced_notional / self.capital
            if accounting:
                funding = 0.0
                cols, rates = self.schedule[step]
                for c, r in zip(cols, rates, strict=True):
                    if self.known[step, c]:
                        funding -= carried[c] * r
                out["price"][k] = price_pnl / self.capital
                out["funding"][k] = funding / self.capital
                out["cost"][k] = -(self.cost_one_way * (traded + forced_notional) / self.capital)
                unknown_carried[k] = ~self.known[step] & (carried != 0)
                carried_notional[k] = carried
        out["net"] = out["price"] + out["funding"] + out["cost"]
        return dict(post=post, quantity=quantity, last=last, states=states, unknown=unknown_carried, carried=carried_notional, start=start, **out)


def neutral_states(engine):
    """Full neutral run keeping the state carried into every step (for branching)."""
    q, l0 = engine.initial()
    return engine.run(0, engine.hours, q, l0, accounting=False, keep_states=True)


# ---------------------------------------------------------------------------------------------
# response end
# ---------------------------------------------------------------------------------------------
def recouple(post_a, post_b, last_a, last_b, t_index, first_index, last_available_index,
             tolerance=RECOUPLING_TOLERANCE, confirmation=CONFIRMATION_STEPS, guard=MAX_RESPONSE_SEARCH_HOURS):
    """(status, tau_index) on arrays indexed from `first_index` (= t+2). last_* are per-step last marks."""
    dist = np.abs(post_a - post_b).sum(axis=1)
    same_marks = np.array([bool(np.array_equal(a, b, equal_nan=True)) for a, b in zip(last_a, last_b, strict=True)])
    earliest = t_index + IMPULSE_LAST + 1
    latest = min(t_index + FIRST_EFFECT + guard, last_available_index)
    for u in range(earliest, latest + 1):
        k = u - first_index
        if k >= len(dist):
            break
        if dist[k] <= tolerance and same_marks[k]:
            if u + confirmation > last_available_index:
                return "RIGHT_CENSORED", None
            window = slice(k + 1, k + 1 + confirmation)
            if len(dist[window]) == confirmation and (dist[window] <= tolerance).all() and same_marks[window].all():
                return "RECOUPLED", u
    if t_index + FIRST_EFFECT + guard > last_available_index:
        return "RIGHT_CENSORED", None
    return "COMPUTE_CENSORED", None


# ---------------------------------------------------------------------------------------------
# one decision
# ---------------------------------------------------------------------------------------------
def counterfactual(engine, states, t_index, kernel_plus, kernel_minus, last_available_index, numerical_zero=None):
    """Branch PLUS / ZERO / MINUS from the neutral state carried into t+2 and account through tau.

    `kernel_plus` / `kernel_minus` are the impulse kernels (zero vectors give the no-op control).
    Returns the frozen label record; `numerical_zero` (M units) is required for a sign.
    """
    first = t_index + FIRST_EFFECT
    stop = min(t_index + FIRST_EFFECT + MAX_RESPONSE_SEARCH_HOURS + CONFIRMATION_STEPS + 1, last_available_index + 1)
    if first >= engine.hours or first > last_available_index:
        return dict(status="RIGHT_CENSORED")
    quantity, last = states[first]
    rows = range(first, t_index + IMPULSE_LAST + 1)
    runs = {name: engine.run(first, stop, quantity, last, kernel=k, kernel_rows=rows, keep_states=True)
            for name, k in (("plus", kernel_plus), ("zero", None), ("minus", kernel_minus))}
    lasts = {n: np.array([s[1] for s in r["states"]]) for n, r in runs.items()}
    status, tau = recouple(runs["plus"]["post"], runs["minus"]["post"], lasts["plus"], lasts["minus"], t_index, first, last_available_index)
    record = dict(decision_index=t_index, first_effect_index=first, status=status)
    if status != "RECOUPLED":
        return record
    span = slice(0, tau - first + 1)
    diff = {f"{a}_{b}": float(np.sum(runs[a]["net"][span] - runs[b]["net"][span]))
            for a, b in (("plus", "minus"), ("plus", "zero"), ("zero", "minus"))}
    unknown = bool(((runs["plus"]["carried"][span] != runs["minus"]["carried"][span]) & (runs["plus"]["unknown"][span] | runs["minus"]["unknown"][span])).any())
    marks_missing = bool(any(((runs[n]["post"][span] != 0) & ~np.isfinite(lasts[n][span])).any() for n in runs))
    scale = float(sum(np.abs(runs[n]["net"][span]).sum() for n in runs))
    record.update(
        recoupling_index=tau, label_end_index=tau, confirmation_end_index=tau + CONFIRMATION_STEPS, label_duration_hours=tau - t_index,
        D=diff["plus_minus"], M=diff["plus_minus"] / (2 * EPSILON_Q), PLUS_MINUS=diff["plus_minus"], PLUS_ZERO=diff["plus_zero"], ZERO_MINUS=diff["zero_minus"],
        identity_gap=abs(diff["plus_minus"] - diff["plus_zero"] - diff["zero_minus"]), identity_tolerance=8 * np.finfo(float).eps * scale,
        price_delta=float(np.sum(runs["plus"]["price"][span] - runs["minus"]["price"][span])),
        funding_delta=float(np.sum(runs["plus"]["funding"][span] - runs["minus"]["funding"][span])),
        transaction_cost_delta=float(np.sum(runs["plus"]["cost"][span] - runs["minus"]["cost"][span])),
        forced_exit_delta=float(-COST * np.sum(runs["plus"]["forced_traded"][span] - runs["minus"]["forced_traded"][span])),
        zero_path_equals_neutral_state=bool(all(np.array_equal(runs["zero"]["states"][k][0], states[first + k][0]) for k in range(0, min(len(runs["zero"]["states"]), len(states) - first)))),
    )
    if not record["zero_path_equals_neutral_state"]:
        record["status"] = "INVALID_COUNTERFACTUAL_STATE"
    elif marks_missing:
        record["status"] = "MISSING_MARKET_DATA"
    elif unknown:
        record["status"] = "UNKNOWN_FUNDING"
    elif numerical_zero is not None:
        m = record["M"]
        record["status"] = "VALID_POSITIVE" if m > numerical_zero else "VALID_NEGATIVE" if m < -numerical_zero else "TIE"
    return record


def noop_control(engine, states, t_index, last_available_index, permutation=None):
    """Negative control: PLUS = MINUS = neutral. With `permutation`, MINUS runs on permuted columns.

    Accumulates the spurious per-step net difference over the whole guard (2160 h after the first
    effect, or to the development boundary), i.e. the longest span a real label may sum.
    """
    first = t_index + FIRST_EFFECT
    stop = min(first + MAX_RESPONSE_SEARCH_HOURS + 1, last_available_index + 1)
    quantity, last = states[first]
    a = engine.run(first, stop, quantity, last)
    if permutation is None:
        b = engine.run(first, stop, quantity, last)
        post_b = b["post"]
    else:
        perm = np.asarray(permutation)
        inverse = np.argsort(perm)
        schedule = [(inverse[c], r) for c, r in engine.schedule]
        schedule = [(c[np.argsort(c, kind="stable")], r[np.argsort(c, kind="stable")]) for c, r in schedule]
        other = Engine(engine.desired[:, perm], engine.price[:, perm], schedule, engine.known[:, perm], engine.budget, engine.cost_one_way, engine.capital)
        b = other.run(first, stop, quantity[perm], last[perm])
        post_b = b["post"][:, inverse]
    dist = np.abs(a["post"] - post_b).sum(axis=1)
    d = float(np.sum(a["net"] - b["net"]))
    return dict(decision_index=t_index, steps=int(stop - first), D=d, M=d / (2 * EPSILON_Q), max_state_distance=float(dist.max()) if len(dist) else 0.0,
                bitwise_identical_state=bool(np.array_equal(a["post"], post_b)),
                recoupling_index=(t_index + IMPULSE_LAST + 1) if (len(dist) > IMPULSE_LAST + CONFIRMATION_STEPS and (dist <= RECOUPLING_TOLERANCE).all()) else None)
