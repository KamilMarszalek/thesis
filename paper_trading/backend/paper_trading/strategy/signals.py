"""Signal Engine and Portfolio Engine: the crypto_quant SP550 target chain, one origin at a time.

A live session is one growing fold that starts at the first warm-up hour (the anchor). Scores of
every hour enter a session table. Origin t is finalized at t + 2 h, once the perpetual closes of
t and t + 1 are known (`prepare_futures`): 72-hour persistence of average ranks and of
median-centred scores (`persistent_signals`) is recomputed over the whole session table, exactly
as a batch run over the same fold computes it, and the finalized origin's slice is then sized:
XSEC magnitude weights (`weights_from_support`), B3 equal weights on the return_168h_rank anchors
(`weights_from_anchors`) and the 50/50 blend (`blend_targets`).

The desired book of row r is `desired_futures` over the applied targets: twelve tranches of
origins r-13 .. r-2, used at the close of r.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_quant.portfolio.sleeves.b3_signals import weights_from_anchors
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import size_target
from crypto_quant.portfolio.sleeves.xsec_weights import (
    _TARGET_INDEX,
    FuturesSupport,
    TargetWeights,
    blend_targets,
    desired_futures,
    prepare_futures,
    weights_from_support,
)
from paper_trading.strategy.prediction import SCORE

HOUR = pd.Timedelta(hours=1)
SIGNAL_COLUMNS = ["p_mag", "strength", "eligible", "selection", "w_x7", "w_b3", "weight"]


class HourTable:
    """Hourly timestamp x symbol table grown one row at a time."""

    def __init__(self):
        self.first = None
        self.columns = {}
        self.data = np.full((0, 0), np.nan)
        self.rows = 0
        self._frame = None

    def _ensure(self, rows, cols):
        r, c = self.data.shape
        if rows > r or cols > c:
            grown = np.full((max(rows, 2 * r, 64), max(cols, c + 32)), np.nan)
            grown[:r, :c] = self.data
            self.data = grown

    def put(self, stamp, values):
        stamp = pd.Timestamp(stamp)
        if self.first is None:
            self.first = stamp
        row = int((stamp - self.first) / HOUR)
        if row < 0:
            raise ValueError("HourTable rows must be added in time order")
        for symbol in values.index:
            if symbol not in self.columns:
                self.columns[symbol] = len(self.columns)
        self._ensure(row + 1, len(self.columns))
        self.data[row, [self.columns[s] for s in values.index]] = values.to_numpy(dtype=float)
        self.rows = max(self.rows, row + 1)
        self._frame = None

    def frame(self):
        if self._frame is None:
            names = list(self.columns)
            grid = pd.date_range(self.first, periods=self.rows, freq="h", tz="UTC") if self.rows else \
                pd.DatetimeIndex([], tz="UTC")
            self._frame = pd.DataFrame(
                self.data[: self.rows, : len(names)].copy(), index=grid, columns=pd.Index(names, dtype=object)
            )
        return self._frame


@dataclass
class StampDecision:
    stamp: pd.Timestamp  # the finalized origin
    rows: pd.DataFrame  # index symbol; SIGNAL_COLUMNS, for symbols with a persistent rank
    weights: pd.Series  # symbol -> blended weight (non-zero)
    reason: str


def _empty_rows():
    return pd.DataFrame(columns=SIGNAL_COLUMNS, index=pd.Index([], dtype=object, name="symbol"), dtype=float)


def session_schedule(anchor, end_exclusive):
    return FoldSchedule(0, anchor, end_exclusive)


def _at(weights, stamp):
    if not len(weights.weights):
        return pd.Series(dtype=float)
    return weights.weights.xs(stamp, level="timestamp")


class SignalEngine:
    def __init__(self, anchor, start):
        self.anchor = pd.Timestamp(anchor)
        self.start = pd.Timestamp(start)
        self.scores = HourTable()
        self.anchors = HourTable()

    def add_scores(self, stamp, frame):
        """All ready, scored origins of one hour: columns symbol, score, return_168h_rank."""
        stamp = pd.Timestamp(stamp)
        if stamp < self.anchor:
            raise ValueError(f"Scores at {stamp} precede the session anchor {self.anchor}")
        if not len(frame):
            return
        symbols = frame.symbol.to_numpy()
        self.scores.put(stamp, pd.Series(frame[SCORE].to_numpy(dtype=float), index=symbols))
        self.anchors.put(stamp, pd.Series(frame.return_168h_rank.to_numpy(dtype=float), index=symbols))

    def scored(self, stamp):
        table = self.scores.frame()
        return stamp in table.index and bool(table.loc[stamp].notna().any())

    def decide(self, origin, closes):
        """Finalize origin `origin` at origin + 2 h. `closes`: perp closes at origin and origin + 1 h."""
        origin = pd.Timestamp(origin)
        if not self.scored(origin):
            return StampDecision(origin, _empty_rows(), pd.Series(dtype=float), "NO_SCORES")
        scores = self.scores.frame()
        schedule = session_schedule(self.anchor, origin + 3 * HOUR)
        closes = closes.reindex(columns=scores.columns)
        archive = dict.fromkeys(scores.columns, self.anchor)  # live data needs no archive admission
        support = prepare_futures(scores, schedule, closes, archive, origin + 2 * HOUR)
        ranks = support.ranks.loc[[origin]]
        finite = ranks.columns[np.isfinite(ranks.loc[origin].to_numpy(dtype=float))]
        if not len(finite):
            return StampDecision(origin, _empty_rows(), pd.Series(dtype=float), "PERSISTENCE_WARMUP")
        part = FuturesSupport(schedule, ranks, support.strength.loc[[origin]], support.members.loc[[origin]])
        anchors = self.anchors.frame().reindex(index=ranks.index, columns=ranks.columns)
        xsec = weights_from_support(part)
        b3 = weights_from_anchors(part, anchors)
        blended = blend_targets(xsec, b3)
        members = part.members.loc[origin]
        selection = size_target(ranks.loc[origin, members])
        rows = pd.DataFrame(
            {
                "p_mag": ranks.loc[origin, finite],
                "strength": part.strength.loc[origin, finite],
                "eligible": members.loc[finite].astype(float),
                "selection": selection.reindex(finite),
                "w_x7": _at(xsec, origin).reindex(finite),
                "w_b3": _at(b3, origin).reindex(finite),
                "weight": _at(blended, origin).reindex(finite),
            }
        ).rename_axis("symbol")
        weights = _at(blended, origin)
        return StampDecision(origin, rows, weights, "OK" if len(weights) else "NO_ELIGIBLE_BOOK")


class PortfolioEngine:
    """Applied blended targets of the session, and the desired book of each row."""

    def __init__(self, anchor):
        self.anchor = pd.Timestamp(anchor)
        self.signals = {}  # origin -> Series of non-zero blended weights
        self.columns = []
        self._targets = None

    def add(self, origin, weights):
        origin = pd.Timestamp(origin)
        if origin < self.anchor:
            raise ValueError(f"Target origin {origin} precedes the session anchor {self.anchor}")
        weights = weights[weights != 0]
        if len(weights):
            self.signals[origin] = weights.astype(float)
            self.columns = sorted(set(self.columns) | set(weights.index))
            self._targets = None

    def targets(self):
        if self._targets is None:
            parts = [
                pd.Series(w.to_numpy(), index=pd.MultiIndex.from_product([[t], w.index], names=_TARGET_INDEX))
                for t, w in sorted(self.signals.items())
            ]
            self._targets = pd.concat(parts) if parts else pd.Series(
                dtype=float, index=pd.MultiIndex.from_arrays([pd.DatetimeIndex([], tz="UTC"), pd.Index([], dtype=object)],
                                                             names=_TARGET_INDEX))
        return self._targets

    def target_row(self, row):
        """Desired weights of book row `row` (targets of origins row-13 .. row-2), Series by symbol."""
        row = pd.Timestamp(row)
        if row < self.anchor:
            return pd.Series(dtype=float)
        weights = self.targets()
        known = weights[weights.index.get_level_values("timestamp") <= row - 2 * HOUR]
        targets = TargetWeights(session_schedule(self.anchor, row + 2 * HOUR), "XSEC+B3", known, None)
        desired = desired_futures(targets, row + HOUR)
        return desired.loc[row] if len(desired.columns) else pd.Series(dtype=float)
