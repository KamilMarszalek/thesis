"""Stateful hourly adapters over `quant.signals` for live/replay sessions.

Accumulates hourly model scores and 7-day momentum ranks (`return_168h_rank`) as they arrive.
Each origin `t` is finalized at `t + 2h` once perpetual closes of `t` and `t + 1h` confirm
tradability: `quant.signals.cross_sectional` computes 72h persistent ranks/strengths, TCN
magnitude weights, weekly momentum weights, their 50/50 blend, and the 12-tranche desired book.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from paper_trading.strategy.prediction import SCORE
from quant.nat import not_nat
from quant.signals.cross_sectional import (
    TARGET_INDEX,
    FuturesSupport,
    TargetWeights,
    blend_weights,
    desired_book,
    momentum_weights,
    prepare_futures,
    tcn_weights,
)
from quant.signals.persistence import HourlySchedule
from quant.signals.sizing import size_target

HOUR = not_nat(pd.Timedelta(hours=1))
SIGNAL_COLUMNS = [
    "persistent_rank",
    "strength",
    "eligible",
    "selection",
    "tcn_weight",
    "momentum_weight",
    "weight",
]


class HourTable:
    """Hourly `[timestamp x symbol]` table grown append-only one hour at a time."""

    def __init__(self) -> None:
        self.first = None
        self.columns = {}
        self.data = np.full((0, 0), np.nan)
        self.rows = 0
        self._frame = None

    def _ensure(self, rows: int, cols: int) -> None:
        r, c = self.data.shape
        if rows > r or cols > c:
            grown = np.full((max(rows, 2 * r, 64), max(cols, c + 32)), np.nan)
            grown[:r, :c] = self.data
            self.data = grown

    def put(self, stamp: pd.Timestamp, values: pd.Series) -> None:
        stamp = not_nat(pd.Timestamp(stamp))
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

    def frame(self) -> pd.DataFrame:
        if self._frame is None:
            names = list(self.columns)
            grid = (
                pd.date_range(self.first, periods=self.rows, freq="h", tz="UTC")
                if self.rows
                else pd.DatetimeIndex([], tz="UTC")
            )
            self._frame = pd.DataFrame(
                self.data[: self.rows, : len(names)].copy(),
                index=grid,
                columns=pd.Index(names, dtype=object),
            )
        return self._frame


@dataclass
class StampDecision:
    stamp: pd.Timestamp  # finalized origin
    rows: pd.DataFrame | None  # index symbol; SIGNAL_COLUMNS, for symbols with a persistent rank
    weights: pd.Series  # symbol -> non-zero blended weight
    reason: str


def _empty_rows() -> pd.DataFrame:
    return pd.DataFrame(
        columns=SIGNAL_COLUMNS, index=pd.Index([], dtype=object, name="symbol"), dtype=float
    )


def _at(targets: TargetWeights, stamp: pd.Timestamp) -> pd.Series:
    if not len(targets.weights):
        return pd.Series(dtype=float)
    return targets.weights.xs(stamp, level="timestamp")


class SignalEngine:
    def __init__(self, anchor: pd.Timestamp, start: pd.Timestamp) -> None:
        self.anchor = not_nat(pd.Timestamp(anchor))
        self.start = not_nat(pd.Timestamp(start))
        self.scores = HourTable()
        self.anchors = HourTable()

    def add_scores(self, stamp: pd.Timestamp, frame: pd.DataFrame) -> None:
        """Record ready model scores and weekly momentum ranks for one hour."""
        stamp = not_nat(pd.Timestamp(stamp))
        if stamp < self.anchor:
            raise ValueError(f"Scores at {stamp} precede the session anchor {self.anchor}")
        if not len(frame):
            return
        symbols = frame.symbol.to_numpy()
        self.scores.put(stamp, pd.Series(frame[SCORE].to_numpy(dtype=float), index=symbols))
        self.anchors.put(
            stamp, pd.Series(frame.return_168h_rank.to_numpy(dtype=float), index=symbols)
        )

    def scored(self, stamp: pd.Timestamp) -> bool:
        table = self.scores.frame()
        return stamp in table.index and bool(table.loc[stamp].notna().any())

    def decide(self, origin: pd.Timestamp, closes: pd.DataFrame) -> StampDecision:
        """Finalize origin `origin` at `origin + 2h` given perp closes at `origin` and `origin + 1h`."""
        origin = not_nat(pd.Timestamp(origin))
        if not self.scored(origin):
            return StampDecision(origin, _empty_rows(), pd.Series(dtype=float), "NO_SCORES")
        scores = self.scores.frame()
        schedule = HourlySchedule(self.anchor, origin + 3 * HOUR)
        closes = closes.reindex(columns=scores.columns)
        support = prepare_futures(scores, schedule, closes, origin + 2 * HOUR)
        ranks = support.ranks.loc[[origin]]
        finite = ranks.columns[np.isfinite(ranks.loc[origin].to_numpy(dtype=float))]
        if not len(finite):
            return StampDecision(
                origin, _empty_rows(), pd.Series(dtype=float), "PERSISTENCE_WARMUP"
            )
        part = FuturesSupport(
            schedule, ranks, support.strength.loc[[origin]], support.members.loc[[origin]]
        )
        weekly = self.anchors.frame().reindex(index=ranks.index, columns=ranks.columns)
        tcn = tcn_weights(part)
        momentum = momentum_weights(part, weekly)
        blended = blend_weights(tcn, momentum)
        members = part.members.loc[origin]
        selection = size_target(ranks.loc[origin, members])
        rows = pd.DataFrame(
            {
                "persistent_rank": ranks.loc[origin, finite],
                "strength": part.strength.loc[origin, finite],
                "eligible": members.loc[finite].astype(float),
                "selection": selection.reindex(finite),
                "tcn_weight": _at(tcn, origin).reindex(finite),
                "momentum_weight": _at(momentum, origin).reindex(finite),
                "weight": _at(blended, origin).reindex(finite),
            }
        ).rename_axis("symbol")
        weights = _at(blended, origin)
        return StampDecision(origin, rows, weights, "OK" if len(weights) else "NO_ELIGIBLE_BOOK")


class PortfolioEngine:
    """Stores finalized blended signal targets and computes the 12-tranche desired book per bar."""

    def __init__(self, anchor: pd.Timestamp) -> None:
        self.anchor = not_nat(pd.Timestamp(anchor))
        self.signals = {}  # origin -> Series of non-zero blended weights
        self.columns = []
        self._targets = None

    def add(self, origin: pd.Timestamp, weights: pd.Series) -> None:
        origin = not_nat(pd.Timestamp(origin))
        if origin < self.anchor:
            raise ValueError(f"Target origin {origin} precedes the session anchor {self.anchor}")
        weights = weights[weights != 0]
        if len(weights):
            self.signals[origin] = weights.astype(float)
            self.columns = sorted(set(self.columns) | set(weights.index))
            self._targets = None

    def targets(self) -> pd.Series:
        if self._targets is None:
            parts = [
                pd.Series(
                    w.to_numpy(),
                    index=pd.MultiIndex.from_product([[t], w.index], names=TARGET_INDEX),
                )
                for t, w in sorted(self.signals.items())
            ]
            self._targets = (
                pd.concat(parts)
                if parts
                else pd.Series(
                    dtype=float,
                    index=pd.MultiIndex.from_arrays(
                        [pd.DatetimeIndex([], tz="UTC"), pd.Index([], dtype=object)],
                        names=TARGET_INDEX,
                    ),
                )
            )
        return self._targets

    def target_row(self, row: pd.Timestamp) -> pd.Series:
        """Desired weights for book row `row` (mean of finalized origins `row - 13h .. row - 2h`)."""
        row = not_nat(pd.Timestamp(row))
        if row < self.anchor:
            return pd.Series(dtype=float)
        weights = self.targets()
        known = weights[weights.index.get_level_values("timestamp") <= row - 2 * HOUR]
        targets = TargetWeights(HourlySchedule(self.anchor, row + 2 * HOUR), "tcn+momentum", known)
        desired = desired_book(targets, row + HOUR, last_only=True)
        return desired.loc[row] if len(desired.columns) else pd.Series(dtype=float)
