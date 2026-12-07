"""The strategy computed in one batch over a whole session, by crypto_quant alone.

This is the reference the application's hour-by-hour engines are held to. Given every score of a
session (from the warm-up anchor), the perpetual closes and the funding observations, it runs the
library's own batch path: `prepare_futures` over the whole fold, XSEC and B3 weights, the 50/50
blend, `desired_futures`, the C13 replay `book_replay.replay` (with its tape and target digests)
and `ObservedFunding` over the whole grid. Nothing here comes from the application.

Session conventions are the application's: origins before the session start are warm-up only, the
book starts flat at the session start with no marks, and every symbol trades on one source.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_quant.accounting.funding.observed import COMPLETE, ObservedFunding
from crypto_quant.execution import book_replay
from crypto_quant.portfolio.sleeves.b3_signals import weights_from_anchors
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256
from crypto_quant.portfolio.sleeves.xsec_weights import (
    TargetWeights,
    blend_targets,
    desired_futures,
    prepare_futures,
    weights_from_support,
)

HOUR = pd.Timedelta(hours=1)
WARMUP = 73 * HOUR
SOURCE = "binance-usdm-perpetual-1h"
EPSILON = 1e-12


@dataclass
class BatchResult:
    blended: pd.DataFrame  # timestamp, symbol, w_x7, w_b3, weight (non-zero blended rows)
    desired: pd.DataFrame  # book rows x symbols
    ledger: pd.DataFrame  # index timestamp; the application's ledger columns
    replay: book_replay.BookReplay


def _wide(scored, column):
    frame = scored.reset_index().pivot(index="timestamp", columns="symbol", values=column)
    frame.columns = pd.Index([str(c) for c in frame.columns], dtype=object)
    return frame.rename_axis(index=None, columns=None)


def _weights(target, stamps):
    weights = target.weights
    keep = weights.index.get_level_values("timestamp").isin(stamps)
    return weights[keep]


def run(scored, prices, observations, start, end):
    """scored: index timestamp, columns symbol, score, return_168h_rank (from start - 73 h).

    prices: closes of candles [start - 73 h, end) by symbol, NaN where unobservable.
    observations: symbol -> funding observations, as `ObservedFunding` takes them.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    anchor = start - WARMUP
    scored = scored[(scored.index >= anchor) & (scored.index < end)]
    fold = FoldSchedule(0, anchor, end)
    scores = _wide(scored, "score").reindex(fold.grid)
    anchors = _wide(scored, "return_168h_rank").reindex(fold.grid)
    closes = prices.reindex(index=fold.grid, columns=scores.columns)
    archive = dict.fromkeys(scores.columns, anchor)
    support = prepare_futures(scores, fold, closes, archive, end)
    xsec = weights_from_support(support)
    b3 = weights_from_anchors(support, anchors)
    blended = blend_targets(xsec, b3)

    origins = fold.grid[fold.grid >= start]
    session = _weights(blended, origins)
    frame = session.rename("weight").reset_index()
    for name, part in (("w_x7", xsec), ("w_b3", b3)):
        frame = frame.merge(_weights(part, origins).rename(name).reset_index(), on=["timestamp", "symbol"], how="left")
    blended_rows = frame[["timestamp", "symbol", "w_x7", "w_b3", "weight"]].fillna({"w_x7": 0.0, "w_b3": 0.0})

    applied = TargetWeights(fold, "XSEC+B3", session, None)
    desired = desired_futures(applied, end)
    book = FoldSchedule(0, start, end)
    symbols = sorted(set(desired.columns) | set(prices.columns))
    desired = desired.reindex(index=book.grid, columns=symbols, fill_value=0.0)
    replay = _replay(book, desired, prices.reindex(index=book.grid, columns=symbols))
    ledger = _ledger(replay, desired, observations)
    return BatchResult(blended_rows.sort_values(["timestamp", "symbol"], ignore_index=True), desired, ledger, replay)


def _replay(schedule, desired, prices):
    sources = dict.fromkeys(desired.columns, SOURCE)
    rows = [
        book_replay.DesiredRow(0, stamp, symbol, SOURCE, CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256, stamp,
                               stamp + HOUR, float(weight), "XSEC+B3")
        for stamp, weights in zip(schedule.grid, desired.to_numpy(), strict=True)
        for symbol, weight in zip(desired.columns, weights, strict=True)
    ]
    close = book_replay._ARCHIVED_CLOSE_OFFSET
    tape = []
    for stamp, values in zip(schedule.grid, prices.to_numpy(dtype=float), strict=True):
        for symbol, price in zip(prices.columns, values, strict=True):
            valid = bool(np.isfinite(price) and price > 0)
            tape.append(book_replay.MarketRow(0, stamp, symbol, SOURCE, float(price) if valid else None, valid,
                                              stamp + close, book_replay.SourceAvailability.VERIFIED))
    return book_replay.replay(
        schedule, rows, tape, sources=sources,
        expected_tape_sha256=book_replay.market_tape_sha256(tape),
        expected_desired_sha256=book_replay.desired_stream_sha256(rows),
    )


def _ledger(replay, desired, observations):
    symbols = list(replay.symbols)
    grid = pd.DatetimeIndex([step.timestamp for step in replay.steps]).as_unit("ns")
    carried = np.array([[p.carried_notional for p in step.positions] for step in replay.steps])
    events = ObservedFunding(observations)
    funding = events.funding(carried, grid, symbols)
    known = events.coverage(symbols, grid) == COMPLETE
    rows = []
    for i, step in enumerate(replay.steps):
        valid = np.array([p.price_valid for p in step.positions])
        target = np.array([p.desired_weight for p in step.positions])
        trade = np.array([p.discretionary_trade for p in step.positions])
        post = np.array([p.post_notional for p in step.positions])
        complete = not bool(((~known[i]) & (np.abs(carried[i]) > EPSILON)).any())
        net_return = step.price_pnl + funding[i].sum() + step.cost
        rows.append(dict(
            timestamp=step.timestamp, price=step.price_pnl, funding=funding[i].sum(), cost=step.cost,
            traded=step.turnover, forced_traded=step.forced_turnover, forced_exits=step.forced_exits,
            alpha=step.alpha, pre_gross=step.pre_gross, desired_turnover=step.desired_turnover, gross=step.gross,
            net=step.net, longs=step.longs, shorts=step.shorts, largest=step.largest,
            tracking_error=step.tracking_error, stale_gross=float(np.abs(post[~valid]).sum()),
            filled_orders=int((np.abs(trade) > EPSILON).sum()),
            blocked_orders=int(((~valid) & (np.abs(target) > EPSILON)).sum()),
            funding_unknown_gross=np.where(known[i], 0.0, np.abs(carried[i])).sum(), funding_complete=complete,
            net_return=net_return, net_return_complete=net_return if complete else np.nan, cash=step.cash_proxy,
        ))
    return pd.DataFrame(rows).set_index("timestamp")
