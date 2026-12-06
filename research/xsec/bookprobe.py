"""A recording replay of the frozen TrackedBook, used only to observe what it already does.

XSEC-5 needs statistics the frozen book does not return -- how long an actual position lives,
how old the book is on average, how correlated consecutive weight vectors are. Editing
`tracking.py` to record them would change a file whose hash the XSEC-5 contract pins, so the
loop is reproduced here instead and the reproduction is proved rather than asserted: the
caller compares every column of this function's hourly frame against the frozen book's own
output and refuses to use it unless they agree to floating-point tolerance.

The arithmetic below is a transcription of TrackedBook.run. If the two ever diverge the
equivalence check fails loudly, which is the point.
"""

import numpy as np
import pandas as pd

from research.xsec.tracking import COST_ONE_WAY, TrackedBook


def replay(desired, price, funding, budget, cost_one_way=COST_ONE_WAY, capital=1.0):
    """Run the frozen book and return its hourly frame together with the weight path."""
    book = TrackedBook(desired, price, funding, budget, cost_one_way, capital)
    hours, assets = book.price.shape
    quantity = np.zeros(assets)
    last = np.full(assets, np.nan)
    rows, path = [], np.zeros((hours, assets))
    forced_exits = 0
    for step in range(hours):
        current = book.price[step]
        tradable = np.isfinite(current) & (current > 0)
        previous_mark = last.copy()
        last = np.where(tradable, current, last)
        mark = np.where(np.isfinite(last), last, 0.0)

        moved = np.where(np.isfinite(previous_mark), mark - previous_mark, 0.0)
        price_pnl = float(quantity @ moved)

        notional = quantity * mark
        stranded = (~tradable) & (quantity != 0)
        forced_notional = float(np.abs(notional[stranded]).sum())
        if forced_notional > 0:
            forced_exits += int(stranded.sum())
            quantity = np.where(stranded, 0.0, quantity)
            notional = quantity * mark

        pre_gross = float(np.abs(notional).sum()) / capital
        weights = notional / capital
        gap = np.where(tradable, book.desired[step] - weights, 0.0)
        wanted = float(np.abs(gap).sum())
        alpha = 1.0 if wanted <= budget else budget / wanted
        trade = alpha * gap * capital
        traded = float(np.abs(trade).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            quantity = quantity + np.where(
                tradable, trade / np.where(mark > 0, mark, 1.0), 0.0
            )

        notional = quantity * mark
        path[step] = notional / capital
        cost = cost_one_way * (traded + forced_notional) / capital
        funding_pnl = -float((notional * book.funding[step]).sum()) / capital
        rows.append(
            dict(
                timestamp=book.grid[step],
                price=price_pnl / capital,
                funding=funding_pnl,
                cost=-cost,
                traded=(traded + forced_notional) / capital,
                discretionary_traded=traded / capital,
                forced_traded=forced_notional / capital,
                alpha=alpha,
                pre_gross=pre_gross,
                desired_turnover=wanted,
                gross=float(np.abs(notional).sum()) / capital,
                net=float(notional.sum()) / capital,
                longs=int((notional > 0).sum()),
                shorts=int((notional < 0).sum()),
                largest=float(np.abs(notional).max()) / capital,
                tracking_error=float(np.abs(book.desired[step] - notional / capital).sum()),
            )
        )
    frame = pd.DataFrame(rows).set_index("timestamp")
    frame["net_return"] = frame.price + frame.funding + frame.cost
    frame["cash"] = 1.0 - frame.gross
    weights = pd.DataFrame(path, index=book.grid, columns=book.symbols)
    return frame, weights, forced_exits


def equivalent(replayed, frozen, tolerance=1e-12):
    """Every column of the replay must match the frozen book, or the replay is not usable."""
    if list(replayed.columns) != list(frozen.columns) or len(replayed) != len(frozen):
        return False, "shape or columns differ"
    worst, where = 0.0, ""
    for column in frozen.columns:
        gap = float(np.nanmax(np.abs(replayed[column].to_numpy() - frozen[column].to_numpy())))
        if gap > worst:
            worst, where = gap, column
    return worst <= tolerance, f"largest disagreement {worst:.3e} in {where or 'none'}"


def position_statistics(weights, threshold=1e-9):
    """Age, holding duration and weight-vector autocorrelation of the realised book."""
    held = weights.abs() > threshold
    values = held.to_numpy()
    ages = np.zeros_like(values, dtype=float)
    running = np.zeros(values.shape[1])
    for step in range(values.shape[0]):
        running = np.where(values[step], running + 1.0, 0.0)
        ages[step] = running
    live = ages[values]
    spells = []
    for column in range(values.shape[1]):
        series = ages[:, column]
        ends = np.flatnonzero((series[:-1] > 0) & (series[1:] == 0))
        spells.extend(series[ends].tolist())
        if series[-1] > 0:
            spells.append(float(series[-1]))
    current = weights.to_numpy()[1:]
    previous = weights.to_numpy()[:-1]
    mask = (np.abs(current) > threshold) | (np.abs(previous) > threshold)
    autocorrelation = (
        float(np.corrcoef(current[mask], previous[mask])[0, 1]) if mask.sum() > 2 else np.nan
    )
    return dict(
        mean_position_age_hours=float(live.mean()) if live.size else np.nan,
        median_position_age_hours=float(np.median(live)) if live.size else np.nan,
        mean_holding_duration_hours=float(np.mean(spells)) if spells else np.nan,
        median_holding_duration_hours=float(np.median(spells)) if spells else np.nan,
        completed_and_open_spells=int(len(spells)),
        actual_weight_autocorrelation_1h=autocorrelation,
    )
