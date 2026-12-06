"""Fixed-ratio blending of two frozen desired books, and the paired statistics it needs.

Nothing here fits or selects. The blend is one line of arithmetic; the rest of the module
exists so that the comparison against a de-risked control can be made on the same resampled
blocks rather than on two independently drawn ones, which is the only way a difference in
Sharpe can be given an interval at all.

The block scheme deliberately mirrors research.xsec.metrics.block_bootstrap_ic: the same
block length, the same number of blocks, the same uniform draw of start positions. Only the
statistic computed on each resample differs, so a reader can compare the two intervals
without wondering whether the resampling changed underneath them.
"""

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365
RATIO = 0.5


def blend_signal_weights(x7, b3, ratio=RATIO):
    """0.5 * w_X7 + 0.5 * w_B3 on the union of (timestamp, symbol), missing legs as zero.

    No renormalisation. Where the two books disagree about a name their exposures net, and
    the lost gross stays lost -- recovering it would be a second sizing rule.
    """
    left = x7[["timestamp", "symbol", "weight"]].rename(columns={"weight": "w_x7"})
    right = b3[["timestamp", "symbol", "weight"]].rename(columns={"weight": "w_b3"})
    merged = left.merge(right, on=["timestamp", "symbol"], how="outer")
    merged["w_x7"] = merged.w_x7.fillna(0.0)
    merged["w_b3"] = merged.w_b3.fillna(0.0)
    merged["weight"] = ratio * merged.w_x7 + (1.0 - ratio) * merged.w_b3
    return merged.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def agreement(frame):
    """How often the two books want the same name, and in which direction."""
    x7, b3 = frame.w_x7.to_numpy(), frame.w_b3.to_numpy()
    both = (x7 != 0) & (b3 != 0)
    rows = len(frame)
    return dict(
        rows=int(rows),
        fraction_same_sign=float((both & (np.sign(x7) == np.sign(b3))).sum() / rows),
        fraction_opposite_sign=float((both & (np.sign(x7) != np.sign(b3))).sum() / rows),
        fraction_only_x7=float((((x7 != 0) & (b3 == 0))).sum() / rows),
        fraction_only_b3=float((((b3 != 0) & (x7 == 0))).sum() / rows),
        fraction_held_by_both=float(both.sum() / rows),
        pooled_weight_correlation=float(np.corrcoef(x7, b3)[0, 1]),
    )


def overlap_per_timestamp(frame):
    """Name overlap between the two books, one row per signal timestamp."""
    work = pd.DataFrame(
        dict(
            timestamp=frame.timestamp,
            in_x7=(frame.w_x7 != 0).astype(int),
            in_b3=(frame.w_b3 != 0).astype(int),
            shared=((frame.w_x7 != 0) & (frame.w_b3 != 0)).astype(int),
            agreeing=(
                (frame.w_x7 != 0) & (frame.w_b3 != 0)
                & (np.sign(frame.w_x7) == np.sign(frame.w_b3))
            ).astype(int),
            blended=frame.weight.abs(),
            separate=0.5 * frame.w_x7.abs() + 0.5 * frame.w_b3.abs(),
        )
    )
    out = work.groupby("timestamp", sort=True).sum().reset_index()
    out = out.rename(columns={"in_x7": "x7_names", "in_b3": "b3_names",
                              "shared": "shared_names", "agreeing": "agreeing_names",
                              "blended": "blended_gross", "separate": "separate_gross"})
    union = out.x7_names + out.b3_names - out.shared_names
    out["jaccard"] = out.shared_names / union.where(union > 0)
    out["share_of_x7_names_shared"] = out.shared_names / out.x7_names.where(out.x7_names > 0)
    out["gross_retained"] = out.blended_gross / out.separate_gross.where(out.separate_gross > 0)
    return out


def cross_sectional_correlation(frame):
    """Within-hour correlation of the two weight vectors, summarised across timestamps."""
    work = pd.DataFrame(
        dict(timestamp=frame.timestamp, x=frame.w_x7.astype(float), y=frame.w_b3.astype(float))
    )
    work["xy"], work["xx"], work["yy"] = work.x * work.y, work.x**2, work.y**2
    grouped = work.groupby("timestamp", sort=True)
    count = grouped.x.size()
    mean_x, mean_y = grouped.x.mean(), grouped.y.mean()
    covariance = grouped.xy.mean() - mean_x * mean_y
    spread_x = np.sqrt(grouped.xx.mean() - mean_x**2)
    spread_y = np.sqrt(grouped.yy.mean() - mean_y**2)
    usable = (count >= 3) & (spread_x > 0) & (spread_y > 0)
    series = (covariance / (spread_x * spread_y))[usable].clip(-1.0, 1.0)
    return dict(
        timestamps=int(len(series)),
        median=float(series.median()) if len(series) else np.nan,
        mean=float(series.mean()) if len(series) else np.nan,
        p10=float(np.percentile(series, 10)) if len(series) else np.nan,
        p90=float(np.percentile(series, 90)) if len(series) else np.nan,
    )


def sharpe(values, hours_per_year=HOURS_PER_YEAR):
    values = np.asarray(values, dtype=float)
    deviation = values.std(ddof=1)
    if not np.isfinite(deviation) or deviation <= 0:
        return np.nan
    return float(values.mean() / deviation * np.sqrt(hours_per_year))


def _block_starts(length, block, resamples, seed):
    """The frozen block scheme: uniform starts, ceil(n / block) blocks per resample."""
    block = int(min(block, length))
    count = int(np.ceil(length / block))
    rng = np.random.default_rng(seed)
    return rng.integers(0, length - block + 1, size=(resamples, count)), block, count


def _moments(values, starts, block):
    """Sum and sum of squares of each resample, from prefix sums rather than by gathering."""
    total = np.r_[0.0, np.cumsum(values)]
    square = np.r_[0.0, np.cumsum(values**2)]
    return (total[starts + block] - total[starts]).sum(axis=1), (
        square[starts + block] - square[starts]
    ).sum(axis=1)


def paired_block_bootstrap_sharpe(left, right, block, resamples=1000, seed=0,
                                  hours_per_year=HOURS_PER_YEAR):
    """Interval for Sharpe(left) - Sharpe(right) over shared calendar blocks.

    Both series are resampled on exactly the same blocks, so the interval describes the
    difference between two books holding the same hours rather than the difference between
    two independent draws from the same period.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if len(left) != len(right):
        raise ValueError("Paired bootstrap needs two series of the same length")
    if len(left) < 2:
        return dict(observed=np.nan, mean=np.nan, lower=np.nan, upper=np.nan,
                    block=block, resamples=0)
    starts, block, count = _block_starts(len(left), block, resamples, seed)
    size = count * block
    draws = []
    for values in (left, right):
        total, square = _moments(values, starts, block)
        mean = total / size
        variance = (square - size * mean**2) / (size - 1)
        deviation = np.sqrt(np.where(variance > 0, variance, np.nan))
        draws.append(mean / deviation * np.sqrt(hours_per_year))
    difference = draws[0] - draws[1]
    usable = difference[np.isfinite(difference)]
    lower, upper = np.quantile(usable, [0.025, 0.975])
    return dict(
        observed=float(sharpe(left, hours_per_year) - sharpe(right, hours_per_year)),
        mean=float(usable.mean()),
        lower=float(lower),
        upper=float(upper),
        block=int(block),
        blocks_per_resample=int(count),
        resamples=int(len(usable)),
        interpretation=(
            "Paired calendar-block interval for a difference in Sharpe, not a selection CI"
        ),
    )
