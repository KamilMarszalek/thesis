"""Cross-sectional information metrics for XSEC.

The unit of evidence is the timestamp, never the asset row. Assets inside one timestamp
share a market shock, so pooling rows would count one common move as many independent
observations and inflate every standard error. Overlapping horizons are handled by
splitting the clock into disjoint phases rather than by pretending hourly ICs are
independent.
"""

import numpy as np
import pandas as pd

MIN_ASSETS = 5


def spearman_ic(frame, prediction, target, by="date", min_assets=MIN_ASSETS):
    """Rank correlation between prediction and realised relative return, per timestamp.

    Timestamps with fewer than min_assets usable rows yield no IC at all rather than a
    noisy one: a two-asset cross-section can only ever return +1 or -1.
    """
    usable = frame[np.isfinite(frame[prediction]) & np.isfinite(frame[target])]
    out = {}
    for stamp, part in usable.groupby(by, sort=True):
        if len(part) < min_assets:
            continue
        left, right = part[prediction].rank(), part[target].rank()
        if left.std() == 0 or right.std() == 0:
            continue
        out[stamp] = float(np.corrcoef(left, right)[0, 1])
    return pd.Series(out, name="ic").sort_index()


def coverage(frame, by="date"):
    return frame.groupby(by, sort=True).size().rename("assets")


def ic_summary(ic, label=""):
    """Aggregation over timestamps. ICIR is the per-timestamp ratio, not annualised."""
    ic = ic.dropna()
    deviation = float(ic.std(ddof=1)) if len(ic) > 1 else np.nan
    return dict(
        label=label,
        timestamps=int(len(ic)),
        mean_ic=float(ic.mean()) if len(ic) else np.nan,
        median_ic=float(ic.median()) if len(ic) else np.nan,
        std_ic=deviation,
        fraction_positive=float((ic > 0).mean()) if len(ic) else np.nan,
        icir=float(ic.mean() / deviation) if deviation and np.isfinite(deviation) else np.nan,
    )


def phases(ic, horizon_hours):
    """Split an hourly IC series into horizon_hours disjoint, non-overlapping series.

    With a 12 hour horizon, consecutive hourly ICs share 11 of 12 hours of outcome; each
    phase keeps one timestamp per horizon so the members of a phase do not overlap.
    """
    if horizon_hours < 1:
        raise ValueError("Horizon must be at least one hour")
    offsets = (
        (ic.index - ic.index.min()) // pd.Timedelta(hours=1)
        if isinstance(ic.index, pd.DatetimeIndex)
        else pd.Index(np.arange(len(ic)))
    )
    return [ic[np.asarray(offsets) % horizon_hours == phase] for phase in range(horizon_hours)]


def phase_summary(ic, horizon_hours, label=""):
    """Median across phases of each per-phase statistic -- the de-overlapped view."""
    parts = [ic_summary(part) for part in phases(ic, horizon_hours) if len(part) > 1]
    if not parts:
        return dict(label=label, phases=0)
    frame = pd.DataFrame(parts)
    return dict(
        label=label,
        phases=len(frame),
        median_mean_ic=float(frame.mean_ic.median()),
        worst_mean_ic=float(frame.mean_ic.min()),
        median_fraction_positive=float(frame.fraction_positive.median()),
        median_icir=float(frame.icir.median()),
        phases_with_positive_mean=int((frame.mean_ic > 0).sum()),
    )


def block_bootstrap_ic(ic, block, resamples=1000, seed=0):
    """Confidence interval for the mean IC over contiguous blocks of timestamps.

    Blocks keep the serial dependence that overlapping horizons and slow regimes induce.
    This is a forecast-error robustness interval, not a selection or generalisation CI.
    """
    values = ic.dropna().to_numpy()
    if len(values) < 2:
        return dict(mean=np.nan, lower=np.nan, upper=np.nan, block=block, resamples=0)
    block = int(min(block, len(values)))
    sums = np.r_[0, np.cumsum(values)]
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, len(values) - block + 1, size=(resamples, int(np.ceil(len(values) / block)))
    )
    draws = (sums[starts + block] - sums[starts]).sum(axis=1) / (starts.shape[1] * block)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return dict(
        mean=float(values.mean()),
        lower=float(lower),
        upper=float(upper),
        block=block,
        resamples=resamples,
        interpretation="Forecast-error robustness interval, not a selection CI",
    )
