"""The one transformation XSEC-6 adds: a training target measured in return, not in rank.

The frozen programme trained on a percentile rank, which gives a model the same credit for
separating +0.31 from +0.30 as for separating +8 from -6. XSEC-6 trains on the raw 72 hour
log return with its own timestamp's cross-sectional median removed, so the loss is paid in
units of relative return and an error on a large dispersion costs more than an error on a
small one.

Two design points are load-bearing and both are here rather than in a script, so a reader can
see them in one place.

Subtracting the same median from every asset in a timestamp cannot change the cross-sectional
ordering, so XSEC-6 has exactly the same ideal ranking as the frozen rank target. Only the
weight the loss puts on each mistake differs. That is what makes the comparison clean.

The scale is deliberately left alone. Dividing by a cross-sectional standard deviation would
declare an hour with a 50 bps spread and an hour with a 1000 bps spread equally important,
and the whole point is that they are not. Heavy tails are handled instead by winsorizing the
training labels at the 1st and 99th percentile -- bounds computed on the training partition
only, because a bound that has seen the validation labels is a bound that leaked.
"""

import numpy as np
import pandas as pd

LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 99.0
RAW_TARGET = "magnitude_raw"
TRAIN_TARGET = "magnitude_train"
PREDICTION = "magnitude"


def relative_magnitude(frame, column):
    """Raw 72 hour log return minus its own timestamp's cross-sectional median.

    Computed in float64 even though the stored panel is float32. The defining property of
    this target is that the cross-sectional median is removed exactly, and in float32 that
    holds only to about 1e-8; in float64 the residual median is exactly zero, which is what
    lets verification reproduce a label by hand rather than to a tolerance.
    """
    values = frame[column].astype("float64")
    median = values.groupby(level=0, sort=False).transform("median")
    return values - median


def winsor_bounds(labels, lower=LOWER_PERCENTILE, upper=UPPER_PERCENTILE):
    """The only robust transform in this phase, and it may only ever see training labels."""
    values = np.asarray(labels, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite training labels to bound")
    return float(np.percentile(values, lower)), float(np.percentile(values, upper))


def apply_winsor(labels, bounds):
    return np.clip(np.asarray(labels, dtype=float), bounds[0], bounds[1])


def clipped_share(labels, bounds):
    values = np.asarray(labels, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return float("nan")
    hit = (values[finite] < bounds[0]) | (values[finite] > bounds[1])
    return float(hit.mean())


def execution_relative(frame, column):
    """The evaluation-side analogue: execution-aligned return minus its timestamp's median."""
    median = frame.groupby("timestamp", sort=False)[column].transform("median")
    return frame[column] - median


def quintile_profile(frame, score, outcome, buckets=5, min_assets=20):
    """Mean future relative return by predicted-score quintile. Descriptive, never a gate."""
    rows = []
    for stamp, part in frame.groupby("timestamp", sort=True):
        usable = part[np.isfinite(part[score]) & np.isfinite(part[outcome])]
        if len(usable) < min_assets:
            continue
        edges = pd.qcut(usable[score].rank(method="first"), buckets, labels=False)
        for bucket in range(buckets):
            chosen = usable[edges == bucket]
            if len(chosen):
                rows.append(dict(timestamp=stamp, bucket=bucket + 1,
                                 mean_outcome=float(chosen[outcome].mean())))
    if not rows:
        return pd.DataFrame(columns=["bucket", "mean_outcome", "timestamps"])
    frame = pd.DataFrame(rows)
    return (
        frame.groupby("bucket")
        .agg(mean_outcome=("mean_outcome", "mean"), timestamps=("mean_outcome", "size"))
        .reset_index()
    )
