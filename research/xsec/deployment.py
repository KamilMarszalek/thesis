"""Deployment-side eligibility and timing for the one final candidate.

Two things live here that the historical programme conflated, and XSEC-8A is why. A row is
eligible for *training* when its features exist and its label is complete. A row is eligible
for *scoring* when its features exist -- full stop. The frozen research path used one
function for both, so a hour could only be scored if its future had already resolved, which
is harmless when you are measuring history and fatal when you are trading forward.

Nothing here fits, selects or tunes anything, and nothing here reads a future bar. The
training cutoff is derived from the frozen horizon constants rather than written down, so a
change to the horizon would move the cutoff instead of silently invalidating it.
"""

import numpy as np
import pandas as pd

from research.xsec import slow

HOLDOUT_START = pd.Timestamp("2026-01-01 00:00", tz="UTC")
HOLDOUT_END = pd.Timestamp("2026-08-31 23:00", tz="UTC")
SIGNAL_TARGET = "forward_72h"
EXECUTION_TARGET = "execution_72h"


def ranked_features():
    """The thirteen frozen features, in their frozen order, with the frozen list hash."""
    features, digest, normalisation = slow.frozen_features()
    return [slow.ranked(name) for name in features], features, digest, normalisation


def training_cutoff(holdout_start=HOLDOUT_START):
    """The last signal timestamp whose complete label uses no bar from the holdout.

    A row stamped t is labelled by a close at t + EXIT_OFFSET_HOURS: the execution-aligned
    outcome exits then. The last hour strictly before the holdout is holdout_start - 1h, so
    the last trainable signal sits EXIT_OFFSET_HOURS before that.
    """
    last_usable_bar = holdout_start - pd.Timedelta(hours=1)
    last_signal = last_usable_bar - pd.Timedelta(hours=slow.EXIT_OFFSET_HOURS)
    return dict(
        holdout_start=str(holdout_start),
        last_bar_strictly_before_the_holdout=str(last_usable_bar),
        last_signal_timestamp=str(last_signal),
        last_signal_timestamp_value=last_signal,
        last_signal_target_timestamp=str(last_signal + pd.Timedelta(hours=slow.HORIZON_HOURS)),
        last_execution_entry=str(last_signal + pd.Timedelta(hours=slow.ENTRY_OFFSET_HOURS)),
        last_execution_exit=str(last_signal + pd.Timedelta(hours=slow.EXIT_OFFSET_HOURS)),
        horizon_hours=slow.HORIZON_HOURS,
        decision_offset_hours=slow.DECISION_OFFSET_HOURS,
        entry_offset_hours=slow.ENTRY_OFFSET_HOURS,
        exit_offset_hours=slow.EXIT_OFFSET_HOURS,
        derivation=(
            "last trainable signal = (holdout start - 1h) - exit offset, so the label's exit "
            "bar is the last bar that exists outside the holdout"
        ),
    )


def features_present(frame, ranked):
    """Every frozen feature finite on the row. This is the only condition scoring may use."""
    values = frame[ranked].to_numpy(dtype="float64")
    return np.isfinite(values).all(axis=1)


def score_eligible(frame, ranked, min_cross_section=slow.MIN_CROSS_SECTION):
    """Rows that could be scored live: features present, cross-section large enough.

    The cross-section is counted over score-eligible rows themselves. Counting it from a
    label-derived column would smuggle the future back in through the denominator, which is
    exactly the defect XSEC-8A found.
    """
    usable = frame[features_present(frame, ranked)].copy()
    if usable.empty:
        return usable
    size = usable.groupby(level=0, sort=False).symbol.transform("size")
    return usable[size >= min_cross_section]


def train_eligible(frame, ranked, min_cross_section=slow.MIN_CROSS_SECTION):
    """Rows that may train: score-eligible, plus a complete label.

    The order matters and mirrors the frozen research path: the label filter is applied
    first, then the minimum cross-section is re-imposed on what survives, so a timestamp
    thinned by censoring drops out rather than training on a handful of assets.
    """
    usable = frame[features_present(frame, ranked)].copy()
    labelled = usable[
        np.isfinite(usable[SIGNAL_TARGET]) & np.isfinite(usable[EXECUTION_TARGET])
    ].copy()
    if labelled.empty:
        return labelled
    size = labelled.groupby(level=0, sort=False).symbol.transform("size")
    labelled = labelled[size >= min_cross_section].copy()
    labelled["weight"] = 1.0 / labelled.groupby(level=0, sort=False).symbol.transform("size")
    return labelled


def scoring_depends_on_labels(frame, ranked):
    """Structural evidence that scoring does not inherit the training filter.

    Returns the two row counts and the rows scoring keeps that training discards. It touches
    no model and no return; it only demonstrates that the two sets are genuinely different.
    """
    scored = score_eligible(frame, ranked)
    trained = train_eligible(frame, ranked)
    scored_keys = set(map(tuple, scored.reset_index()[["timestamp", "symbol"]].to_numpy()))
    trained_keys = set(map(tuple, trained.reset_index()[["timestamp", "symbol"]].to_numpy()))
    return dict(
        score_eligible_rows=int(len(scored)),
        train_eligible_rows=int(len(trained)),
        scored_but_not_trainable=int(len(scored_keys - trained_keys)),
        trainable_but_not_scored=int(len(trained_keys - scored_keys)),
        training_is_a_subset_of_scoring=bool(trained_keys <= scored_keys),
        share_of_scored_rows_without_a_label=float(
            len(scored_keys - trained_keys) / max(len(scored_keys), 1)
        ),
    )
