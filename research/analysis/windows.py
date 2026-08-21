"""Chronological train/val/test windows for walk-forward evaluation.

Frozen by decisions.md, section "Faza 3 - metodyka ewaluacji": rolling windows with a fixed
training span, non-overlapping test spans, and a window rejected outright when the data does
not cover its full training range. Dates only - nothing here reads prices.
"""

from dataclasses import dataclass

import pandas as pd

from research.scripts.constants import HORIZON

EMBARGO_BARS = HORIZON

TRAIN_MONTHS = 36
VAL_MONTHS = 6
TEST_MONTHS = 6
STEP_MONTHS = 6


@dataclass(frozen=True)
class Window:
    index: int
    window_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_windows(
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
    train_months: int = TRAIN_MONTHS,
    val_months: int = VAL_MONTHS,
    test_months: int = TEST_MONTHS,
    step_months: int = STEP_MONTHS,
) -> list[Window]:
    windows: list[Window] = []
    test_start = _first_grid_boundary(data_start, step_months)

    while test_start < data_end:
        val_start = test_start - pd.DateOffset(months=val_months)
        train_start = val_start - pd.DateOffset(months=train_months)
        # The whole training span has to exist. Stretching a window to fit the data would make
        # it incomparable with the others, which is the one thing rolling windows are for.
        if train_start >= data_start:
            windows.append(
                Window(
                    index=len(windows) + 1,
                    window_id=f"w{len(windows) + 1}_{_half_year_label(test_start)}",
                    train_start=train_start,
                    train_end=val_start,
                    val_start=val_start,
                    val_end=test_start,
                    test_start=test_start,
                    test_end=test_start + pd.DateOffset(months=test_months),
                )
            )
        test_start += pd.DateOffset(months=step_months)

    return windows


def apply_embargo(df: pd.DataFrame, embargo_bars: int) -> pd.DataFrame:
    """Drop the trailing bars whose labels reach into the next split.

    A label at bar t reads close[t + HORIZON], so the last HORIZON rows of a split peek past
    its own boundary.
    """
    if embargo_bars < 0:
        raise ValueError(f"embargo must not be negative, got {embargo_bars}")
    if embargo_bars == 0:
        # df.iloc[:-0] is an empty frame, not an untouched one.
        return df
    if embargo_bars >= len(df):
        raise ValueError(
            f"embargo of {embargo_bars} bars would consume the whole {len(df)}-row split"
        )
    return df.iloc[:-embargo_bars]


def require_enough_bars(window: Window, index: pd.DatetimeIndex, seq_length: int) -> None:
    """Fail loudly when a window cannot carry one full sequence plus one priceable return."""
    spans = {
        "train": (window.train_start, window.train_end, seq_length + 1),
        "val": (window.val_start, window.val_end, seq_length + 1),
        # The executor needs a full window to signal on, then two bars to price a return.
        "test": (window.test_start, window.test_end, seq_length + 2),
    }
    for name, (start, end, minimum) in spans.items():
        n_bars = int(((index >= start) & (index < end)).sum())
        if n_bars < minimum:
            raise ValueError(
                f"{window.window_id}: {name} span holds {n_bars} bars, needs at least {minimum}"
            )


def _first_grid_boundary(data_start: pd.Timestamp, step_months: int) -> pd.Timestamp:
    month = ((data_start.month - 1) // step_months) * step_months + 1
    candidate = pd.Timestamp(year=data_start.year, month=month, day=1, tz=data_start.tz)
    while candidate < data_start:
        candidate += pd.DateOffset(months=step_months)
    return candidate


def _half_year_label(timestamp: pd.Timestamp) -> str:
    return f"{timestamp.year}H{1 if timestamp.month <= 6 else 2}"
