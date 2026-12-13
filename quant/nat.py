"""Narrow pandas scalars that may be `NaT` to their concrete type.

pandas types the `pd.Timestamp(...)` and `pd.Timedelta(...)` constructors as returning
`Timestamp | NaTType` and `Timedelta | NaTType`, because a missing input yields `NaT`. Every value
derived from them inherits the union. `not_nat` turns an unexpected `NaT` into an explicit error
and gives the result its precise type.
"""

import pandas as pd
from pandas.api.typing import NaTType


def not_nat[T: (pd.Timestamp, pd.Timedelta)](value: T | NaTType) -> T:
    """Return `value` unchanged, raising `ValueError` if it is `NaT`."""
    if isinstance(value, NaTType):
        raise ValueError("Expected a timestamp or timedelta, got NaT")
    return value
