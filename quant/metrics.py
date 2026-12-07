"""Fixed-capital additive portfolio accounting and performance metrics.

Conventions:
  - Daily sleeve A return = sum of hourly `net_return` per UTC day.
  - Daily product return  = w_a * sleeve_a + w_b * sleeve_b.
  - Cumulative return     = running sum of daily returns (no compounding).
  - Equity (USDT)         = initial_capital * (1 + cumulative).
  - Drawdown              = cumulative - running peak (peak starts at 0).
  - Annualized ratios (`sharpe`, `sortino`, `volatility_annual`) return `None` until at least
    `min_days` closed days are observed.
"""

import math
from typing import Any

import numpy as np
import pandas as pd

MIN_DAYS_FOR_RATIOS = 30
DAYS_PER_YEAR = 365


def hourly_to_daily(hourly_returns: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Sum hourly returns per UTC day and align onto `days` (filling missing days with 0.0)."""
    if len(hourly_returns) == 0:
        return pd.Series(0.0, index=days)
    return hourly_returns.resample("D").sum().reindex(days, fill_value=0.0)


def product_daily(sleeve_a: pd.Series, sleeve_b: pd.Series, w_a: float, w_b: float) -> pd.Series:
    """Combine two aligned daily sleeve return series with weights `(w_a, w_b)`."""
    return w_a * sleeve_a + w_b * sleeve_b


def equity_path(daily_returns: pd.Series) -> pd.DataFrame:
    """Compute additive cumulative return, running peak, and drawdown from daily returns."""
    cumulative = daily_returns.cumsum()
    peak = np.maximum.accumulate(np.r_[0.0, cumulative.to_numpy()])[1:]
    drawdown = cumulative.to_numpy() - peak
    return pd.DataFrame(
        {
            "product": daily_returns,
            "cumulative": cumulative,
            "peak": peak,
            "drawdown": drawdown,
        },
        index=daily_returns.index,
    )


def is_halted(drawdown: pd.Series | np.ndarray, halt_level: float) -> bool:
    """Return True when minimum drawdown breached `halt_level`."""
    return bool(len(drawdown) and float(np.min(drawdown)) < halt_level)


def _finite(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def summary_metrics(
    daily_returns: pd.Series | list[float],
    initial_capital: float,
    *,
    min_days: int = MIN_DAYS_FOR_RATIOS,
) -> dict[str, Any]:
    """Compute summary performance and risk statistics on a daily additive return series."""
    series = pd.Series(daily_returns, dtype=float).dropna()
    n = len(series)
    out: dict[str, Any] = {"days": n, "min_days_for_ratios": min_days}
    if n == 0:
        out.update(
            cumulative_return=None,
            equity=float(initial_capital),
            pnl=0.0,
            max_drawdown=None,
            current_drawdown=None,
            sharpe=None,
            sortino=None,
            volatility_annual=None,
            mean_daily=None,
            hit_rate=None,
            best_day=None,
            worst_day=None,
        )
        return out

    curve = equity_path(series)
    cumulative = float(curve.cumulative.iloc[-1])
    std = float(series.std(ddof=1)) if n > 1 else float("nan")
    downside = float(np.sqrt(np.mean(np.minimum(series, 0.0) ** 2)))
    enough = n >= min_days
    out.update(
        cumulative_return=cumulative,
        equity=float(initial_capital) * (1.0 + cumulative),
        pnl=float(initial_capital) * cumulative,
        max_drawdown=float(curve.drawdown.min()),
        current_drawdown=float(curve.drawdown.iloc[-1]),
        mean_daily=float(series.mean()),
        volatility_annual=_finite(std * math.sqrt(DAYS_PER_YEAR)) if enough else None,
        sharpe=_finite(series.mean() / std * math.sqrt(DAYS_PER_YEAR))
        if enough and std > 0
        else None,
        sortino=_finite(series.mean() * math.sqrt(DAYS_PER_YEAR) / downside)
        if enough and downside > 0
        else None,
        hit_rate=float((series > 0).mean()),
        best_day=float(series.max()),
        worst_day=float(series.min()),
    )
    return out
