"""Product and accounting: fixed reference capital, additive returns, risk halt.

Definitions are the research ones (PRODUCT-DESIGN-0 and `evaluate_causal_execution`):

  sleeve A daily return  = sum of hourly `net_return` (observed-settlement subtotal) per UTC day
  product daily return   = w_A * A + w_B * B
  cumulative return      = running sum of daily product returns (no compounding)
  equity (USDT)          = K0 * (1 + cumulative)               fixed reference capital
  drawdown               = cumulative - running peak (peak starts at 0), additive units
  halt                   = max drawdown < halt level (-0.2146): new trading stops (PAUSED)

Metrics that need a minimum history are returned as None (never as 0) until that history exists.
"""

import math

import numpy as np
import pandas as pd

MIN_DAYS_FOR_RATIOS = 30
DAYS_PER_YEAR = 365


def sleeve_a_daily(hourly_net, days):
    """Hourly sleeve-A returns summed per UTC day, reindexed on `days` (0.0 for days without hours)."""
    if len(hourly_net) == 0:
        return pd.Series(0.0, index=days)
    return hourly_net.resample("D").sum().reindex(days, fill_value=0.0)


def product_daily(a, b, w_a, w_b):
    """Daily product return from sleeve A and sleeve B series aligned on the same days."""
    return w_a * a + w_b * b


def path(product):
    cumulative = product.cumsum()
    peak = np.maximum.accumulate(np.r_[0.0, cumulative.to_numpy()])[1:]
    drawdown = cumulative.to_numpy() - peak
    return pd.DataFrame({"product": product, "cumulative": cumulative, "peak": peak, "drawdown": drawdown}, index=product.index)


def halted(drawdown, halt_level):
    return bool(len(drawdown) and float(np.min(drawdown)) < halt_level)


def _finite(x):
    return None if x is None or not math.isfinite(x) else float(x)


def metrics(daily, initial_capital, *, min_days=MIN_DAYS_FOR_RATIOS):
    """Summary metrics of a daily additive return series (fixed capital)."""
    daily = pd.Series(daily, dtype=float).dropna()
    n = len(daily)
    out = {"days": n, "min_days_for_ratios": min_days}
    if n == 0:
        out.update(
            cumulative_return=None, equity=float(initial_capital), pnl=0.0, max_drawdown=None,
            current_drawdown=None, sharpe=None, sortino=None, volatility_annual=None,
            mean_daily=None, hit_rate=None, best_day=None, worst_day=None,
        )
        return out
    p = path(daily)
    cumulative = float(p.cumulative.iloc[-1])
    std = float(daily.std(ddof=1)) if n > 1 else float("nan")
    downside = float(np.sqrt(np.mean(np.minimum(daily, 0.0) ** 2)))
    enough = n >= min_days
    out.update(
        cumulative_return=cumulative,
        equity=float(initial_capital) * (1.0 + cumulative),
        pnl=float(initial_capital) * cumulative,
        max_drawdown=float(p.drawdown.min()),
        current_drawdown=float(p.drawdown.iloc[-1]),
        mean_daily=float(daily.mean()),
        volatility_annual=_finite(std * math.sqrt(DAYS_PER_YEAR)) if enough else None,
        sharpe=_finite(daily.mean() / std * math.sqrt(DAYS_PER_YEAR)) if enough and std > 0 else None,
        sortino=_finite(daily.mean() * math.sqrt(DAYS_PER_YEAR) / downside) if enough and downside > 0 else None,
        hit_rate=float((daily > 0).mean()),
        best_day=float(daily.max()),
        worst_day=float(daily.min()),
    )
    return out
