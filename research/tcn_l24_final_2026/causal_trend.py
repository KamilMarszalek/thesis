"""Date TREND's universe exclusions while reusing the frozen monthly trading loop."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.tcn_l24_final_2026 import causal_universe
from research.xsec import universe


def replay(daily, history_start, start, end, *, daily_type, params, continue_trend):
    """At each reconstitution, exclude only pairs observable by that month's decision."""
    known = causal_universe.leveraged_known_days(daily)
    bars = daily.loc[daily.date.ge(history_start) & daily.date.lt(end)]
    static = bars.symbol.map(universe.mechanical_exclusion).ne("")
    already_known = bars.symbol.isin({s for s, day in known.items() if day <= start})
    bars = bars.loc[~(static | already_known)]
    grid = pd.date_range(history_start, end, freq="D", inclusive="left")
    close = bars.pivot(index="date", columns="symbol", values="close").reindex(grid)
    volume = bars.pivot(index="date", columns="symbol", values="quote_volume").reindex_like(close)
    month_starts = [
        start,
        *pd.date_range(start + pd.offsets.MonthBegin(), end, freq="MS", inclusive="left"),
        end,
    ]
    state, segments = {}, []
    for left, right in zip(month_starts[:-1], month_starts[1:], strict=True):
        # Mask only the selection statistic at this reconstitution. Market marks and
        # quantities of existing positions remain visible for sale under the original rule.
        month_volume = volume.copy()
        observed = [s for s in volume.columns if s in known and known[s] <= left]
        month_volume.loc[volume.index < left, observed] = np.nan
        data = daily_type(grid, close.columns.tolist(), close.to_numpy(), month_volume.to_numpy())
        segment, state, _ = continue_trend(data, params, state, left, right)
        segments.append(segment)
    return pd.concat(segments)


def main():
    from research.tcn_l24_final_2026.evaluate_causal_execution import frozen, read_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=frozen.MAIN / "artifacts/TCN_L24_FULL_CAUSALITY_AUDIT/trend_replay.json",
    )
    output = parser.parse_args().out
    if output.exists():
        raise FileExistsError(output)
    with patch.object(sys, "path", [str(frozen.WT), *sys.path]):
        from forward.append_only.core import trend_continue
        from forward.append_only.wt import trend_module

        trend = trend_module()
    phase = frozen.WT / "artifacts/forward_monthly_score_builder0/scores/2026-10"
    sources = list(map(Path, read_json(phase / "score_provenance.json")["daily_dirs"]))
    data = causal_universe.load_daily(sources, frozen.END)
    history_start = pd.Timestamp("2025-01-01", tz="UTC")
    cutoff = pd.Timestamp("2026-10-15", tz="UTC")
    fixed = {
        "daily_type": trend.Daily,
        "params": trend.TrendParams(),
        "continue_trend": trend_continue,
    }
    full = replay(data, history_start, frozen.START, frozen.END, **fixed)
    prefix = replay(data.loc[data.date < cutoff], history_start, frozen.START, cutoff, **fixed)
    pd.testing.assert_frame_equal(
        full.loc[full.index < cutoff], prefix, rtol=0, atol=1e-12, check_exact=False
    )
    recorded = pd.read_parquet(frozen.OUT / "_work/daily_returns.parquet").B_trend
    delta = float(np.abs(full.net.to_numpy() - recorded.to_numpy()).max())
    np.testing.assert_allclose(full.net, recorded, rtol=0, atol=1e-15)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "days": len(full),
                "prefix_days": len(prefix),
                "cutoff_utc": cutoff.isoformat(),
                "archive_max_error": delta,
                "status": "PASS",
            },
            file,
            indent=2,
        )
    print(f"TREND {len(full)} days and {len(prefix)} prefix days verified, max delta {delta:.3g}")


if __name__ == "__main__":
    main()
