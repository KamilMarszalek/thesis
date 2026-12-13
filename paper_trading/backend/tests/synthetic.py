"""A small synthetic market for fast, offline orchestration tests.

Writes per-symbol Parquet files in the archive layout (daily spot bars for the TREND sleeve and
the universe, hourly perp bars, funding events) into a temporary directory and produces model
scores for every hour, so the orchestrator can run warm-up, hourly cycles, day closes, restarts
and catch-up without the research archives, the network or the 20-second feature builds.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from paper_trading.settings import ArchiveSources, Settings

from quant.nat import not_nat


@dataclass
class World:
    root: Path
    settings: Settings
    scores: pd.DataFrame  # index timestamp; symbol, score, return_168h_rank
    symbols: list
    start: pd.Timestamp
    end: pd.Timestamp


def make_world(tmp, start="2026-03-01", hours=96, n=26, seed=7, missing_prices=()):
    rng = np.random.default_rng(seed)
    root = Path(tmp)
    start = not_nat(pd.Timestamp(start, tz="UTC"))
    end = start + not_nat(pd.Timedelta(hours=hours))
    symbols = [f"S{i:02d}USDT" for i in range(n)]
    dirs = {k: root / k for k in ("spot_1d", "spot_1h", "perp_1h", "funding", "metrics")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(
        pd.Timestamp("2025-01-01", tz="UTC"), end.ceil("D"), freq="D", inclusive="left"
    )
    hours_grid = pd.date_range(start - pd.Timedelta(days=10), end + pd.Timedelta(hours=2), freq="h")
    for j, symbol in enumerate(symbols):
        daily = 100 * np.exp(np.cumsum(rng.normal(0.0005 * (j % 5), 0.03, len(days))))
        frame = pd.DataFrame(
            {
                "open": daily,
                "high": daily * 1.01,
                "low": daily * 0.99,
                "close": daily,
                "volume": 1e6,
                "quote_volume": 2e7 + 1e6 * j,
                "trades_count": 1e4,
                "taker_buy_base_vol": 5e5,
                "taker_buy_quote_vol": 1e7,
            },
            index=pd.DatetimeIndex(days.as_unit("ms"), name="open_time"),
        )
        frame.to_parquet(dirs["spot_1d"] / f"{symbol}.parquet")
        sigma = 0.002 + 0.0025 * (j % 5)
        hourly = 50 * np.exp(np.cumsum(rng.normal(0, sigma, len(hours_grid))))
        spot_1h = pd.DataFrame(
            {
                "open": hourly,
                "high": hourly * 1.002,
                "low": hourly * 0.998,
                "close": hourly,
                "volume": 1e3,
                "quote_volume": 5e5,
                "trades_count": 100.0,
                "taker_buy_base_vol": 500.0,
                "taker_buy_quote_vol": 2.5e5,
            },
            index=pd.DatetimeIndex(hours_grid.as_unit("ms"), name="open_time"),
        )
        spot_1h.to_parquet(dirs["spot_1h"] / f"{symbol}.parquet")
        perp = spot_1h.copy()
        for stamp in missing_prices:
            stamp = pd.Timestamp(stamp)
            stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp
            if (j % 3) == 0:
                perp = perp.drop(index=stamp)
        perp.to_parquet(dirs["perp_1h"] / f"{symbol}.parquet")
        calc = pd.date_range(
            (start - pd.Timedelta(days=5)).floor("D"), end + pd.Timedelta(hours=8), freq="8h"
        )
        calc = calc + pd.Timedelta(milliseconds=3)
        funding = pd.DataFrame(
            {"funding_interval_hours": 8.0, "last_funding_rate": rng.normal(1e-4, 5e-5, len(calc))},
            index=pd.DatetimeIndex(calc.as_unit("ms"), name="calc_time"),
        )
        funding.to_parquet(dirs["funding"] / f"{symbol}.parquet")
    anchor = start - pd.Timedelta(hours=73)
    stamps = pd.date_range(anchor, end, freq="h", inclusive="left")
    rows = []
    for stamp in stamps:
        values = rng.normal(0, 1, n)
        r168 = pd.Series(rng.random(n)).rank(pct=True).to_numpy()
        for j, symbol in enumerate(symbols):
            rows.append((stamp, symbol, values[j], r168[j]))
    scores = pd.DataFrame(
        rows, columns=["timestamp", "symbol", "score", "return_168h_rank"]
    ).set_index("timestamp")
    archives = ArchiveSources(
        spot_1d=[str(dirs["spot_1d"])],
        spot_1h=[str(dirs["spot_1h"])],
        perp_1h=[str(dirs["perp_1h"])],
        funding=[str(dirs["funding"])],
        metrics=[str(dirs["metrics"])],
        complete_until=end.isoformat(),
    )
    settings = Settings(
        var_dir=str(root / "var"),
        archives=archives,
        session_start=start.isoformat(),
        mode="replay",
        run_scheduler=False,
    )
    return World(root, settings, scores, symbols, start, end)
