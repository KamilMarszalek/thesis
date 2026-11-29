"""Invented native-schema Parquet inputs for the archived-prediction runner (two short folds)."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from research.scripts.w9_6b_scenario_runner import (
    ARM_COLUMNS,
    ROSTER_RULE,
    SCENARIOS,
    STATISTICS,
    _file_sha,
)
from research.serving.sp550_scenario import SCHEMA, SYNTHETIC
from research.serving.tcn_capital import SP550_TRACKER

ORIGIN = pd.Timestamp("2034-05-01T00:00:00Z")
FOLD_DAYS = 6
SYMBOLS = 21


def write_fixture(
    directory: Path,
    *,
    symbols: int = SYMBOLS,
    fold_days: int = FOLD_DAYS,
    cadence: int = 24,
    scenarios: int = 2,
) -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    roster = [f"SYN{symbol:02}USDT" for symbol in range(symbols)]
    bar = pd.Timedelta(hours=1)
    folds = [
        (
            f,
            ORIGIN + pd.Timedelta(days=f * fold_days),
            ORIGIN + pd.Timedelta(days=(f + 1) * fold_days),
        )
        for f in range(2)
    ]
    pins: dict[str, dict[str, str]] = {}

    def parquet(name: str, rows: list[dict]) -> dict[str, str]:
        path = directory / f"{name}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        pins[name] = {"path": path.name, "sha256": _file_sha(path)}
        return pins[name]

    for arm, score in ARM_COLUMNS.items():
        rows = []
        for fold, start, end in folds:
            for hour, stamp in enumerate(pd.date_range(start, end, freq="h", inclusive="left")):
                for j, symbol in enumerate(roster):
                    if arm == "B1" and j == symbols - 1 and hour < 72:
                        continue  # B1-only gap: common support drops these keys for both arms.
                    wave = math.sin(hour / 9.0 + j) / 4
                    value = j + wave if arm == "B0" else -j + math.cos(hour / 7.0 + 2 * j) / 3
                    rows.append({"fold": fold, "timestamp": stamp, "symbol": symbol, score: value})
        parquet(arm, rows)
    fold_rows = []
    for fold, start, end in folds:
        prices = []
        for hour, stamp in enumerate(
            pd.date_range(start - 2 * bar, end, freq="h", inclusive="left")
        ):
            for j, symbol in enumerate(roster):
                if j == 3 and 80 <= hour <= 83:
                    continue  # Missing bars: untradable, forced tracker exit and stale mark.
                close = 50 + j * 3 + hour * (j - 9) / 400 + (hour % 5) / 20 + fold
                high, low = close + 1, close - 1
                if j == 5 and hour == 90:
                    high = close - 0.5  # Valid under W8.3 (finite, positive) but OHLC-disordered.
                prices.append(
                    {
                        "symbol": symbol,
                        "open_time_ns": stamp.value,
                        "open": close,
                        "high": high,
                        "low": low,
                        "close": close,
                    }
                )
        market = parquet(f"market_w{fold}", prices)
        funding = parquet(
            f"funding_w{fold}",
            [
                {
                    "symbol": symbol,
                    "calc_time_ns": (start + hours * bar).value,
                    "rate": 0.0001 * (1 + j % 3) * (-1 if j % 4 == 0 else 1),
                    "interval_hours": 8,
                }
                for hours in (80, 88)
                for j, symbol in enumerate(roster)
                if symbol != roster[-1]  # One instrument has no archived funding at all.
            ],
        )
        fold_rows.append(
            {
                "fold": fold,
                "start_utc": start.isoformat(),
                "end_exclusive_utc": end.isoformat(),
                "market": market,
                "funding": funding,
                "expected_roster_size": symbols,
            }
        )
    labels = parquet(
        "labels",
        [
            {"timestamp": stamp, "symbol": symbol, "execution_72h": float(j % 7)}
            for _, start, end in folds
            for stamp in pd.date_range(start, end, freq="h", inclusive="left")
            for j, symbol in enumerate(roster)
        ],
    )
    config = {
        "schema": SCHEMA,
        "data_class": SYNTHETIC,
        "artifact_capture": "Invented local fixture captured on a controlled synthetic clock",
        "predictions": {arm: pins[arm] for arm in ARM_COLUMNS},
        "labels": labels,
        "folds": fold_rows,
        "roster_rule": ROSTER_RULE,
        "turnover_policy": SP550_TRACKER,
        "settlement_asset": "USDT",
        "valuation_frequency_hours": 24,
        "funding_window_hours": 8,
        "execution_cadence_hours": cadence,
        "risk": {
            "initial_capital": "100000",
            "initial_margin": "0.5",
            "gross_limit": "1.25",
            "net_limit": "0.5",
            "leverage_limit": "1.25",
            "maximum_mark_age_seconds": 17280000,
        },
        "capital_sensitivity": ["100000000"],
        "priority_sensitivity": True,
        "terms": {
            "price_tick": "0.000000000001",
            "quantity_step": "0.00000001",
            "minimum_quantity": "0.00000001",
            "minimum_notional": "5",
            "maximum_quantity": "1000000000000",
        },
        "scenarios": [asdict(scenario) for scenario in SCENARIOS[:scenarios]],
        "statistics": {**STATISTICS, "replicates": 2000},
        "verification": "ALL",
    }
    path = directory / "scenario.json"
    path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return path
