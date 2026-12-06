"""XSEC-4: attach the 72 hour target to the frozen XSEC-1 feature panel. No feature changes.

The ranked features are reused exactly as XSEC-1 wrote them -- they do not depend on the
horizon -- and only the outcome is recomputed. Two outcomes are built: the signal-time target
the model is trained on, and the execution-aligned outcome every reported IC is measured
against, which never touches the close the features use.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.xsec import slow
from research.xsec.panel import load_hourly, on_grid

PANEL = Path("data/processed/xsec1")
RAW = Path("data/raw/xsec1/spot_1h")
DEST = Path("data/processed/xsec4")
OUT = Path("artifacts/xsec4")
END = pd.Timestamp("2026-01-01", tz="UTC")
RESET_LOG_STEP = np.log(10)


def outcomes(wide):
    """Signal-time target, execution-aligned outcome, and why either is missing."""
    close = wide.close
    frame = pd.DataFrame(index=close.index)
    frame["forward_72h"] = np.log(close.shift(-slow.HORIZON_HOURS) / close)
    entry = close.shift(-slow.ENTRY_OFFSET_HOURS)
    exit_price = close.shift(-slow.EXIT_OFFSET_HOURS)
    frame["execution_72h"] = np.log(exit_price / entry)

    reason = pd.Series("", index=close.index, dtype=object)
    missing = close.notna() & frame.execution_72h.isna()
    last_valid = close.last_valid_index()
    reason[missing] = "halt_or_missing_bar"
    horizon = pd.Timedelta(hours=slow.EXIT_OFFSET_HOURS)
    beyond_panel = close.index + horizon >= END
    reason[missing & beyond_panel] = "panel_edge"
    if last_valid is not None:
        delisted = close.index > last_valid - horizon
        reason[missing & delisted & ~beyond_panel] = "delisting"
    step = np.log(close.bfill() / close.ffill().shift(1))
    reset = (step.abs() > RESET_LOG_STEP).fillna(False)
    ahead = reset[::-1].rolling(slow.EXIT_OFFSET_HOURS + 1, min_periods=1).max()[::-1]
    reason[missing & ahead.fillna(0).astype(bool) & (reason == "halt_or_missing_bar")] = (
        "ticker_reset"
    )
    reason[close.isna()] = "no_close_at_decision"
    frame["reason"] = reason
    return frame


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    features, feature_hash, _ = slow.frozen_features()
    ranked = [slow.ranked(name) for name in features]

    cache, rows, censored = {}, [], []
    for path in sorted(PANEL.glob("xsec1-*.parquet")):
        panel = pd.read_parquet(path)
        panel.index.name = "timestamp"
        parts = []
        for symbol, part in panel.groupby("symbol", sort=False):
            if symbol not in cache:
                wide = on_grid(load_hourly(symbol, RAW))
                cache[symbol] = None if wide is None else outcomes(wide)
            built = cache[symbol]
            if built is None:
                continue
            joined = part.join(built.reindex(part.index))
            parts.append(joined)
        if not parts:
            continue
        year = pd.concat(parts).sort_index()
        censored.append(
            year.loc[year.reason.fillna("") != "", ["symbol", "reason"]].assign(
                year=int(path.stem.split("-")[-1])
            )
        )
        usable = year[np.isfinite(year.execution_72h)].copy()
        usable["n_usable_72h"] = usable.groupby(level=0, sort=False).symbol.transform("size")
        keep = [*ranked, "symbol", "forward_72h", "execution_72h", "n_usable_72h"]
        usable[keep].astype(
            {c: "float32" for c in [*ranked, "forward_72h", "execution_72h"]}
        ).to_parquet(DEST / path.name.replace("xsec1", "xsec4"))
        rows.append(
            dict(
                year=int(path.stem.split("-")[-1]),
                panel_rows=int(len(year)),
                usable_rows=int(len(usable)),
                censored_rows=int(len(year) - len(usable)),
            )
        )
        print(path.name, len(year), "->", len(usable))

    coverage = pd.DataFrame(rows)
    coverage.to_csv(OUT / "target_coverage_by_year.csv", index=False)
    events = pd.concat(censored).reset_index()
    events.to_parquet(OUT / "censoring_events.parquet")

    manifest = dict(
        created_at=datetime.now(UTC).isoformat(),
        phase="XSEC-4",
        stage="72 hour target construction",
        horizon_hours=slow.HORIZON_HOURS,
        feature_list_sha256=feature_hash,
        features_changed=False,
        panel_rows=int(coverage.panel_rows.sum()),
        usable_rows=int(coverage.usable_rows.sum()),
        censored_rows=int(coverage.censored_rows.sum()),
        censored_share=round(float(coverage.censored_rows.sum() / coverage.panel_rows.sum()), 6),
        by_reason={
            str(k): int(v) for k, v in events.reason.value_counts().items()
        },
        target_sha256=hashlib.sha256(
            json.dumps(coverage.to_dict("records"), sort_keys=True).encode()
        ).hexdigest(),
        models_fitted=0,
        holdout_accessed=False,
    )
    (OUT / "target_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
