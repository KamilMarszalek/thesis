"""Recompute a live session's model inputs and scores from the data it stored (read-only).

The live process decides from the archives plus the live store (`market_dir`). This check opens
the session database read-only, rebuilds the features of every scored hour hour by hour with the
same pipeline and package, scores them, and compares with what the live process recorded:

* origins and readiness flags must be identical;
* scores must be identical (same CPU code path, one torch thread);
* rows of the live store that are at or before an hour but were received after that hour's cycle
  started ("late rows") are counted: they are the only legitimate source of a difference.

  python -m paper_trading live-check --db ../var/live/paper_trading.sqlite3 --out ../var/evidence/live_check.json
"""

import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from paper_trading.engine.persistence import SESSION_MODEL_FIELDS
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.model.package import build_model, load_package
from paper_trading.settings import Settings
from paper_trading.storage.db import Database
from paper_trading.strategy.features import FeaturePipeline
from paper_trading.strategy.prediction import SCORE, PredictionEngine
from quant.nat import not_nat


def _utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def decision_starts(
    stamps: Iterable[pd.Timestamp], cycles: pd.DataFrame
) -> dict[pd.Timestamp, pd.Timestamp]:
    """When the computation of each scored hour started: its own cycle, or its day's warm-up block."""
    own = cycles[cycles.kind != "WARMUP"].set_index("stamp").started_at
    warm = cycles[cycles.kind == "WARMUP"]
    warm = warm.set_index(warm.stamp.dt.floor("D")).started_at
    out = {}
    for stamp in stamps:
        if stamp in own.index:
            out[stamp] = own.loc[stamp]
        elif stamp.floor("D") in warm.index:
            out[stamp] = warm.loc[stamp.floor("D")]
    return out


def late_rows(market_dir: Path | str, starts: dict[pd.Timestamp, pd.Timestamp]) -> tuple[int, int]:
    """Live-store spot 1h rows with open_time <= stamp received after that hour's computation started."""
    late = total = 0
    for path in sorted((Path(market_dir) / "spot_1h").glob("*.parquet")):
        frame = pd.read_parquet(path, columns=["received_at"])
        index = frame.index
        opened = (
            index
            if isinstance(index, pd.DatetimeIndex)
            else pd.to_datetime(np.asarray(index), unit="ms", utc=True)
        )
        received = _utc(frame.received_at).dt.tz_localize(None).to_numpy()  # naive UTC datetime64
        for stamp, started in starts.items():
            mask = np.asarray(opened <= stamp)
            total += int(mask.sum())
            late += int((mask & (received > started.tz_convert(None).to_datetime64())).sum())
    return late, total


def run(db_path: Path | str, out: Path | str, settings: Settings) -> dict[str, Any]:
    t0 = time.monotonic()
    db = Database(db_path, readonly=True)
    session = db.one("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 1")
    if session is None:
        raise RuntimeError(f"No session in {db_path}")
    sid = session["session_id"]
    package = load_package(settings.model_package)
    identity = package.identity
    if any(session[k] != identity[k] for k in SESSION_MODEL_FIELDS):
        raise RuntimeError(f"Session {sid} requires its original model package (PT_MODEL_PACKAGE)")
    market = DirectoryMarketData(settings.archives, live_dir=settings.market_dir)
    pipeline = FeaturePipeline(market, package.manifest)
    engine = PredictionEngine(
        build_model(package, threads=settings.torch_threads), package.manifest
    )

    stored = db.frame(
        "SELECT stamp, symbol, score, origin FROM predictions WHERE session_id = ? ORDER BY stamp, symbol",
        (sid,),
    )
    origins = db.frame(
        "SELECT stamp, symbol, reason, ready FROM origins WHERE session_id = ? ORDER BY stamp, symbol",
        (sid,),
    )
    cycles = db.frame(
        "SELECT stamp, kind, status, started_at FROM cycles WHERE session_id = ?", (sid,)
    )
    for frame in (stored, origins, cycles):
        frame["stamp"] = _utc(frame.stamp)
    cycles["started_at"] = _utc(cycles.started_at)

    hours = []
    for stamp in sorted(stored.stamp.unique()):
        stamp = pd.Timestamp(stamp)
        batch = pipeline.build(pd.DatetimeIndex([stamp]))
        scored = engine.score(batch)
        mine_o = batch.origins[["symbol", "reason", "ready"]].sort_values(
            "symbol", ignore_index=True
        )
        theirs_o = origins.loc[origins.stamp == stamp, ["symbol", "reason", "ready"]].sort_values(
            "symbol", ignore_index=True
        )
        theirs_o["ready"] = theirs_o.ready.astype(bool)
        both = scored.merge(
            stored.loc[stored.stamp == stamp, ["symbol", "score"]],
            on="symbol",
            how="outer",
            indicator=True,
        )
        matched = both[both._merge == "both"]
        diff = np.abs(matched[f"{SCORE}_x"].to_numpy() - matched[f"{SCORE}_y"].to_numpy())
        hours.append(
            dict(
                stamp=stamp.strftime("%Y-%m-%dT%H:%MZ"),
                origins=int(len(mine_o)),
                ready=int(mine_o.ready.sum()),
                origins_equal=bool(
                    mine_o.reset_index(drop=True).equals(theirs_o.reset_index(drop=True))
                ),
                scores=int(len(matched)),
                only_recomputed=int((both._merge == "left_only").sum()),
                only_stored=int((both._merge == "right_only").sum()),
                max_abs=float(diff.max()) if len(diff) else 0.0,
                bitwise=bool(
                    len(diff)
                    and np.array_equal(
                        matched[f"{SCORE}_x"].to_numpy(), matched[f"{SCORE}_y"].to_numpy()
                    )
                ),
            )
        )
    stamps = [not_nat(pd.Timestamp(s)) for s in sorted(stored.stamp.unique())]
    late, total = late_rows(settings.market_dir, decision_starts(stamps, cycles))
    result = dict(
        generated_at=pd.Timestamp.now(tz="UTC").isoformat(),
        session_id=sid,
        session_mode=session["mode"],
        db=str(db_path),
        hours=len(hours),
        hours_by_origin=stored.groupby("origin").stamp.nunique().to_dict(),
        cycle_kinds=cycles.kind.value_counts().to_dict(),
        all_origins_equal=all(h["origins_equal"] for h in hours),
        all_scores_bitwise=all(
            h["bitwise"] and not h["only_recomputed"] and not h["only_stored"] for h in hours
        ),
        max_abs=max((h["max_abs"] for h in hours), default=0.0),
        late_spot_rows=late,
        spot_rows_checked=total,
        status="PASS"
        if hours
        and all(
            h["origins_equal"]
            and h["bitwise"]
            and not h["only_recomputed"]
            and not h["only_stored"]
            for h in hours
        )
        else "FAIL",
        seconds=round(time.monotonic() - t0, 1),
        per_hour=hours,
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_hour"}, indent=1))
    return result
