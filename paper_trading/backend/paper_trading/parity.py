"""Backtest / live parity, stages P1-P7 (tolerances in TOL, fixed before implementation).

Features and scores (P1, P2) are compared with the archived TCN_L24 inputs and predictions. The
strategy (P3, P4) and the application's replays (P5) are held to quant's own batch run over
the same session (tests/batch_reference.py); the superseded TCN_L24_CAUSAL_EXECUTION_V1 artefacts
are reported alongside, not required (P4_V1). TREND and the product (P6, P7) are compared with the
recorded daily returns. The evidence is written as JSON. Read-only with respect to the research data: it only reads archives and
artefacts, and writes to the output path given.

  python -m paper_trading parity --out ../var/evidence/parity.json \
      [--archive-db ../var/replay/replay_2026-10_archive.sqlite3] \
      [--model-db ../var/replay/replay_2026-10_model.sqlite3] [--stages P1,P2,P3P4,P5,P6P7]
"""

import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from paper_trading.storage.db import Database
from quant.nat import not_nat


class Tolerances(TypedDict):
    """Pass thresholds per parity stage (P1 is a bitwise comparison, the others are numeric)."""

    P1: str
    P2_abs: float
    P2_rank_corr: float
    P3: float
    P4: float
    P6: float
    P7: float


TOL: Tolerances = {
    "P1": "bitwise float32",
    "P2_abs": 1e-4,
    "P2_rank_corr": 0.9999,
    "P3": 1e-12,
    "P4": 1e-12,
    "P6": 1e-12,
    "P7": 1e-12,
}
SAMPLE_DAYS = [
    "2026-01-15",
    "2026-02-10",
    "2026-03-20",
    "2026-04-05",
    "2026-05-25",
    "2026-06-30",
    "2026-07-14",
    "2026-08-08",
    "2026-09-17",
    "2026-10-29",
]
LEDGER_COLUMNS = [
    "price",
    "funding",
    "cost",
    "traded",
    "forced_traded",
    "alpha",
    "gross",
    "net",
    "net_return",
    "tracking_error",
    "funding_unknown_gross",
    "cash",
]
COUNT_COLUMNS = ["longs", "shorts", "forced_exits", "filled_orders", "blocked_orders"]


def _reference() -> ModuleType:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests import reference

    if not reference.available():
        raise SystemExit("Research archives are not available on this machine; parity cannot run.")
    return reference


def _max(a: ArrayLike, b: ArrayLike) -> tuple[float, int]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both = np.isfinite(a) & np.isfinite(b)
    nan_mismatch = int((~both & ~(np.isnan(a) & np.isnan(b))).sum())  # infinity never matches
    return (float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0), nan_mismatch


# ---------------------------------------------------------------------- P1 + P2 (sampled days)
def stage_p1_p2(ref: ModuleType, days: Sequence[str] = SAMPLE_DAYS) -> dict[str, dict[str, Any]]:
    from paper_trading.market.sources import DirectoryMarketData
    from paper_trading.model.package import build_model, load_package
    from paper_trading.settings import Settings
    from paper_trading.strategy.features import FeaturePipeline
    from paper_trading.strategy.prediction import SCORE, PredictionEngine

    settings = Settings(model_package=ref.MODEL_PACKAGE)
    package = load_package(settings.model_package)
    pipeline = FeaturePipeline(DirectoryMarketData(settings.archives), package.manifest)
    engine = PredictionEngine(build_model(package, threads=1), package.manifest)
    data = ref.MAIN / "data/processed/tcn_l24_final"
    rows = pd.read_parquet(
        data / "final_rows.parquet", columns=["timestamp", "symbol", "input_ready"]
    )
    values = np.load(data / "final_source_values.npy", mmap_mode="r")
    windows = np.load(data / "final_window_indices.npy", mmap_mode="r")
    archived = pd.read_parquet(ref.PREDICTIONS, columns=["timestamp", "symbol", "score_TCN_L24"])
    p1, p2 = [], []
    for day in days:
        hours = pd.date_range(day, periods=24, freq="h", tz="UTC")
        t0 = time.monotonic()
        batch = pipeline.build(hours)
        sel = rows.index[rows.timestamp.isin(hours)]
        expected_rows = rows.loc[sel].reset_index(drop=True)
        same_origins = expected_rows[["timestamp", "symbol"]].equals(
            batch.origins[["timestamp", "symbol"]].reset_index(drop=True)
        )
        same_ready = same_origins and bool(
            (expected_rows.input_ready.to_numpy() == batch.origins.ready.to_numpy()).all()
        )
        expected = (
            values[windows[sel[rows.loc[sel].input_ready.to_numpy()]]] if same_ready else None
        )
        bitwise = bool(
            expected is not None
            and expected.shape == batch.x.shape
            and np.array_equal(expected.view(np.uint32), batch.x.view(np.uint32))
        )
        p1.append(
            dict(
                day=day,
                origins=int(len(batch.origins)),
                ready=int(batch.origins.ready.sum()),
                origins_equal=bool(same_origins),
                ready_equal=same_ready,
                tensors_bitwise=bitwise,
                seconds=round(time.monotonic() - t0, 1),
            )
        )
        scored = engine.score(batch)
        day_archive = archived.loc[archived.timestamp.isin(hours)]
        both = scored.merge(day_archive, on=["timestamp", "symbol"], how="outer", indicator=True)
        matched = both[both._merge == "both"]
        diff = np.abs(matched[SCORE] - matched.score_TCN_L24)
        corr = matched.groupby("timestamp").apply(
            lambda g: g[SCORE].rank().corr(g.score_TCN_L24.rank())
        )
        p2.append(
            dict(
                day=day,
                rows=int(len(scored)),
                only_app=int((both._merge == "left_only").sum()),
                only_archive=int((both._merge == "right_only").sum()),
                max_abs=float(diff.max()),
                min_rank_corr=float(corr.min()),
            )
        )
    p1_pass = all(r["tensors_bitwise"] for r in p1)
    p2_pass = all(
        r["only_app"] == 0
        and r["only_archive"] == 0
        and r["max_abs"] <= TOL["P2_abs"]
        and r["min_rank_corr"] >= TOL["P2_rank_corr"]
        for r in p2
    )
    return {
        "P1": dict(
            status="PASS" if p1_pass else "FAIL",
            scope=f"{len(days)} sampled days x 24 h",
            tolerance=TOL["P1"],
            days=p1,
        ),
        "P2": dict(
            status="PASS" if p2_pass else "FAIL",
            scope=f"{len(days)} sampled days x 24 h",
            tolerance={"max_abs": TOL["P2_abs"], "min_rank_corr": TOL["P2_rank_corr"]},
            max_abs=max(r["max_abs"] for r in p2),
            min_rank_corr=min(r["min_rank_corr"] for r in p2),
            days=p2,
            device="cpu, torch threads 1 (archive scored on CUDA)",
        ),
    }


# ---------------------------------------------------------------------- the engines, hour by hour
HOUR = not_nat(pd.Timedelta(hours=1))
WARMUP = 73 * HOUR


@dataclass
class EngineRun:
    blended: (
        pd.DataFrame
    )  # timestamp, symbol, tcn_weight, momentum_weight, weight (non-zero blended weights)
    desired: dict[pd.Timestamp, pd.Series]  # book row -> desired weights
    ledger: pd.DataFrame  # index timestamp


def run_engines(
    scored: pd.DataFrame,
    prices: pd.DataFrame,
    observations: Mapping[str, pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    spot_closes: pd.DataFrame | None = None,
) -> EngineRun:
    """The application's engines driven as the orchestrator drives them, one hour at a time.

    Cycle u books row u, adds the scores of u and finalizes origin u - 1 with the closes of
    u - 1 and u. `scored`: index timestamp; symbol, score, return_168h_rank. `prices`: closes by
    symbol on the hourly grid [start - 73 h, end). `spot_closes`: optional hourly spot closes for
    causal `r - 2h` relative volatility multipliers.
    """
    from paper_trading.strategy.book import PaperBook
    from paper_trading.strategy.signals import PortfolioEngine, SignalEngine
    from quant.funding import ObservedFunding
    from quant.no_trade_band import spot_vol_multipliers

    start, end = not_nat(pd.Timestamp(start)), not_nat(pd.Timestamp(end))
    anchor = start - WARMUP
    signals, portfolio, book = SignalEngine(anchor, start), PortfolioEngine(anchor), PaperBook()
    events = ObservedFunding(observations)
    groups = {
        stamp: part.reset_index(drop=True) for stamp, part in scored.groupby(level=0, sort=True)
    }
    decisions, desired_rows, rows = [], {}, []
    for stamp in pd.date_range(anchor, end, freq="h", inclusive="left"):
        if stamp >= start:
            desired = portfolio.target_row(stamp)
            desired_rows[stamp] = desired
            symbols = sorted(set(book.symbols) | set(desired.index))
            vol_mult = (
                spot_vol_multipliers(spot_closes, pd.DatetimeIndex([stamp]), symbols).iloc[0]
                if spot_closes is not None and symbols
                else None
            )
            rows.append(
                book.step(
                    stamp,
                    desired,
                    prices.reindex(columns=symbols).loc[stamp],
                    events,
                    vol_multipliers=vol_mult,
                ).row
            )
        if stamp in groups:
            signals.add_scores(stamp, groups[stamp])
        origin = stamp - HOUR
        if origin >= start:
            names = list(signals.scores.frame().columns)
            decision = signals.decide(origin, prices.reindex(index=[origin, stamp], columns=names))
            portfolio.add(origin, decision.weights)
            assert decision.rows is not None  # `decide` always returns a (possibly empty) frame
            part = decision.rows.loc[
                decision.rows.weight.fillna(0.0) != 0, ["tcn_weight", "momentum_weight", "weight"]
            ]
            decisions.append(
                part.fillna({"tcn_weight": 0.0, "momentum_weight": 0.0})
                .reset_index()
                .assign(timestamp=origin)
            )
    blended = (
        pd.concat(decisions, ignore_index=True)
        if decisions
        else pd.DataFrame(
            columns=["timestamp", "symbol", "tcn_weight", "momentum_weight", "weight"]
        )
    )
    blended = blended[
        ["timestamp", "symbol", "tcn_weight", "momentum_weight", "weight"]
    ].sort_values(["timestamp", "symbol"], ignore_index=True)
    return EngineRun(blended, desired_rows, pd.DataFrame(rows).set_index("timestamp"))


def compare_blended(mine: pd.DataFrame, theirs: pd.DataFrame) -> dict[str, Any]:
    """Keys and weight columns of two blended frames over the origins both have finalized."""
    last = min(mine.timestamp.max(), theirs.timestamp.max()) if len(mine) and len(theirs) else None
    if last is not None:
        mine, theirs = mine[mine.timestamp <= last], theirs[theirs.timestamp <= last]
    # a component that did not size a symbol contributes zero to its blended weight
    mine, theirs = (
        f.astype({"symbol": object}).fillna({"tcn_weight": 0.0, "momentum_weight": 0.0})
        for f in (mine, theirs)
    )
    both = mine.merge(
        theirs, on=["timestamp", "symbol"], how="outer", suffixes=("_app", "_ref"), indicator=True
    )
    matched = both[both._merge == "both"]
    columns = {}
    for c in ("tcn_weight", "momentum_weight", "weight"):
        worst, nan_mismatch = _max(matched[f"{c}_app"], matched[f"{c}_ref"])
        columns[c] = dict(
            max_abs=worst,
            nan_mismatch=nan_mismatch,
            bitwise=bool(
                np.array_equal(matched[f"{c}_app"].to_numpy(), matched[f"{c}_ref"].to_numpy())
            ),
        )
    differing = matched.loc[
        np.abs(matched.weight_app - matched.weight_ref) > TOL["P3"], "timestamp"
    ]
    return dict(
        rows_app=int(len(mine)),
        rows_reference=int(len(theirs)),
        only_app=int((both._merge == "left_only").sum()),
        only_reference=int((both._merge == "right_only").sum()),
        columns=columns,
        hours_differing=sorted(
            {str(t) for t in differing}
            | {str(t) for t in both.loc[both._merge != "both", "timestamp"]}
        ),
    )


def _same_stamps(a: pd.Index, b: pd.Index) -> bool:
    """Both hold the same UTC instants, each once and at least one, whatever their time unit."""
    a, b = (pd.DatetimeIndex(pd.to_datetime(i, utc=True)).as_unit("ns") for i in (a, b))
    return len(a) > 0 and a.is_unique and a.equals(b)


def compare_ledgers(
    mine: pd.DataFrame, theirs: pd.DataFrame, columns: Sequence[str] | None = None
) -> dict[str, dict[str, Any]]:
    if not _same_stamps(mine.index, theirs.index):
        raise ValueError("The compared ledgers do not cover the same hours, each once")
    columns = list(columns or theirs.columns)
    missing = [c for c in columns if c not in mine.columns or c not in theirs.columns]
    if missing:
        raise ValueError(f"Columns missing from a compared ledger: {', '.join(missing)}")
    out = {}
    for column in columns:
        a, b = mine[column].to_numpy(dtype=float), theirs[column].to_numpy(dtype=float)
        worst, nan_mismatch = _max(a, b)
        if column != "net_return_complete":  # NaN while funding is incomplete; a fault elsewhere
            nan_mismatch = int((~(np.isfinite(a) & np.isfinite(b))).sum())
        differing = int((~np.isclose(a, b, rtol=0, atol=TOL["P4"], equal_nan=True)).sum())
        out[column] = dict(
            max_abs=worst,
            nan_mismatch=nan_mismatch,
            hours_differing=differing,
            bitwise=bool(np.array_equal(a, b, equal_nan=True)),
        )
    return out


def _passes(columns: dict[str, dict[str, Any]], tolerance: float) -> bool:
    return bool(columns) and all(
        v["max_abs"] <= tolerance and v["nan_mismatch"] == 0 for v in columns.values()
    )


# ---------------------------------------------------------------------- P3 + P4 (full period, hour by hour)
def _session_bounds(
    start: pd.Timestamp, end: pd.Timestamp
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Calendar-month sessions covering [start, end); each is replayed as its own growing fold."""
    inner = [t for t in pd.date_range(start, end, freq="MS") if start < t < end]
    edges = [start, *inner, end]
    return list(zip(edges[:-1], edges[1:], strict=True))


def _merge_signals(parts: list[dict[str, Any]]) -> dict[str, Any]:
    columns = {
        c: dict(
            max_abs=max(p["columns"][c]["max_abs"] for p in parts),
            nan_mismatch=sum(p["columns"][c]["nan_mismatch"] for p in parts),
            bitwise=all(p["columns"][c]["bitwise"] for p in parts),
        )
        for c in parts[0]["columns"]
    }
    return dict(
        rows_app=sum(p["rows_app"] for p in parts),
        rows_reference=sum(p["rows_reference"] for p in parts),
        only_app=sum(p["only_app"] for p in parts),
        only_reference=sum(p["only_reference"] for p in parts),
        columns=columns,
        hours_differing=sorted({h for p in parts for h in p["hours_differing"]}),
    )


def _merge_ledgers(parts: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {
        c: dict(
            max_abs=max(p[c]["max_abs"] for p in parts),
            nan_mismatch=sum(p[c]["nan_mismatch"] for p in parts),
            hours_differing=sum(p[c]["hours_differing"] for p in parts),
            bitwise=all(p[c]["bitwise"] for p in parts),
        )
        for c in parts[0]
    }


def stage_p3_p4(
    ref: ModuleType, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
) -> dict[str, dict[str, Any]]:
    """Every calendar month of [start, end) as its own session, engines hour by hour vs the batch.

    A live session recomputes persistence over its whole table every hour (quadratic in the session
    length), so one ten-month session would take many hours; monthly sessions keep the check to
    every hour of the period at a fraction of the cost.
    """
    from tests import batch_reference

    t0 = time.monotonic()
    start, end = start or ref.START, end or ref.END
    scored = ref.scored_tcn()
    scored = scored[(scored.index >= start - WARMUP) & (scored.index < end)]
    prices, rates = ref.market(start - WARMUP)
    spot_closes = ref.spot_market(start)
    signal_parts, ledger_parts, sessions, runs = [], [], [], []
    target_diff = 0.0
    for first, last in _session_bounds(start, end):
        t1 = time.monotonic()
        part = scored[(scored.index >= first - WARMUP) & (scored.index < last)]
        batch = batch_reference.run(part, prices, rates, first, last, spot_closes=spot_closes)
        engines = run_engines(part, prices, rates, first, last, spot_closes=spot_closes)
        signals = compare_blended(engines.blended, batch.blended)
        session_diff = 0.0
        for stamp, desired in engines.desired.items():
            expected = batch.desired.loc[stamp]
            session_diff = max(
                session_diff,
                float(np.abs(desired.reindex(expected.index, fill_value=0.0) - expected).max()),
                float(np.abs(desired.drop(expected.index, errors="ignore")).sum()),
            )
        ledger = compare_ledgers(engines.ledger, batch.ledger)
        same_rows = len(engines.ledger) == len(batch.ledger)
        p3 = (
            signals["only_app"] == 0
            and signals["only_reference"] == 0
            and _passes(signals["columns"], TOL["P3"])
        )
        p4 = session_diff <= TOL["P4"] and same_rows and _passes(ledger, TOL["P4"])
        sessions.append(
            dict(
                start=str(first),
                end=str(last),
                hours=int(len(engines.ledger)),
                P3=p3,
                P4=p4,
                forced_exits=int(engines.ledger.forced_exits.sum()),
                seconds=round(time.monotonic() - t1, 1),
            )
        )
        print(
            f"P3P4 {first:%Y-%m}: P3 {'PASS' if p3 else 'FAIL'}, P4 {'PASS' if p4 else 'FAIL'}, "
            f"{sessions[-1]['seconds']} s",
            file=sys.stderr,
            flush=True,
        )
        signal_parts.append(signals)
        ledger_parts.append(ledger)
        target_diff = max(target_diff, session_diff)
        runs.append(engines)
    signals, ledger = _merge_signals(signal_parts), _merge_ledgers(ledger_parts)
    p3_pass = all(s["P3"] for s in sessions)
    p4_pass = all(s["P4"] for s in sessions)
    combined = EngineRun(
        pd.concat([r.blended for r in runs], ignore_index=True),
        {},
        pd.concat([r.ledger for r in runs]),
    )
    # V1 is one continuous run: compare it with the batch over one session (== the engines by P3/P4)
    continuous = batch_reference.run(scored, prices, rates, start, end, spot_closes=spot_closes)
    v1 = _versus_v1(ref, EngineRun(continuous.blended, {}, continuous.ledger), start, end)
    scope = f"{start} .. {end}, every hour, {len(sessions)} monthly sessions (each starts flat after a 73 h warm-up)"
    return {
        "P3": dict(
            status="PASS" if p3_pass else "FAIL",
            reference="quant batch (prepare_futures over the session schedule)",
            scope=scope,
            tolerance=TOL["P3"],
            **signals,
        ),
        "P4": dict(
            status="PASS" if p4_pass else "FAIL",
            reference="quant batch (replay_book + ObservedFunding)",
            scope=scope,
            tolerance=TOL["P4"],
            target_max_abs=target_diff,
            hours=int(len(combined.ledger)),
            forced_exits=int(combined.ledger.forced_exits.sum()),
            columns=ledger,
            sessions=sessions,
            seconds=round(time.monotonic() - t0, 1),
        ),
        "P4_V1": v1,
    }


def _versus_v1(
    ref: ModuleType, engines: EngineRun, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, Any]:
    """Historical V1 execution-study archive comparison (reported for reference)."""
    blended = ref.v1("blended")
    blended = blended[(blended.timestamp >= start) & (blended.timestamp < end)].rename(
        columns={"w_x7": "tcn_weight", "w_b3": "momentum_weight"}
    )
    ledger = ref.v1("ledger")
    ledger = ledger[(ledger.index >= start) & (ledger.index < end)]
    common = engines.ledger.index.intersection(ledger.index)
    return dict(
        status="REPORTED",
        criterion="V1 broke score ties by unstable-sort row order, held unpriced names, and used "
        "unbanded 24x/yr rebalancing; quant breaks ties alphabetically, force-exits unpriced "
        "holdings at their last mark, and applies a causal volatility-scaled no-trade band "
        "(k=0.5, 12x/yr turnover cap). Compared: the quant batch over one continuous "
        "session [start, end), which P3/P4 show equal to the application's engines.",
        signals=compare_blended(
            engines.blended,
            blended[["timestamp", "symbol", "tcn_weight", "momentum_weight", "weight"]],
        ),
        ledger=compare_ledgers(
            engines.ledger.loc[common],
            ledger.loc[common],
            [c for c in LEDGER_COLUMNS if c in ledger.columns],
        ),
        net_return_cumulative_quant=float(engines.ledger.net_return.sum()),
        net_return_cumulative_v1=float(ledger.net_return.sum()),
    )


# ---------------------------------------------------------------------- P5 (application replays)
def _db(path: Path | str) -> Database:
    return Database(path, readonly=True)


def stage_p5(
    ref: ModuleType, archive_db: Path | str | None = None, model_db: Path | str | None = None
) -> dict[str, dict[str, Any]]:
    from tests import batch_reference

    out = {}
    for label, path in (("P5a_archived_scores", archive_db), ("P5b_model_scores", model_db)):
        if not path:
            continue
        db = _db(path)
        found = db.query("SELECT * FROM sessions")
        if len(found) != 1:
            raise RuntimeError(f"Expected one session in {path}, found {len(found)}")
        session = found[0]
        start = pd.Timestamp(session["start_hour"])
        ledger = db.frame("SELECT * FROM ledger ORDER BY stamp")
        ledger.index = pd.to_datetime(ledger.stamp, utc=True)
        end = ledger.index[-1] + HOUR
        prices, rates = ref.market(start - WARMUP)
        spot_closes = ref.spot_market(start)
        scored = ref.scored_tcn()
        batch = batch_reference.run(
            scored[scored.index < end], prices, rates, start, end, spot_closes=spot_closes
        )
        columns = compare_ledgers(ledger, batch.ledger, LEDGER_COLUMNS + COUNT_COLUMNS)
        equity = db.frame(
            "SELECT day, sleeve_a, sleeve_b, product, cumulative FROM equity_daily ORDER BY day"
        )
        result = dict(
            db=str(path),
            session=session["session_id"],
            start=str(start),
            end=str(end),
            hours=int(len(ledger)),
            ledger=columns,
            sleeve_a_cumulative_app=float(ledger.net_return.sum()),
            sleeve_a_cumulative_reference=float(batch.ledger.net_return.sum()),
            product_cumulative_app=float(equity.cumulative.iloc[-1]) if len(equity) else None,
        )
        if "archived" in label:
            ok = len(ledger) == len(batch.ledger) and _passes(columns, TOL["P4"])
            result.update(status="PASS" if ok else "FAIL", tolerance=TOL["P4"])
        else:
            predictions = db.frame(
                "SELECT stamp, symbol, score FROM predictions ORDER BY stamp, symbol"
            )
            predictions["timestamp"] = pd.to_datetime(predictions.stamp, utc=True)
            archived = pd.read_parquet(
                ref.PREDICTIONS, columns=["timestamp", "symbol", "score_TCN_L24"]
            )
            archived = archived[
                archived.timestamp.between(predictions.timestamp.min(), predictions.timestamp.max())
            ]
            both = predictions.merge(
                archived, on=["timestamp", "symbol"], how="outer", indicator=True
            )
            matched = both[both._merge == "both"]
            corr = matched.groupby("timestamp").apply(
                lambda g: g.score.rank().corr(g.score_TCN_L24.rank())
            )
            weights = db.frame(
                "SELECT stamp, symbol, tcn_weight, momentum_weight, weight FROM signals "
                "WHERE weight IS NOT NULL AND weight != 0 AND COALESCE(applied, 1) = 1 ORDER BY stamp, symbol"
            )
            weights.insert(0, "timestamp", pd.to_datetime(weights.pop("stamp"), utc=True))
            result.update(
                status="REPORTED",
                criterion="differences reported; each must follow from the P2 score differences",
                scores=dict(
                    rows_app=int(len(predictions)),
                    only_app=int((both._merge == "left_only").sum()),
                    only_archive=int((both._merge == "right_only").sum()),
                    max_abs=float(np.abs(matched.score - matched.score_TCN_L24).max()),
                    min_rank_corr=float(corr.min()),
                    hours=int(len(corr)),
                ),
                weights=compare_blended(weights, batch.blended),
            )
        out[label] = result
    return out


# ---------------------------------------------------------------------- P6 + P7
def stage_p6_p7(ref: ModuleType) -> dict[str, dict[str, Any]]:
    from paper_trading.settings import Settings
    from paper_trading.strategy.trend import TrendEngine
    from quant import metrics as qmetrics

    settings = Settings()
    daily = TrendEngine.load([Path(d) for d in settings.archives.spot_1d], ref.END)
    trend = TrendEngine("2025-01-01").run(daily, ref.START, ref.END)
    recorded = pd.read_parquet(ref.EQUITY / "_work/daily_returns.parquet")
    recorded = recorded.set_index("date") if "date" in recorded else recorded
    p6_max, p6_nan = _max(trend.daily.net, recorded.B_trend)
    p6_days = _same_stamps(trend.daily.index, recorded.index)
    equity = pd.read_csv(ref.V1 / "daily_equity.csv", index_col=0, parse_dates=True)
    days = pd.DatetimeIndex(equity.index)
    days = days.tz_localize("UTC") if days.tz is None else days
    a = qmetrics.hourly_to_daily(ref.v1("ledger").net_return, days)
    product = qmetrics.product_daily(a, trend.daily.net.reindex(days), 0.669608, 0.330392)
    p7_max, p7_nan = _max(product, equity.causal_tcn_product_observed)
    p7_days = _same_stamps(trend.daily.index, days)
    m = qmetrics.summary_metrics(product, 10_000.0)
    return {
        "P6": dict(
            status="PASS" if p6_days and p6_max <= TOL["P6"] and not p6_nan else "FAIL",
            tolerance=TOL["P6"],
            days=int(len(trend.daily)),
            same_days=p6_days,
            max_abs=p6_max,
            nan_mismatch=p6_nan,
        ),
        "P7": dict(
            status="PASS" if p7_days and p7_max <= TOL["P7"] and not p7_nan else "FAIL",
            tolerance=TOL["P7"],
            days=int(len(product)),
            same_days=p7_days,
            max_abs=p7_max,
            nan_mismatch=p7_nan,
            sleeve_a_max_abs=_max(a, equity.causal_tcn_sleeve_observed)[0],
            product_cumulative=float(product.sum()),
            metrics={
                k: (None if v is None else float(v))
                for k, v in m.items()
                if isinstance(v, (int, float, type(None)))
            },
        ),
    }


def run(
    stages: Sequence[str],
    out: Path | str,
    archive_db: Path | str | None = None,
    model_db: Path | str | None = None,
) -> dict[str, Any]:
    from paper_trading import shared_code

    ref = _reference()
    out = Path(out)
    report = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "shared_code": shared_code.report(),
        "tolerances": TOL,
        "stages": {},
    }
    timings = {}
    if out.is_file():  # re-running some stages updates them in an existing report
        previous = json.loads(out.read_text(encoding="utf-8"))
        if previous.get("shared_code") != report["shared_code"]:
            raise SystemExit(
                f"{out} was written by another version of the strategy code; use a new --out"
            )
        report["stages"], timings = previous.get("stages", {}), previous.get("seconds", {})
        report["history"] = previous.get("history", []) + [
            {"generated_at": previous.get("generated_at"), "stages_rerun_now": list(stages)}
        ]
    for stage in stages:
        t0 = time.monotonic()
        if stage == "P1P2":
            report["stages"].update(stage_p1_p2(ref))
        elif stage == "P3P4":
            report["stages"].update(stage_p3_p4(ref))
        elif stage == "P5":
            report["stages"].update(stage_p5(ref, archive_db, model_db))
        elif stage == "P6P7":
            report["stages"].update(stage_p6_p7(ref))
        else:
            raise SystemExit(f"Unknown stage {stage}")
        timings[stage] = round(time.monotonic() - t0, 1)
        print(f"{stage} done in {timings[stage]} s", flush=True)
    report["seconds"] = timings
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    summary = {k: v.get("status") for k, v in report["stages"].items()}
    print(json.dumps(summary, indent=2))
    return report
