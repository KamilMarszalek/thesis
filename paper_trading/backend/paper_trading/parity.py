"""Backtest / live parity (stages P1-P7 of docs/IMPLEMENTATION_PLAN.md section 4).

Compares the application's components with the frozen research artefacts of
TCN_L24_CAUSAL_EXECUTION_V1 using the tolerances declared before implementation, and writes the
evidence as JSON. Read-only with respect to the research data: it only reads archives and
artefacts, and writes to the output path given.

  python -m paper_trading parity --out ../docs/evidence/parity.json \
      [--archive-db ../var/replay/replay_2026-10_archive.sqlite3] \
      [--model-db ../var/replay/replay_2026-10_model.sqlite3] [--stages P1,P2,P3P4,P5,P6P7]
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

TOL = {"P1": "bitwise float32", "P2_abs": 1e-4, "P2_rank_corr": 0.9999, "P3": 1e-12, "P4": 1e-12, "P6": 1e-12, "P7": 1e-12}
SAMPLE_DAYS = ["2026-01-15", "2026-02-10", "2026-03-20", "2026-04-05", "2026-05-25", "2026-06-30", "2026-07-14",
               "2026-08-08", "2026-09-17", "2026-10-29"]
LEDGER_COLUMNS = ["price", "funding", "cost", "traded", "alpha", "gross", "net", "net_return", "tracking_error",
                  "funding_unknown_gross", "cash"]
COUNT_COLUMNS = ["longs", "shorts", "filled_orders", "blocked_orders"]


def _reference():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests import reference

    if not reference.available():
        raise SystemExit("Research archives are not available on this machine; parity cannot run.")
    return reference


def _max(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both = np.isfinite(a) & np.isfinite(b)
    nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
    return (float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0), nan_mismatch


# ---------------------------------------------------------------------- P1 + P2 (sampled days)
def stage_p1_p2(ref, days=SAMPLE_DAYS):
    from paper_trading.market.sources import DirectoryMarketData
    from paper_trading.model.package import build_model, load_package
    from paper_trading.settings import Settings
    from paper_trading.strategy.features import FeaturePipeline
    from paper_trading.strategy.prediction import PRED, PredictionEngine

    settings = Settings()
    package = load_package(settings.model_package)
    pipeline = FeaturePipeline(DirectoryMarketData(settings.archives), package.manifest)
    engine = PredictionEngine(build_model(package, threads=1), package.manifest)
    data = ref.MAIN / "data/processed/tcn_l24_final"
    rows = pd.read_parquet(data / "final_rows.parquet", columns=["timestamp", "symbol", "input_ready"])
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
            batch.origins[["timestamp", "symbol"]].reset_index(drop=True))
        same_ready = same_origins and bool((expected_rows.input_ready.to_numpy() == batch.origins.ready.to_numpy()).all())
        expected = values[windows[sel[rows.loc[sel].input_ready.to_numpy()]]] if same_ready else None
        bitwise = bool(same_ready and expected.shape == batch.x.shape
                       and np.array_equal(expected.view(np.uint32), batch.x.view(np.uint32)))
        p1.append(dict(day=day, origins=int(len(batch.origins)), ready=int(batch.origins.ready.sum()),
                       origins_equal=bool(same_origins), ready_equal=same_ready, tensors_bitwise=bitwise,
                       seconds=round(time.monotonic() - t0, 1)))
        scored = engine.score(batch)
        day_archive = archived.loc[archived.timestamp.isin(hours)]
        both = scored.merge(day_archive, on=["timestamp", "symbol"], how="outer", indicator=True)
        matched = both[both._merge == "both"]
        diff = np.abs(matched[PRED] - matched.score_TCN_L24)
        corr = matched.groupby("timestamp").apply(lambda g: g[PRED].rank().corr(g.score_TCN_L24.rank()))
        p2.append(dict(day=day, rows=int(len(scored)), only_app=int((both._merge == "left_only").sum()),
                       only_archive=int((both._merge == "right_only").sum()), max_abs=float(diff.max()),
                       min_rank_corr=float(corr.min())))
    p1_pass = all(r["tensors_bitwise"] for r in p1)
    p2_pass = all(r["only_app"] == 0 and r["only_archive"] == 0 and r["max_abs"] <= TOL["P2_abs"]
                  and r["min_rank_corr"] >= TOL["P2_rank_corr"] for r in p2)
    return {
        "P1": dict(status="PASS" if p1_pass else "FAIL", scope=f"{len(days)} sampled days x 24 h", tolerance=TOL["P1"], days=p1),
        "P2": dict(status="PASS" if p2_pass else "FAIL", scope=f"{len(days)} sampled days x 24 h",
                   tolerance={"max_abs": TOL["P2_abs"], "min_rank_corr": TOL["P2_rank_corr"]},
                   max_abs=max(r["max_abs"] for r in p2), min_rank_corr=min(r["min_rank_corr"] for r in p2), days=p2,
                   device=f"cpu, torch threads 1 (archive scored on CUDA)"),
    }


# ---------------------------------------------------------------------- P3 + P4 (full period, hour by hour)
def stage_p3_p4(ref):
    from research.tcn_l24_final_2026 import causal_execution as causal

    from paper_trading.strategy.book import PaperBook
    from paper_trading.strategy.signals import PortfolioEngine, SignalEngine

    t0 = time.monotonic()
    scored = ref.scored_tcn()
    prices, rates = ref.market()
    events = causal.CausalFundingEvents(rates)
    blended_ref = ref.v1("blended")
    target_ref = ref.v1("target")
    ledger_ref = ref.v1("ledger")
    signals, portfolio = SignalEngine(ref.START), PortfolioEngine(ref.START)
    book = PaperBook(sorted(blended_ref.symbol.unique()))
    blends = []
    for stamp, group in scored.groupby(level=0, sort=True):
        if not stamp + pd.Timedelta(hours=1) < ref.END:
            continue
        signals.add_scores(stamp, group.reset_index(drop=True))
        if stamp >= ref.START:
            decision = signals.decide(stamp, prices.loc[[stamp]] if stamp in prices.index else prices.iloc[:0])
            portfolio.add(stamp, decision.blended)
            if len(decision.blended):
                blends.append(decision.blended)
    mine = pd.concat(blends, ignore_index=True).sort_values(["timestamp", "symbol"], ignore_index=True)
    theirs = blended_ref.sort_values(["timestamp", "symbol"], ignore_index=True)
    keys_equal = mine[["timestamp", "symbol"]].equals(theirs[["timestamp", "symbol"]])
    p3 = {c: dict(zip(("max_abs", "nan_mismatch"), _max(mine[c], theirs[c])),
                  bitwise=bool(np.array_equal(mine[c].to_numpy(), theirs[c].to_numpy())))
          for c in ("w_x7", "w_b3", "weight")} if keys_equal else {}
    rows, target_diff = [], 0.0
    for stamp in ref.GRID:
        desired = portfolio.target_row(stamp)
        expected = target_ref.loc[stamp]
        target_diff = max(target_diff, float(np.abs(desired.reindex(expected.index, fill_value=0.0).to_numpy()
                                                    - expected.to_numpy()).max()))
        rows.append(book.step(stamp, desired, prices.loc[stamp], events).row)
    ledger = pd.DataFrame(rows).set_index("timestamp")
    p4 = {}
    for column in ledger_ref.columns:
        a, b = ledger[column].to_numpy(dtype=float), ledger_ref[column].to_numpy(dtype=float)
        worst, nan_mismatch = _max(a, b)
        p4[column] = dict(max_abs=worst, nan_mismatch=nan_mismatch, bitwise=bool(np.array_equal(a, b, equal_nan=True)))
    p3_pass = keys_equal and all(v["max_abs"] <= TOL["P3"] and v["nan_mismatch"] == 0 for v in p3.values())
    p4_pass = target_diff <= TOL["P4"] and all(v["max_abs"] <= TOL["P4"] and v["nan_mismatch"] == 0 for v in p4.values())
    return {
        "P3": dict(status="PASS" if p3_pass else "FAIL", scope="2026-01-01 .. 2026-10-31, every decision hour",
                   tolerance=TOL["P3"], rows=int(len(mine)), reference_rows=int(len(theirs)), keys_equal=bool(keys_equal),
                   columns=p3),
        "P4": dict(status="PASS" if p4_pass else "FAIL", scope="2026-01-01 .. 2026-10-31, every book row",
                   tolerance=TOL["P4"], target_max_abs=target_diff, hours=int(len(ledger)), columns=p4,
                   seconds=round(time.monotonic() - t0, 1)),
    }


# ---------------------------------------------------------------------- P5 (application replays)
def _simulate(ref, start, end):
    from research.tcn_l24_final_2026 import causal_execution as causal

    scored = ref.scored_tcn()
    prices, rates = ref.market()
    return causal.simulate(scored[scored.index >= start - pd.Timedelta(hours=73)], prices,
                           causal.CausalFundingEvents(rates), start, end)


def _db(path):
    from paper_trading.storage.db import Database

    return Database(path, readonly=True)


def stage_p5(ref, archive_db=None, model_db=None):
    out = {}
    for label, path in (("P5a_archived_scores", archive_db), ("P5b_model_scores", model_db)):
        if not path:
            continue
        db = _db(path)
        session = db.one("SELECT * FROM sessions")
        start = pd.Timestamp(session["start_hour"])
        ledger = db.frame("SELECT * FROM ledger ORDER BY stamp")
        end = pd.Timestamp(ledger.stamp.iloc[-1]) + pd.Timedelta(hours=1)
        sim = _simulate(ref, start, end)
        book = sim.book.ledger
        columns = {c: dict(zip(("max_abs", "nan_mismatch"), _max(ledger[c], book[c]))) for c in LEDGER_COLUMNS}
        counts = {c: int((ledger[c].to_numpy() != book[c].to_numpy()).sum()) for c in COUNT_COLUMNS}
        equity = db.frame("SELECT day, sleeve_a, sleeve_b, product, cumulative FROM equity_daily ORDER BY day")
        sim_a = book.net_return.groupby(book.index.floor("D")).sum()
        result = dict(db=str(path), session=session["session_id"], start=str(start), end=str(end), hours=int(len(ledger)),
                      ledger=columns, count_rows_differing=counts,
                      sleeve_a_cumulative_app=float(ledger.net_return.sum()), sleeve_a_cumulative_research=float(sim_a.sum()),
                      product_cumulative_app=float(equity.cumulative.iloc[-1]) if len(equity) else None)
        if "archived" in label:
            ok = all(v["max_abs"] <= TOL["P4"] and v["nan_mismatch"] == 0 for v in columns.values()) and not any(counts.values())
            result["status"] = "PASS" if ok else "FAIL"
            result["tolerance"] = TOL["P4"]
        else:
            predictions = db.frame("SELECT stamp, symbol, score FROM predictions ORDER BY stamp, symbol")
            predictions["timestamp"] = pd.to_datetime(predictions.stamp, utc=True)
            archived = pd.read_parquet(ref.PREDICTIONS, columns=["timestamp", "symbol", "score_TCN_L24"])
            archived = archived[archived.timestamp.between(predictions.timestamp.min(), predictions.timestamp.max())]
            both = predictions.merge(archived, on=["timestamp", "symbol"], how="outer", indicator=True)
            matched = both[both._merge == "both"]
            corr = matched.groupby("timestamp").apply(lambda g: g.score.rank().corr(g.score_TCN_L24.rank()))
            weights = db.frame("SELECT stamp, symbol, weight FROM signals WHERE weight IS NOT NULL ORDER BY stamp, symbol")
            weights["timestamp"] = pd.to_datetime(weights.stamp, utc=True)
            # The app also decides at the last stamp (end - 1h), for a book row after the replay;
            # `simulate` excludes it by construction. Compare the common stamps only.
            last = weights.timestamp == end - pd.Timedelta(hours=1)
            result["decisions_at_last_stamp_excluded"] = int(last.sum())
            weights = weights.loc[~last]
            blended = sim.decisions.blended
            w = weights.merge(blended[["timestamp", "symbol", "weight"]], on=["timestamp", "symbol"], how="outer",
                              suffixes=("_app", "_research"), indicator=True)
            wm = w[w._merge == "both"]
            result.update(
                status="REPORTED",
                criterion="differences reported; each must follow from the P2 score differences",
                scores=dict(rows_app=int(len(predictions)), only_app=int((both._merge == "left_only").sum()),
                            only_archive=int((both._merge == "right_only").sum()),
                            max_abs=float(np.abs(matched.score - matched.score_TCN_L24).max()),
                            min_rank_corr=float(corr.min()), hours=int(len(corr))),
                weights=dict(rows_app=int((w._merge != "right_only").sum()), rows_research=int((w._merge != "left_only").sum()),
                             only_app=int((w._merge == "left_only").sum()), only_research=int((w._merge == "right_only").sum()),
                             max_abs=float(np.abs(wm.weight_app - wm.weight_research).max()) if len(wm) else None,
                             sign_flips=int((np.sign(wm.weight_app) != np.sign(wm.weight_research)).sum())),
            )
        out[label] = result
    return out


# ---------------------------------------------------------------------- P6 + P7
def stage_p6_p7(ref):
    from paper_trading.settings import Settings
    from paper_trading.strategy import accounting
    from paper_trading.strategy.trend import TrendEngine

    settings = Settings()
    daily = TrendEngine.load([Path(d) for d in settings.archives.spot_1d], ref.END)
    trend = TrendEngine("2025-01-01").run(daily, ref.START, ref.END)
    recorded = pd.read_parquet(ref.EQUITY / "_work/daily_returns.parquet")
    recorded = recorded.set_index("date") if "date" in recorded else recorded
    p6_max, p6_nan = _max(trend.daily.net, recorded.B_trend)
    equity = pd.read_csv(ref.V1 / "daily_equity.csv", index_col=0, parse_dates=True)
    days = pd.DatetimeIndex(equity.index, tz="UTC") if equity.index.tz is None else equity.index
    a = accounting.sleeve_a_daily(ref.v1("ledger").net_return, days)
    product = accounting.product_daily(a, trend.daily.net.reindex(days), 0.669608, 0.330392)
    p7_max, p7_nan = _max(product, equity.causal_tcn_product_observed)
    m = accounting.metrics(product, 10_000.0)
    return {
        "P6": dict(status="PASS" if p6_max <= TOL["P6"] and not p6_nan else "FAIL", tolerance=TOL["P6"], days=int(len(trend.daily)),
                   max_abs=p6_max, nan_mismatch=p6_nan),
        "P7": dict(status="PASS" if p7_max <= TOL["P7"] and not p7_nan else "FAIL", tolerance=TOL["P7"], days=int(len(product)),
                   max_abs=p7_max, nan_mismatch=p7_nan, sleeve_a_max_abs=_max(a, equity.causal_tcn_sleeve_observed)[0],
                   product_cumulative=float(product.sum()), metrics={k: (None if v is None else float(v)) for k, v in m.items()
                                                                     if isinstance(v, (int, float, type(None)))}),
    }


def run(stages, out, archive_db=None, model_db=None):
    ref = _reference()
    from paper_trading import vendor

    out = Path(out)
    report = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "python": platform.python_version(),
              "numpy": np.__version__, "pandas": pd.__version__, "vendor": vendor.verify(), "tolerances": TOL, "stages": {}}
    timings = {}
    if out.is_file():  # re-running some stages updates them in an existing report
        previous = json.loads(out.read_text(encoding="utf-8"))
        report["stages"], timings = previous.get("stages", {}), previous.get("seconds", {})
        report["history"] = previous.get("history", []) + [{"generated_at": previous.get("generated_at"),
                                                            "stages_rerun_now": list(stages)}]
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
