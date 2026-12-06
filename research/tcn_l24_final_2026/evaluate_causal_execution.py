"""Run the paired 2026 execution audit and write a new, exclusive artifact directory."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
from pandas.testing import assert_frame_equal

from research.tcn_l24_final_2026 import backtest as frozen
from research.tcn_l24_final_2026 import causal_execution as causal
from research.xsec import (
    blend,
    bookprobe,
    deployment,
    economics,
    funding_events,
    futures,
    holdout,
    magnitude,
    persistence,
    sizing,
    slow,
    tracking,
)
from research.xsec.economics import MIN_EXECUTABLE

HOUR = causal.HOUR
START, END = frozen.START, frozen.END
GRID = pd.date_range(START, END, freq="h", inclusive="left", name="timestamp").as_unit("ns")
BOOK_BUDGET = causal.BOOK_BUDGET
EPSILON = causal.EPSILON
CUTS = ["2026-02-01T00:00Z", "2026-09-01T00:00Z", "2026-10-28T00:30Z", "2026-10-31T23:00Z"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hashes(expected):
    for path, digest in expected.items():
        if frozen.sha(path) != digest:
            raise ValueError(f"Frozen input differs from its manifest: {path}")


def bindings():
    manifest = read_json(frozen.OUT / "MANIFEST.json")
    local = {
        root / row["path"]: row["sha256"]
        for group, root in (
            ("report_files", frozen.OUT),
            ("adapter_code", frozen.MAIN),
            ("processed_data", frozen.MAIN),
        )
        for row in manifest[group]
    }
    snapshot = read_json(frozen.OUT / "_work/protected_snapshot_before.json")
    expected = {**local, **{Path(path): digest for path, digest in snapshot.items()}}
    check_hashes(expected)
    return expected


def evaluation_inputs(symbols):
    modules = (
        causal,
        frozen,
        blend,
        bookprobe,
        deployment,
        economics,
        funding_events,
        futures,
        holdout,
        magnitude,
        persistence,
        sizing,
        slow,
        tracking,
    )
    recorded = [
        Path(__file__),
        *(Path(module.__file__) for module in modules),
        frozen.WT / "forward/run_forward.py",
        frozen.MAIN / "artifacts/final0/final_model.json",
        frozen.MAIN / "data/processed/holdout1/warmup_features.parquet",
        frozen.MAIN / "data/processed/holdout1/features.parquet",
        frozen.F1 / "panel_2026-10-01.parquet",
        frozen.WT / "artifacts/forward_monthly_score_builder0/scores/2026-10/features.parquet",
    ]
    raw = [
        directory / f"{symbol}.parquet"
        for directory in frozen.PERP + frozen.FUND
        for symbol in symbols
        if (directory / f"{symbol}.parquet").is_file()
    ]
    return {str(path): frozen.sha(path) for path in recorded + raw}


def worktree_heads():
    report = subprocess.check_output(
        ["git", "-C", str(frozen.MAIN), "worktree", "list", "--porcelain"], text=True
    )
    heads = {}
    for block in report.strip().split("\n\n"):
        metadata = dict(line.split(" ", 1) for line in block.splitlines() if " " in line)
        if "HEAD" in metadata:
            heads[Path(metadata["worktree"])] = metadata["HEAD"]
    return {str(path): heads[path] for path in (frozen.MAIN, frozen.WT)}


def scored_inputs():
    panel = frozen.panel()
    model = read_json(frozen.MAIN / "artifacts/final0/final_model.json")
    ranked = model["ranked_features"]
    ridge = deployment.score_eligible(panel, ranked).copy()
    ridge[causal.PRED] = ridge[ranked].to_numpy(dtype="float64") @ np.asarray(
        model["coefficients"], dtype="float64"
    ) + float(model["intercept"])
    tp = pd.read_parquet(
        frozen.OUT / "tcn_2026_predictions.parquet",
        columns=["timestamp", "symbol", "score_TCN_L24"],
    )
    tcn = (
        tp.rename(columns={"score_TCN_L24": causal.PRED})
        .merge(
            panel.reset_index()[["timestamp", "symbol", "return_168h_rank"]],
            on=["timestamp", "symbol"],
            how="left",
            validate="one_to_one",
        )
        .set_index("timestamp")
        .sort_index(kind="mergesort")
        .dropna(subset=["return_168h_rank"])
    )
    return {"tcn": tcn, "ridge": ridge[["symbol", causal.PRED, "return_168h_rank"]]}


def observations(sources, symbol, columns, start=None):
    paths = [source / f"{symbol}.parquet" for source in sources]
    parts = [pd.read_parquet(path, columns=columns) for path in paths if path.is_file()]
    if not parts:
        return None
    frame = pd.concat(parts)
    # Source priority is fixed by the original source list. Stable sorting makes duplicate
    # resolution independent of how many observations occur later in the archive.
    frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
    frame = frame[frame.index < END]
    return frame if start is None else frame[frame.index >= start]


def market_inputs(symbols, legacy_market):
    prices, legacy_prices, funding = {}, {}, {}
    for symbol in symbols:
        bars = observations(frozen.PERP, symbol, ["open", "high", "low", "close"], START)
        if bars is not None and len(bars):
            bars = futures.on_hourly_grid(bars, START, END)
            prices[symbol] = bars.close.reindex(GRID)
        historical = legacy_market.price(symbol)
        if historical is not None:
            legacy_prices[symbol] = historical.reindex(GRID)
        rates = observations(frozen.FUND, symbol, ["last_funding_rate", "funding_interval_hours"])
        if rates is not None:
            funding[symbol] = rates
    return pd.DataFrame(prices, index=GRID), pd.DataFrame(legacy_prices, index=GRID), funding


def legacy_funding(book, events):
    carried = book.weights.shift(1, fill_value=0).to_numpy()
    paid, extra = funding_events.canonical_funding(
        carried, book.target.index, book.target.columns, events
    )
    ledger = book.ledger.assign(funding=paid)
    ledger["net_return"] = ledger.price + ledger.funding + ledger.cost
    ledger["funding_unknown_gross"] = np.where(extra["known"], 0.0, np.abs(carried)).sum(axis=1)
    return ledger


def legacy_replay(blended, prices, events):
    columns = sorted(blended.symbol.unique())
    grid = GRID[GRID >= blended.timestamp.min()]
    target = tracking.desired_portfolio(blended[blended.weight != 0], grid)
    target = target.reindex(columns=columns, fill_value=0.0)
    raw = prices.reindex(index=grid, columns=columns)
    ledger, weights, _ = bookprobe.replay(target, raw, raw * 0, BOOK_BUDGET)
    mark = raw.ffill()
    previous_qty = (weights / mark).fillna(0.0).shift(1, fill_value=0)
    pre = (mark * previous_qty).fillna(0.0)
    fills = weights - pre
    blocked = (target - pre.where(raw.notna(), 0.0)).where(raw.isna(), 0.0)
    out = causal.Replay(ledger, target, weights, fills, blocked)
    out.ledger = legacy_funding(out, events)
    out.ledger["filled_orders"] = (fills.abs() > EPSILON).sum(axis=1)
    out.ledger["forced_orders"] = ((fills.abs() > EPSILON) & raw.isna()).sum(axis=1)
    out.ledger["blocked_orders"] = (blocked.abs() > EPSILON).sum(axis=1)
    np.testing.assert_allclose(fills.abs().sum(axis=1), out.ledger.traded, atol=1e-14, rtol=0)
    return out


def qualified_with_legacy_rules(persistent, prices, market, *, require_entry):
    keep = np.zeros(len(persistent), dtype=bool)
    for symbol, positions in persistent.groupby("symbol", sort=False).indices.items():
        if symbol in prices and market.funding(symbol) is not None:
            times = persistent.index[positions]
            valid = prices[symbol].reindex(times).notna().to_numpy()
            if require_entry:
                valid = valid & prices[symbol].reindex(times + HOUR).notna().to_numpy()
            keep[positions] = valid
    live = persistent.iloc[keep]
    return live[live.groupby(level=0).symbol.transform("size") >= MIN_EXECUTABLE]


def verify_legacy(tag, decisions, book):
    work = frozen.OUT / "_work"
    name = "ridge_harness" if tag == "ridge" else tag
    blend = pd.read_parquet(work / f"blended_{name}.parquet")
    ledger = pd.read_parquet(work / f"ledger_{name}.parquet").set_index("timestamp")
    ledger.index = ledger.index.as_unit("ns")
    assert_frame_equal(blend, decisions.blended, check_dtype=False, atol=1e-12, rtol=0)
    assert_frame_equal(ledger, book.ledger[ledger.columns], check_dtype=False, atol=1e-12, rtol=0)
    return {
        "blended_rows": len(blend),
        "ledger_rows": len(ledger),
        "max_abs_ledger_delta": float((ledger - book.ledger[ledger.columns]).abs().max().max()),
    }


def compare_prefix(full, other, cutoff):
    for name in ("persistent", "strength", "eligible", "selection", "sized", "b3", "blended"):
        a, b = (getattr(run.decisions, name) for run in (full, other))
        a = a[(a.timestamp if "timestamp" in a else a.index) + HOUR <= cutoff]
        b = b[(b.timestamp if "timestamp" in b else b.index) + HOUR <= cutoff]
        if name == "strength":
            a, b = a.align(b, axis=1)
        assert_frame_equal(
            a.reset_index(drop=True),
            b.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
            obj=name,
        )
        if name in ("persistent", "eligible", "strength"):
            pd.testing.assert_index_equal(a.index, b.index, exact=False)
    for name in ("target", "weights", "fills", "blocked", "ledger"):
        a, b = (getattr(run.book, name) for run in (full, other))
        a = a[a.index + causal.CLOSE_OFFSET <= cutoff]
        b = b[b.index + causal.CLOSE_OFFSET <= cutoff]
        if name != "ledger":
            a, b = a.align(b, axis=1, fill_value=0.0)
        assert_frame_equal(
            a, b, check_dtype=False, check_exact=name == "target", atol=1e-12, rtol=0, obj=name
        )


def prefix_checks(scored, prices, rates, full):
    evidence = []
    full_ranks = persistence.cross_sectional_rank(scored, causal.PRED)
    for text in CUTS:
        cutoff = pd.Timestamp(text)
        seen = scored.index + HOUR <= cutoff
        printed = prices.index + causal.CLOSE_OFFSET <= cutoff
        past_funding = {s: frame[frame.index <= cutoff] for s, frame in rates.items()}
        prefix = causal.simulate(
            scored[seen],
            prices[printed],
            causal.CausalFundingEvents(past_funding),
            START,
            END,
            as_of=cutoff,
        )
        compare_prefix(full, prefix, cutoff)
        changed_scores = scored.copy()
        changed_scores.loc[~seen, causal.PRED] *= -100
        changed_scores.loc[~seen, "return_168h_rank"] *= -1
        for scenario in (scored[seen], changed_scores):
            ranks = persistence.cross_sectional_rank(scenario, causal.PRED)
            assert_frame_equal(
                full_ranks.loc[full_ranks.index + HOUR <= cutoff],
                ranks.loc[ranks.index + HOUR <= cutoff],
                check_exact=True,
            )
        changed_prices = prices.copy()
        changed_prices.loc[~printed, changed_prices.columns[::2]] = np.nan
        changed_prices.loc[~printed, changed_prices.columns[1::2]] *= 2
        changed_rates = {}
        for i, (symbol, frame) in enumerate(rates.items()):
            if i % 2:
                changed_rates[symbol] = past_funding[symbol]
            else:
                changed = frame.copy()
                changed.loc[frame.index > cutoff, "last_funding_rate"] *= -50
                changed.loc[frame.index > cutoff, "funding_interval_hours"] = 1
                changed_rates[symbol] = changed
        mutated = causal.simulate(
            changed_scores, changed_prices, causal.CausalFundingEvents(changed_rates), START, END
        )
        compare_prefix(full, mutated, cutoff)
        evidence.append(
            {
                "cutoff_utc": cutoff.isoformat(),
                "cases": ["truncated", "mutated"],
                "ledger_hours": len(prefix.book.ledger),
                "eligible_rows": len(prefix.decisions.eligible),
                "blended_rows": len(prefix.decisions.blended),
                "status": "PASS",
            }
        )
        print(f"  prefix {cutoff}: PASS", flush=True)
    return evidence


def daily(returns):
    return returns.resample("D").sum().reindex(GRID[::24], fill_value=0.0).rename_axis("date")


def metrics(returns):
    result = frozen.metrics(returns)
    fixed = 1 + returns.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.r_[1.0, fixed])[1:]
    downside = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
    result.update(
        cagr_fixed=float(fixed[-1] ** (365 / len(returns)) - 1),
        sortino=float(returns.mean() * np.sqrt(365) / downside),
        max_dd_fixed_relative=float((fixed / peak - 1).min()),
    )
    return result


def trading_metrics(decisions, book):
    ledger = book.ledger
    support = np.sign(book.weights.where(book.weights.abs() > EPSILON, 0.0))
    target_support = np.sign(book.target.where(book.target.abs() > EPSILON, 0.0))
    y = decisions.eligible.groupby(level=0).size().reindex(GRID, fill_value=0)
    last = book.weights.iloc[-1]
    return dict(
        executed_orders=int(ledger.filled_orders.sum()),
        blocked_orders=int(ledger.blocked_orders.sum()),
        forced_orders=int(ledger.get("forced_orders", pd.Series(0, index=ledger.index)).sum()),
        traded=float(ledger.traded.sum()),
        annual_turnover=float(ledger.traded.sum() * 365 / 304),
        fees=float(ledger.cost.sum()),
        funding=float(ledger.funding.sum()),
        price_pnl=float(ledger.price.sum()),
        mean_gross=float(ledger.gross.mean()),
        mean_net=float(ledger.net.mean()),
        last_gross=float(last.abs().sum()),
        last_net=float(last.sum()),
        last_names=int((last.abs() > EPSILON).sum()),
        held_names=int((support != 0).any().sum()),
        stale_hours=int(
            (ledger.get("stale_gross", pd.Series(0, index=ledger.index)) > EPSILON).sum()
        ),
        funding_unknown_hours=int((ledger.funding_unknown_gross > EPSILON).sum()),
        funding_unknown_gross_hours=float(ledger.funding_unknown_gross.sum()),
        eligible_rows=int(y.sum()),
        eligible_symbols=int(decisions.eligible.symbol.nunique()),
        mean_eligible_per_bar=float(y.mean()),
        valid_decision_hours=int((y > 0).sum()),
        held_composition_changes=int(support.ne(support.shift(fill_value=0)).any(axis=1).sum()),
        target_composition_changes=int(
            target_support.ne(target_support.shift(fill_value=0)).any(axis=1).sum()
        ),
        mean_target_tracking_l1=float(ledger.tracking_error.mean()),
        p95_tracking_l1=float(ledger.tracking_error.quantile(0.95)),
    )


def weight_deltas(old, new):
    result = {}
    for field in ("target", "weights"):
        a, b = getattr(old, field).align(getattr(new, field), fill_value=0.0)
        diff = (a - b).abs()
        l1 = diff.sum(axis=1)
        sa, sb = [np.sign(x.where(x.abs() > EPSILON, 0.0)) for x in (a, b)]
        result[field] = dict(
            hours=int((l1 > EPSILON).sum()),
            mean_l1=float(l1.mean()),
            max_l1=float(l1.max()),
            max_symbol=float(diff.max().max()),
            support_hours=int(sa.ne(sb).any(axis=1).sum()),
        )
    return result


def stage_result(decisions, ledger):
    return {
        "eligible_rows": len(decisions.eligible),
        "blended_rows": len(decisions.blended),
        **{
            name: float(ledger[name].sum())
            for name in ("net_return", "price", "funding", "cost", "forced_traded", "traded")
        },
    }


def run_arm(tag, scored, prices, old_prices, rates, market, old_events):
    pp, ss = causal.decision_inputs(scored, START, tie_order=False)
    old = causal.portfolios(pp, ss, frozen.executable(pp, market))
    old_book = legacy_replay(old.blended, old_prices, old_events)
    replication = verify_legacy(tag, old, old_book)

    # Sequential counterfactuals for attribution. Only the final stage defines V1.
    stages = {"frozen": stage_result(old, old_book.ledger)}
    pp, ss = causal.decision_inputs(scored[scored.index + HOUR < END], START)
    tie = causal.portfolios(
        pp, ss, qualified_with_legacy_rules(pp, old_prices, market, require_entry=True)
    )
    stages["stable_ties"] = stage_result(
        tie, legacy_replay(tie.blended, old_prices, old_events).ledger
    )
    price_only = causal.portfolios(
        pp, ss, qualified_with_legacy_rules(pp, old_prices, market, require_entry=False)
    )
    stages["remove_future_close"] = stage_result(
        price_only, legacy_replay(price_only.blended, old_prices, old_events).ledger
    )
    new = causal.simulate(scored, prices, causal.CausalFundingEvents(rates), START, END)
    legacy_on_new = legacy_replay(new.decisions.blended, prices, old_events)
    stages["remove_funding_gate_and_stabilize_sources"] = stage_result(
        new.decisions, legacy_on_new.ledger
    )
    stages["carry_unpriced_positions"] = stage_result(
        new.decisions, legacy_funding(new.book, old_events)
    )
    stages["causal_funding"] = stage_result(new.decisions, new.book.ledger)
    print(
        f"{tag}: archived ledger and blended weights reproduced, running prefix checks", flush=True
    )
    evidence = prefix_checks(scored, prices, rates, new)
    rep = {
        "legacy_replication": replication,
        "prefix": evidence,
        "stages": stages,
        "original": trading_metrics(old, old_book),
        "causal": trading_metrics(new.decisions, new.book),
        "weight_deltas": weight_deltas(old_book, new.book),
    }
    return old, old_book, new, rep


def write_book(directory, decisions, book):
    directory.mkdir()
    decisions.eligible.to_parquet(directory / "eligible.parquet")
    decisions.selection.to_parquet(directory / "quintiles.parquet", index=False)
    decisions.blended.to_parquet(directory / "blended.parquet", index=False)
    for name in ("ledger", "target", "weights", "fills", "blocked"):
        getattr(book, name).to_parquet(directory / f"{name}.parquet")


def write_daily_comparison(out, summary, ledgers):
    original = pd.read_parquet(frozen.OUT / "_work/daily_returns.parquet").set_index("date")
    original.index = original.index.as_unit("ns")
    equity = original[["B_trend", "product_ridge_authoritative"]].copy()
    completeness = {}
    summary["daily_metrics"] = {}
    summary["return_basis"] = (
        "Observed-settlement subtotal: price plus fees plus recorded funding. "
        "Missing funding remains unknown. See the daily funding completeness fields."
    )
    for name, books in ledgers.items():
        for variant, ledger in books.items():
            prefix = f"{variant}_{name}"
            sleeve = daily(ledger.net_return)
            equity[f"{prefix}_sleeve_observed"] = sleeve
            equity[f"{prefix}_product_observed"] = frozen.WA * sleeve + frozen.WB * equity.B_trend
            complete = ledger.get("funding_complete", ledger.funding_unknown_gross <= EPSILON)
            coverage = complete.resample("D").sum().reindex(equity.index, fill_value=0)
            completeness[f"{prefix}_funding_complete_hours"] = coverage
            completeness[f"{prefix}_sleeve_return_funding_complete"] = sleeve.where(coverage == 24)
        baseline = original.product_tcn if name == "tcn" else original.product_ridge_harness
        np.testing.assert_allclose(
            equity[f"original_{name}_product_observed"], baseline, atol=1e-12, rtol=0
        )
    for column in list(equity):
        summary["daily_metrics"][column] = metrics(equity[column])
        equity[f"{column}_fixed_usd"] = 10000 * (1 + equity[column].cumsum())
        equity[f"{column}_hypothetical_usd"] = 10000 * (1 + equity[column]).cumprod()
    for name in ledgers:
        for kind in ("sleeve", "product"):
            gap = (
                equity[f"causal_{name}_{kind}_observed_fixed_usd"]
                - equity[f"original_{name}_{kind}_observed_fixed_usd"]
            )
            equity[f"delta_{name}_{kind}_observed_fixed_usd"] = gap
            summary["arms"][name][f"{kind}_equity_delta_usd"] = dict(
                end=float(gap.iloc[-1]),
                max_abs=float(gap.abs().max()),
                max_abs_date=str(gap.abs().idxmax().date()),
            )
    equity.assign(**completeness).to_csv(out / "daily_equity.csv")
    (out / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=frozen.MAIN / "artifacts" / causal.VARIANT)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    checked = bindings()
    heads = worktree_heads()
    scored = scored_inputs()
    market = frozen.Market(frozen.PERP, frozen.FUND, END)
    old_events = frozen.MergedEvents(frozen.FUND, END)
    symbols = sorted(set().union(*(set(frame.symbol) for frame in scored.values())))
    inputs = evaluation_inputs(symbols)
    prices, old_prices, rates = market_inputs(symbols, market)
    result = {}
    for name, model in scored.items():
        print(f"Evaluating {name}", flush=True)
        result[name] = run_arm(name, model, prices, old_prices, rates, market, old_events)
    check_hashes(checked)
    check_hashes(inputs)

    summary = {
        "variant": causal.VARIANT,
        "protected_inputs_verified_before_and_after": len(checked),
        "interval_utc": [START.isoformat(), END.isoformat()],
        "arms": {},
        "archive_price_cells_changed_by_stable_precedence": int(
            ((prices != old_prices) & ~(prices.isna() & old_prices.isna())).sum().sum()
        ),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, (old, old_book, new, report) in result.items():
        summary["arms"][name] = report
        write_book(out / f"original_{name}", old, old_book)
        write_book(out / f"causal_{name}", new.decisions, new.book)
    write_daily_comparison(
        out,
        summary,
        {
            name: {"original": old_book.ledger, "causal": new.book.ledger}
            for name, (_, old_book, new, _) in result.items()
        },
    )
    provenance = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "worktree_heads": heads,
        "inputs": {**{str(path): digest for path, digest in checked.items()}, **inputs},
        "outputs": {
            p.relative_to(out).as_posix(): frozen.sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    (out / "manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
