"""Frozen SP550 B0/B1 archived-prediction reuse under explicit modeled execution assumptions.

The runner never performs model inference. It replays authenticated archived scores through
the canonical C12 XSEC target construction, the W8.3 turnover tracker and the accepted W9.5
IOC, capital and funding engine on a hypothetical scenario clock.
"""

import argparse
import hashlib
import json
import math
import tempfile
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from crypto_quant.accounting.capital_account import AccountInstrument, RiskPolicy
from crypto_quant.execution.capital_replay import CapitalReplay, CapitalTarget, HistoricalScenario
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from crypto_quant.provenance.observations import provenance_id, require_sha256
from research.serving.sp550_scenario import (
    CLASSIFICATION,
    CONDITIONAL_ACCOUNTING,
    HISTORICAL,
    OBSERVED_ACCOUNTING,
    SCHEMA,
    SYNTHETIC,
    ScenarioCost,
    ScenarioEvidence,
    ScenarioTerms,
    prepare_evidence,
    reference_rows,
    replay_scenario,
)

ARM_COLUMNS = {"B0": "score_EXEC", "B1": "score_TCN_L24"}
MARKET_COLUMNS = ["symbol", "open_time_ns", "open", "high", "low", "close"]
FUNDING_COLUMNS = ["symbol", "calc_time_ns", "rate", "interval_hours"]
LABEL_COLUMNS = ["timestamp", "symbol", "execution_72h"]
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
FIRST_DECISION_INDEX = 74  # 72/72 persistence first supports origin 71, used at origin + 3 h.
ROSTER_RULE = "UNION_OF_B0_B1_FOLD_SYMBOLS"
PRIORITY_RULES = ("SYMBOL_ASCENDING", "SYMBOL_DESCENDING")
SCENARIOS = (
    # Primary all-in cost per side: 5 bps fee + 5 bps half spread + 5 bps slippage = W8.3 15 bps.
    ScenarioCost("primary", "5", "10", "5", 60, "25000"),
    ScenarioCost("low_cost", "0", "0", "0", 60, "100000000"),
    ScenarioCost("adverse", "10", "30", "15", 300, "5000"),
)
STATISTICS = {
    "method": "W8_4_PAIRED_FOLD_LOCAL_CIRCULAR_MOVING_BLOCK_BOOTSTRAP",
    "population": "UTC_DAILY_COMPOUNDED_RETURNS_OF_CONDITIONAL_MARKED_EQUITY",
    "block_days": 20,
    "replicates": 10000,
    "seed": 20261006,
    "confidence": 0.95,
    "annualization_days": 365,
}


def _file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _timestamp(value: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("An explicit timezone-qualified timestamp is required")
    return stamp.tz_convert("UTC")


def _authorize(config_path: Path, config: dict[str, Any], authorization: Path | None) -> None:
    """Require a separately supplied owner authorization before opening any historical artifact."""
    data_class = config["data_class"]
    if data_class == SYNTHETIC:
        return
    if data_class != HISTORICAL or authorization is None:
        raise ValueError("Historical archive reads require a separate W9.6C owner authorization")
    declared = json.loads(authorization.read_bytes())
    if declared != {
        "authorized_phase": "W9.6C",
        "historical_archive_execution_authorized": True,
        "config_sha256": _file_sha(config_path),
    }:
        raise ValueError("W9.6C owner authorization must match the exact frozen configuration")


def _load(base: Path, pin: dict[str, str], columns: list[str], data_class: str) -> pd.DataFrame:
    expected = pin["sha256"]
    require_sha256(expected)
    root = base.resolve()
    path = (root / pin["path"]).resolve()
    if data_class == SYNTHETIC and not path.is_relative_to(root):
        raise ValueError("Synthetic configuration must use artifacts inside its fixture directory")
    if _file_sha(path) != expected:
        raise ValueError("Artifact raw SHA-256 differs from the frozen configuration")
    return pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True)


def _scores(frame: pd.DataFrame, score: str, schedule: FoldSchedule) -> pd.Series:
    if not pd.api.types.is_integer_dtype(frame["fold"]) or not pd.api.types.is_datetime64_any_dtype(
        frame["timestamp"]
    ):
        raise ValueError("Expected native archive fold and timestamp column types")
    if frame["timestamp"].dt.tz is None:
        raise ValueError("Archive origin timestamps must include a timezone")
    rows = frame.loc[frame["fold"].eq(schedule.fold), ["timestamp", "symbol", score]].copy()
    if not len(rows):
        raise ValueError("Frozen fold has no prediction rows")
    rows["timestamp"] = rows["timestamp"].dt.tz_convert("UTC").dt.as_unit("ns")
    if not rows["timestamp"].isin(schedule.grid).all():
        raise ValueError("Archived score outside the configured fold")
    if rows.duplicated(["timestamp", "symbol"]).any() or not np.isfinite(rows[score]).all():
        raise ValueError("Archived scores must be unique and finite")
    return rows.set_index(["timestamp", "symbol"])[score].sort_index().astype(float)


def _predictive(labels: pd.DataFrame, scores: dict[str, pd.Series]) -> dict[str, Any]:
    if (
        not pd.api.types.is_datetime64_any_dtype(labels["timestamp"])
        or labels["timestamp"].dt.tz is None
    ):
        raise ValueError("Labels must use native timezone-aware timestamps")
    labels = labels.copy()
    labels["timestamp"] = labels["timestamp"].dt.tz_convert("UTC").dt.as_unit("ns")
    if labels.duplicated(["timestamp", "symbol"]).any():
        raise ValueError("Duplicate predictive label key")
    right = labels.set_index(["timestamp", "symbol"])["execution_72h"]
    paired = pd.concat({**scores, "label": right}, axis=1, join="inner").dropna()
    paired = paired.loc[np.isfinite(paired).all(axis=1)]
    series: dict[str, list[tuple[str, float]]] = {"B0": [], "B1": []}
    for stamp, section in paired.groupby(level=0):
        if len(section) < 20 or any(
            section[column].nunique() < 2 for column in ("label", "B0", "B1")
        ):
            continue
        ranks = section.rank(method="average")
        for arm in ARM_COLUMNS:
            series[arm].append(
                (cast(pd.Timestamp, stamp).isoformat(), float(ranks[arm].corr(ranks["label"])))
            )
    return {
        "common_label_and_score_rows": len(paired),
        "cross_sections": len(series["B0"]),
        "rank_ic": {
            arm: sum(value for _, value in rows) / len(rows) if rows else None
            for arm, rows in series.items()
        },
        "rank_ic_by_clock": series,
    }


def _frac(value: Fraction | None) -> str | None:
    return None if value is None else str(value)


def _float(value: Fraction | float | None) -> float | None:
    return None if value is None else float(value)


def _daily(replay: CapitalReplay, start: pd.Timestamp) -> list[float] | None:
    """Compounded returns between consecutive UTC-midnight reconciled marked equities."""
    rows = [row for row in replay.reconciled if (row.timestamp - start) % DAY == pd.Timedelta(0)]
    if any(row.equity is None or row.equity <= 0 for row in rows) or len(rows) < 2:
        return None
    path = [Fraction(cast(Fraction, row.equity)) for row in rows]
    return [float(right / left - 1) for left, right in zip(path, path[1:], strict=False)]


def _ratios(returns: list[float]) -> dict[str, float | None]:
    data = np.array(returns, dtype="float64")
    if len(data) < 2:
        return {"sharpe": None, "sortino": None, "annualized_volatility": None}
    sd = float(data.std(ddof=1))
    negative = data[data < 0]
    downside = float(negative.std(ddof=1)) if len(negative) >= 2 else 0.0
    scale = math.sqrt(365)
    return {
        "sharpe": float(data.mean()) / sd * scale if sd > 0 else None,
        "sortino": float(data.mean()) / downside * scale if downside > 0 else None,
        "annualized_volatility": sd * scale,
    }


def archive_coverage_classes(
    replay: CapitalReplay, symbols: dict[str, str], funding: pd.DataFrame
) -> dict[str, int]:
    """Diagnostic only: W8.3 archive-inference class of each unresolved exposed window.

    UNKNOWN_START precedes the first archived settlement, UNKNOWN_END follows the last by more
    than 1.5 intervals, INTERNAL_GAP lies in a gap longer than 1.5 intervals. Archive
    inference is never promoted to provider coverage evidence.
    """
    events: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for symbol, rows in funding.sort_values("calc_time_ns").groupby("symbol"):
        hours = rows["interval_hours"].astype("float64")
        hours = hours.fillna(hours.median() if hours.notna().any() else 8.0)
        events[str(symbol)] = (
            rows["calc_time_ns"].to_numpy(dtype="int64"),
            (hours.to_numpy() * 1.5 * HOUR.value).astype("int64"),
        )
    counts: dict[str, int] = {}
    for row in replay.reconciled_funding.coverage:
        if not row.exposed or row.coverage.value != "UNKNOWN":
            continue
        start, end = row.start_exclusive.value, row.end_inclusive.value
        found = events.get(symbols[row.scope.instrument_id])
        if found is None:
            label = "NO_ARCHIVE"
        else:
            times, tolerance = found
            if end <= times[0]:
                label = "UNKNOWN_START"
            elif start >= times[-1] + tolerance[-1]:
                label = "UNKNOWN_END"
            elif any(
                times[i + 1] - times[i] > tolerance[i] and start < times[i + 1] and end > times[i]
                for i in range(len(times) - 1)
            ):
                label = "INTERNAL_GAP"
            else:
                label = "ARCHIVE_INFERRED_COMPLETE"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _summary(replay: CapitalReplay, start: pd.Timestamp) -> dict[str, Any]:
    perf = replay.performance
    execution = replay.execution
    statuses: dict[str, int] = {}
    for row in execution.orders:
        statuses[row.status.value] = statuses.get(row.status.value, 0) + 1
    reconciled = replay.reconciled
    grosses = [row.gross for row in reconciled if row.gross is not None]
    nets = [row.net for row in reconciled if row.net is not None]
    leverages = [row.leverage for row in reconciled if row.leverage is not None]
    terminal = reconciled[-1]
    long_terminal = short_terminal = None
    if terminal.net is not None and terminal.gross is not None:
        long_terminal = (terminal.gross + terminal.net) / 2
        short_terminal = (terminal.gross - terminal.net) / 2
    daily = _daily(replay, start)
    return {
        "initial_equity": _frac(perf.initial_equity),
        "final_marked_equity": _frac(perf.final_equity),
        "terminal_cash_wallet": _frac(perf.terminal_cash),
        "total_return": _float(perf.total_return),
        "cagr": perf.cagr,
        "max_drawdown": _float(perf.max_drawdown),
        "sampling_sharpe": perf.sharpe,
        "daily": None if daily is None else {"returns": daily, **_ratios(daily)},
        "turnover_notional": _frac(perf.turnover_notional),
        "fees": _frac(perf.fees),
        "observed_funding": _frac(perf.observed_funding),
        "complete_funding": _frac(perf.complete_funding),
        "mean_gross": None if not grosses else float(sum(grosses) / len(grosses)),
        "max_gross": _float(max(grosses)) if grosses else None,
        "mean_net": None if not nets else float(sum(nets) / len(nets)),
        "max_abs_net": _float(max(abs(x) for x in nets)) if nets else None,
        "max_leverage": _float(max(leverages)) if leverages else None,
        "terminal_long_notional": _float(long_terminal),
        "terminal_short_notional": _float(short_terminal),
        "fill_ratio": _float(perf.fill_ratio),
        "unresolved_orders": perf.unresolved_orders,
        "order_status_counts": dict(sorted(statuses.items())),
        "sizing_rows": len(replay.sizing),
        "fills": len(execution.fills),
        "unresolved_funding_windows": sum(
            row.exposed and row.coverage.value == "UNKNOWN"
            for row in replay.reconciled_funding.coverage
        ),
        "flags": sorted({flag for row in reconciled for flag in row.flags}),
    }


def _details(replay: CapitalReplay) -> dict[str, pd.DataFrame]:
    """Row-level actual execution, inventory, funding and equity records for the output set."""
    execution = replay.execution
    text = str
    return {
        "orders": pd.DataFrame(
            [
                {
                    "order_id": row.order.order_id,
                    "sizing_reference": row.order.target.source_target_id,
                    "instrument": row.order.target.executable.instrument_id,
                    "submitted_at": row.order.target.submitted_at,
                    "attempt_at": row.order.attempt_at,
                    "requested_quantity": text(row.order.requested_quantity),
                    "residual_quantity": text(row.residual_quantity),
                    "status": row.status.value,
                    "reason": row.reason,
                }
                for row in execution.orders
            ]
        ),
        "fills": pd.DataFrame(
            [
                {
                    "fill_id": fill.fill_id,
                    "order_id": fill.admission.order.order_id,
                    "quote_binding": fill.quote.observation.binding_id,
                    "executed_at": fill.executed_at,
                    "side": text(fill.admission.order.side),
                    "quantity": text(fill.quantity),
                    "price": text(fill.price),
                    "fee": text(fill.fee),
                }
                for fill in execution.fills
            ]
        ),
        "positions": pd.DataFrame(
            [
                {
                    "instrument": row.instrument.instrument_id,
                    "fill_id": row.fill.fill_id,
                    "quantity_before": text(row.pre_quantity),
                    "quantity_after": text(row.post_quantity),
                }
                for row in execution.history.changes
            ]
        ),
        "funding": pd.DataFrame(
            [
                {
                    "event_id": row.event.event_id,
                    "settlement_at": row.event.settlement_at,
                    "rate": row.event.rate,
                    "valuation_price": row.event.settlement_price,
                    "owned_quantity": text(row.ownership.quantity),
                    "amount": text(row.amount),
                }
                for row in replay.reconciled_funding.cashflows
            ]
        ),
        "unresolved_funding": pd.DataFrame(
            [
                {
                    "instrument": row.scope.instrument_id,
                    "start_exclusive": row.start_exclusive,
                    "end_inclusive": row.end_inclusive,
                    "coverage": row.coverage.value,
                }
                for row in replay.reconciled_funding.coverage
                if row.exposed and row.coverage.value == "UNKNOWN"
            ]
        ),
        "equity": pd.DataFrame(
            [
                {
                    "at": row.timestamp,
                    "cash": text(row.wallet),
                    "equity": None if row.equity is None else text(row.equity),
                    "gross": None if row.gross is None else text(row.gross),
                    "net": None if row.net is None else text(row.net),
                    "flags": ",".join(row.flags),
                }
                for row in replay.reconciled
            ]
        ),
    }


def _scenario_id(config: dict[str, Any], fold: dict[str, Any], costs: ScenarioCost) -> str:
    return provenance_id(
        {
            "schema": SCHEMA,
            "data_class": config["data_class"],
            "fold": fold["fold"],
            "start_utc": fold["start_utc"],
            "end_exclusive_utc": fold["end_exclusive_utc"],
            "settlement_asset": config["settlement_asset"],
            "costs": asdict(costs),
            "terms": config["terms"],
            "market": fold["market"]["sha256"],
            "funding": fold["funding"]["sha256"],
            "funding_window_hours": config["funding_window_hours"],
            "execution_cadence_hours": config["execution_cadence_hours"],
        }
    )


def _risk(params: dict[str, Any], capital: str) -> RiskPolicy:
    return RiskPolicy(
        Decimal(capital),
        Decimal(params["initial_margin"]),
        Decimal(params["gross_limit"]),
        Decimal(params["net_limit"]),
        Decimal(params["leverage_limit"]),
        int(params["maximum_mark_age_seconds"]) * 10**9,
    )


def _aliased(
    evidence: ScenarioEvidence, targets: tuple[CapitalTarget, ...], priority: str
) -> tuple[dict[str, AccountInstrument], tuple[CapitalTarget, ...]]:
    """The engine admits simultaneous targets by ascending roster key; aliases reverse it."""
    if priority == PRIORITY_RULES[0]:
        return dict(evidence.instruments), targets
    names = sorted(evidence.instruments)
    alias = {name: f"P{len(names) - 1 - i:05d}-{name}" for i, name in enumerate(names)}
    return (
        {alias[name]: row for name, row in evidence.instruments.items()},
        tuple(
            CapitalTarget(
                row.source_target_id,
                alias[row.symbol],
                row.finalized_at,
                row.decision_at,
                row.weight,
                row.forced_exit,
            )
            for row in targets
        ),
    )


@dataclass(frozen=True, slots=True)
class _Run:
    label: str
    cost: ScenarioCost
    capital: str
    priority: str
    conditional: bool


def _runs(config: dict[str, Any], costs: tuple[ScenarioCost, ...]) -> tuple[_Run, ...]:
    primary_capital = config["risk"]["initial_capital"]
    runs = []
    for cost in costs:
        for conditional in (True, False):
            accounting = CONDITIONAL_ACCOUNTING if conditional else OBSERVED_ACCOUNTING
            runs.append(
                _Run(
                    f"{cost.id}/{accounting}",
                    cost,
                    primary_capital,
                    "SYMBOL_ASCENDING",
                    conditional,
                )
            )
    primary = costs[0]
    for capital in config.get("capital_sensitivity", ()):
        runs.append(
            _Run(f"{primary.id}/capital={capital}", primary, capital, "SYMBOL_ASCENDING", True)
        )
    if config.get("priority_sensitivity", False):
        runs.append(
            _Run(
                f"{primary.id}/priority=SYMBOL_DESCENDING",
                primary,
                primary_capital,
                "SYMBOL_DESCENDING",
                True,
            )
        )
    return tuple(runs)


def _quantile7(values: np.ndarray, p: float) -> float:
    return float(np.quantile(values, p, method="linear"))


def paired_block_bootstrap(
    b0: list[list[float]], b1: list[list[float]], parameters: dict[str, Any]
) -> dict[str, Any]:
    """W8.4 index construction: per fold, starts ~ U{0..n-1}, idx = (start + j % L) mod n."""
    block, replicates = int(parameters["block_days"]), int(parameters["replicates"])
    if len(b0) != len(b1) or any(
        len(x) != len(y) or len(x) < 2 for x, y in zip(b0, b1, strict=True)
    ):
        raise ValueError("Bootstrap requires paired folds with at least two daily returns each")
    rng = np.random.default_rng(int(parameters["seed"]))
    x0 = np.concatenate([np.asarray(fold, dtype="float64") for fold in b0])
    x1 = np.concatenate([np.asarray(fold, dtype="float64") for fold in b1])
    draws0, draws1 = [], []
    for fold0, fold1 in zip(b0, b1, strict=True):
        n = len(fold0)
        starts = rng.integers(0, n, size=(replicates, math.ceil(n / block)))
        j = np.arange(n)
        index = (starts[:, j // block] + j % block) % n
        draws0.append(np.asarray(fold0)[index])
        draws1.append(np.asarray(fold1)[index])
    r0, r1 = np.concatenate(draws0, axis=1), np.concatenate(draws1, axis=1)
    days = int(parameters["annualization_days"])

    def sharpe(values: np.ndarray, axis: int | None = None) -> np.ndarray:
        sd = values.std(axis=axis, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return values.mean(axis=axis) / sd * math.sqrt(days)

    dm = r1.mean(axis=1) - r0.mean(axis=1)
    ds = sharpe(r1, 1) - sharpe(r0, 1)
    alpha = (1 - float(parameters["confidence"])) / 2
    finite = np.isfinite(ds)
    return {
        "observations": int(len(x0)),
        "mean_difference": float(x1.mean() - x0.mean()),
        "annualized_mean_difference": float(x1.mean() - x0.mean()) * days,
        "annualized_mean_difference_ci": [
            _quantile7(dm, alpha) * days,
            _quantile7(dm, 1 - alpha) * days,
        ],
        "sharpe_difference": float(sharpe(x1) - sharpe(x0)),
        "sharpe_difference_ci": None
        if not finite.all()
        else [_quantile7(ds, alpha), _quantile7(ds, 1 - alpha)],
        "nonfinite_sharpe_replicates": int((~finite).sum()),
        "fraction_bootstrap_mean_nonpositive": float((dm <= 0).mean()),
        **parameters,
    }


def _chain(folds: list[list[float]]) -> dict[str, Any]:
    returns = [value for fold in folds for value in fold]
    growth = float(np.prod(1 + np.asarray(returns)))
    equity = np.cumprod(np.r_[1.0, 1 + np.asarray(returns)])
    drawdown = float((equity / np.maximum.accumulate(equity) - 1).min())
    return {
        "days": len(returns),
        "chain_linked_total_return": growth - 1,
        "chain_linked_cagr": growth ** (365 / len(returns)) - 1 if returns and growth > 0 else None,
        "chain_linked_max_drawdown": drawdown,
        **_ratios(returns),
    }


def run_config(
    config_path: Path,
    workspace: Path,
    authorization: Path | None = None,
    details: Path | None = None,
    fold_indices: tuple[int, ...] | None = None,
    run_labels: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run frozen folds with identical policy, market and score support for B0 and B1.

    ``fold_indices`` and ``run_labels`` select a partition for parallel processes; the frozen
    configuration is unchanged and ``combine_results`` rebuilds the pooled comparisons.
    """
    from research.serving.integrated_verification import verify_scenario_route, verify_xsec_book
    from research.serving.tcn_capital import SP550_TRACKER, build_xsec_capital_targets

    config = json.loads(config_path.read_bytes())
    if config["schema"] != SCHEMA:
        raise ValueError("Unknown SP550 research-runner configuration schema")
    _authorize(config_path, config, authorization)
    if config["roster_rule"] != ROSTER_RULE or config["turnover_policy"] != SP550_TRACKER:
        raise ValueError("Unsupported frozen roster or turnover policy")
    data_class = config["data_class"]
    base = config_path.parent
    terms = ScenarioTerms(**config["terms"])
    costs = tuple(ScenarioCost(**row) for row in config["scenarios"])
    if not costs or len({policy.id for policy in costs}) != len(costs):
        raise ValueError("Expected distinct named execution scenarios")
    runs = _runs(config, costs)
    if run_labels is not None:
        unknown = set(run_labels) - {run.label for run in runs}
        if unknown or not run_labels:
            raise ValueError(f"Unknown frozen run labels: {sorted(unknown)}")
        runs = tuple(run for run in runs if run.label in run_labels)
    if fold_indices is not None and (
        not fold_indices or not set(fold_indices) <= set(range(len(config["folds"])))
    ):
        raise ValueError("Unknown frozen fold index")
    window = int(config["funding_window_hours"])
    cadence = int(config["execution_cadence_hours"])
    if cadence < 1 or 24 % cadence:
        raise ValueError("The execution cadence must divide 24 hours")
    step = int(config["valuation_frequency_hours"])
    if step != 24 or window < 1 or 24 % window:
        raise ValueError("Daily valuation and a funding window dividing 24 hours are required")
    verification = config["verification"]
    if verification not in ("ALL", "FIRST_FOLD", "NONE"):
        raise ValueError("Unknown verification scope")

    frames = {
        arm: _load(
            base, config["predictions"][arm], ["fold", "timestamp", "symbol", column], data_class
        )
        for arm, column in ARM_COLUMNS.items()
    }
    folds_out = []
    daily: dict[str, dict[str, list[list[float]]]] = {
        run.label: {"B0": [], "B1": []} for run in runs
    }
    all_scores: dict[str, list[pd.Series]] = {"B0": [], "B1": []}
    for position, fold in enumerate(config["folds"]):
        if fold_indices is not None and position not in fold_indices:
            continue
        schedule = FoldSchedule(
            fold["fold"], _timestamp(fold["start_utc"]), _timestamp(fold["end_exclusive_utc"])
        )
        start, end = schedule.start, schedule.end_exclusive
        if start != start.floor("D") or end != end.floor("D"):
            raise ValueError("Folds must start and end at UTC midnight")
        own = {arm: _scores(frames[arm], column, schedule) for arm, column in ARM_COLUMNS.items()}
        roster = tuple(
            sorted(
                set(own["B0"].index.get_level_values("symbol"))
                | set(own["B1"].index.get_level_values("symbol"))
            )
        )
        expected = fold.get("expected_roster_size")
        if len(roster) < 20 or (expected is not None and len(roster) != expected):
            raise ValueError("Fold roster differs from the frozen roster rule or size")
        common = own["B0"].index.intersection(own["B1"].index)
        if common.empty:
            raise ValueError("B0 and B1 have no common admissible input keys")
        scores = {arm: series.reindex(common) for arm, series in own.items()}
        for arm in scores:
            all_scores[arm].append(scores[arm])
        market = _load(base, fold["market"], MARKET_COLUMNS, data_class)
        references, disordered = reference_rows(market, fold["market"]["sha256"])
        closes = (
            pd.DataFrame.from_records(
                [
                    {"time": ref.open_at, "symbol": ref.symbol, "close": float(ref.close)}
                    for ref in references.values()
                ]
            )
            .pivot(index="time", columns="symbol", values="close")
            .reindex(index=schedule.grid, columns=list(roster))
        )
        funding = _load(base, fold["funding"], FUNDING_COLUMNS, data_class)
        # The W8.3 tracker book evolves hourly; the capital account rebalances to it at the
        # first usable clock and then every execution cadence (a declared scenario assumption).
        clocks = tuple(schedule.grid[FIRST_DECISION_INDEX::cadence])
        times = tuple(pd.date_range(start, end, freq=f"{step}h"))
        edges = tuple(pd.date_range(start, end, freq=f"{window}h"))[1:]
        books = {}
        book_checks: dict[str, list[list[object]]] = {}
        for arm, values in scores.items():
            identifier = config["predictions"][arm]["sha256"]
            pred_ids = {
                (stamp, symbol): provenance_id(
                    {
                        "schema": "SP550_REUSED_ARCHIVE_PREDICTION_V1",
                        "artifact": identifier,
                        "fold": schedule.fold,
                        "origin_ns": stamp.value,
                        "symbol": symbol,
                        "score_hex": float(value).hex(),
                    }
                )
                for (stamp, symbol), value in cast(
                    list[tuple[tuple[pd.Timestamp, str], float]], list(values.items())
                )
            }
            wide = values.unstack("symbol").reindex(index=schedule.grid, columns=list(roster))
            books[arm] = build_xsec_capital_targets(
                wide,
                schedule,
                closes,
                # The retrospective scenario assumes archive presence from fold start; C12
                # still admits a name only with two completed valid closes.
                dict.fromkeys(roster, start),
                prediction_ids=pred_ids,
                strategy_id=f"SP550-{arm}-XSEC-retrospective-scenario",
                clocks=clocks,
                admission_ids={key: ref.identity for key, ref in references.items()},
                turnover_policy=SP550_TRACKER,
            )
            if verification == "ALL" or (verification == "FIRST_FOLD" and position == 0):
                book_checks[arm] = [
                    [check.name, check.status, check.compared]
                    for check in verify_xsec_book(
                        books[arm],
                        wide,
                        closes,
                        schedule,
                        clocks=clocks,
                        prediction_ids=pred_ids,
                        strategy_id=f"SP550-{arm}-XSEC-retrospective-scenario",
                        archive_available=dict.fromkeys(roster, start),
                        admission_ids={key: ref.identity for key, ref in references.items()},
                        turnover_policy=SP550_TRACKER,
                    )
                ]
                if any(status != "PASS" for _, status, _ in book_checks[arm]):
                    raise ValueError(f"Independent XSEC book verification failed for {arm}")
        evidence_by_cost: dict[str, tuple[str, ScenarioEvidence]] = {}
        for index, cost in enumerate(costs):
            policy_id = _scenario_id(config, fold, cost)
            evidence_by_cost[cost.id] = (
                policy_id,
                prepare_evidence(
                    workspace / f"fold{position}-scenario-{index}.sqlite",
                    policy_id,
                    config["settlement_asset"],
                    roster,
                    start,
                    end,
                    clocks,
                    references,
                    funding,
                    cost,
                    terms,
                ),
            )
        results: dict[str, Any] = {}
        for run in runs:
            policy_id, evidence = evidence_by_cost[run.cost.id]
            risk = _risk(config["risk"], run.capital)
            row: dict[str, Any] = {}
            for arm, book in books.items():
                if run.conditional and evidence.unpriced_after_first_reference:
                    row[arm] = {"status": "UNAVAILABLE_UNPRICED_OBSERVED_FUNDING"}
                    continue
                instruments, targets = _aliased(evidence, book.capital_targets, run.priority)
                aliased = replace(evidence, instruments=instruments)
                replay = replay_scenario(
                    aliased,
                    policy_id,
                    f"{arm}-{run.priority}-{run.capital}",
                    targets,
                    risk,
                    times,
                    edges,
                    conditional=run.conditional,
                )
                summary = _summary(replay, start)
                summary["unresolved_window_archive_classes"] = archive_coverage_classes(
                    replay,
                    {
                        row.instrument.instrument_id: row.instrument.symbol
                        for row in instruments.values()
                    },
                    funding,
                )
                if verification == "ALL" or (verification == "FIRST_FOLD" and position == 0):
                    report = verify_scenario_route(
                        replay,
                        targets=targets,
                        evidence=aliased,
                        scenario=HistoricalScenario(policy_id, run.conditional),
                        risk_policy=risk,
                        book_scope_id=f"{arm}-{run.priority}-{run.capital}-"
                        f"{CONDITIONAL_ACCOUNTING if run.conditional else OBSERVED_ACCOUNTING}",
                        valuation_times=times,
                        funding_edges=edges,
                        references=references,
                        cost=run.cost,
                        terms=terms,
                    )
                    summary["verification"] = {
                        "disposition": report.disposition,
                        "checks": [[c.name, c.status, c.compared] for c in report.checks],
                    }
                    if report.disposition != "PASS":
                        raise ValueError(f"Independent verification failed for {run.label} {arm}")
                if details is not None:
                    for name, frame in _details(replay).items():
                        target = (
                            details / f"fold{schedule.fold}" / run.label.replace("/", "__") / arm
                        )
                        target.mkdir(parents=True, exist_ok=True)
                        frame.to_parquet(target / f"{name}.parquet", index=False)
                if run.conditional and summary["daily"] is not None:
                    daily[run.label][arm].append(summary["daily"]["returns"])
                row[arm] = summary
            if run.conditional and all("total_return" in row.get(arm, {}) for arm in ("B0", "B1")):
                values = [row[arm]["total_return"] for arm in ("B0", "B1")]
                row["B1_minus_B0_total_return"] = None if None in values else values[1] - values[0]
            results[run.label] = row
        folds_out.append(
            {
                "fold": schedule.fold,
                "start_utc": start.isoformat(),
                "end_exclusive_utc": end.isoformat(),
                "roster_size": len(roster),
                "support": {
                    "B0": len(own["B0"]),
                    "B1": len(own["B1"]),
                    "common": len(common),
                },
                "decision_clocks": len(clocks),
                "reference_bars": len(references),
                "disordered_valid_ohlc_bars": disordered,
                "modeled_quotes": {
                    cost.id: len(evidence_by_cost[cost.id][1].quotations) for cost in costs
                },
                "target_book_verification": book_checks,
                "archive_funding_events": evidence_by_cost[costs[0].id][1].funding_attempted_events,
                "unpriced_funding_events": evidence_by_cost[costs[0].id][1].unpriced_funding_events,
                "runs": results,
            }
        )

    comparisons = _comparisons(
        folds_out, tuple(run.label for run in runs if run.conditional), config
    )
    predictive: dict[str, Any] = {"status": "REUSE_ACCEPTED_W8_4_PREDICTIVE_COMPARISON"}
    if "labels" in config:
        predictive = _predictive(
            _load(base, config["labels"], LABEL_COLUMNS, data_class),
            {arm: pd.concat(rows) for arm, rows in all_scores.items()},
        )
    primary = f"{costs[0].id}/{CONDITIONAL_ACCOUNTING}"
    return {
        "schema": "W9_6B_SP550_SCENARIO_RESULT_V2",
        "execution_classification": CLASSIFICATION,
        "model_route": "ARCHIVED_PREDICTION_REUSE_NO_INFERENCE",
        "funding_assumption": (
            "Observed archived rates are retained and valued at the last completed reference "
            "close. Exposed windows without coverage proof stay UNKNOWN. The conditional "
            "account assumes zero omitted funding and is never verified complete accounting."
        ),
        "data_class": data_class,
        "provenance": (
            "Pinned artifacts establish archived scores, prices and rates. Historical information "
            "arrival, lifecycle eligibility, executable quotes, liquidity, fill terms and "
            "settlement valuation are modeled assumptions."
        ),
        "hypothetical_clock": (
            "Archive availability is assumed at bar completion; IOC attempts at the scenario delay."
        ),
        "artifact_capture": config.get(
            "artifact_capture", "Pinned local files; earlier provider receipt clocks unestablished"
        ),
        "config_sha256": _file_sha(config_path),
        "primary_comparison": primary,
        "multiple_comparisons": {
            "primary": [primary],
            "secondary": sorted(label for label in comparisons if label != primary),
            "adjustment": "NONE; secondary comparisons are descriptive sensitivity results",
        },
        "partition": {
            "folds": [fold["fold"] for fold in folds_out],
            "runs": [run.label for run in runs],
            "complete": len(folds_out) == len(config["folds"])
            and len(runs) == len(_runs(config, costs)),
        },
        "statistics": config["statistics"],
        "folds": folds_out,
        "comparisons": comparisons,
        "predictive": predictive,
    }


def _comparisons(
    folds: list[dict[str, Any]], labels: tuple[str, ...], config: dict[str, Any]
) -> dict[str, Any]:
    """Pooled chain-linked metrics and the paired bootstrap, only over every frozen fold."""
    out: dict[str, Any] = {}
    ordered = sorted(folds, key=lambda row: row["fold"])
    for label in labels:
        pair: dict[str, list[list[float]]] = {"B0": [], "B1": []}
        for fold in ordered:
            row = fold["runs"].get(label, {})
            for arm in pair:
                daily = row.get(arm, {}).get("daily")
                if daily is not None:
                    pair[arm].append(daily["returns"])
        if len(pair["B0"]) == len(pair["B1"]) == len(config["folds"]) == len(ordered):
            out[label] = {
                "B0": _chain(pair["B0"]),
                "B1": _chain(pair["B1"]),
                "paired_bootstrap": paired_block_bootstrap(
                    pair["B0"], pair["B1"], config["statistics"]
                ),
            }
        else:
            out[label] = {"status": "UNAVAILABLE_INCOMPLETE_CONDITIONAL_EQUITY_OR_PARTITION"}
    return out


def combine_results(config_path: Path, parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge disjoint fold/run partitions of one frozen configuration into one result."""
    config = json.loads(config_path.read_bytes())
    digest = _file_sha(config_path)
    if not parts or any(part["config_sha256"] != digest for part in parts):
        raise ValueError("Every partition must come from the exact frozen configuration")
    folds: dict[int, dict[str, Any]] = {}
    for part in parts:
        for fold in part["folds"]:
            merged = folds.setdefault(fold["fold"], {**fold, "runs": {}})
            if {k: v for k, v in fold.items() if k != "runs"} != {
                k: v for k, v in merged.items() if k != "runs"
            }:
                raise ValueError("Inconsistent fold evidence across partitions")
            if set(fold["runs"]) & set(merged["runs"]):
                raise ValueError("Overlapping run partitions")
            merged["runs"].update(fold["runs"])
    costs = tuple(ScenarioCost(**row) for row in config["scenarios"])
    runs = _runs(config, costs)
    complete = len(folds) == len(config["folds"]) and all(
        set(fold["runs"]) == {run.label for run in runs} for fold in folds.values()
    )
    ordered = [folds[key] for key in sorted(folds)]
    result = {key: value for key, value in parts[0].items() if key not in ("folds", "partition")}
    series: dict[str, dict[str, float]] = {"B0": {}, "B1": {}}
    for part in parts:
        for arm, rows in part["predictive"].get("rank_ic_by_clock", {}).items():
            series[arm].update(dict(rows))
    if all(series.values()):
        result["predictive"] = {
            "cross_sections": len(series["B0"]),
            "rank_ic": {arm: sum(rows.values()) / len(rows) for arm, rows in series.items()},
            "rank_ic_by_clock": {arm: sorted(rows.items()) for arm, rows in series.items()},
            "combined_from_partitions": True,
        }
    result.update(
        folds=ordered,
        comparisons=_comparisons(
            ordered, tuple(run.label for run in runs if run.conditional), config
        ),
        partition={
            "folds": sorted(folds),
            "runs": [run.label for run in runs],
            "complete": complete,
            "combined_parts": len(parts),
        },
    )
    return result


def _render(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(payload, default=str, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--historical-authorization", type=Path)
    parser.add_argument("--make-synthetic", type=Path)
    parser.add_argument("--fold-index", type=int, action="append")
    parser.add_argument("--runs", help="Comma-separated frozen run labels for this partition")
    parser.add_argument("--combine", type=Path, nargs="+", help="Partition output directories")
    args = parser.parse_args()
    if args.make_synthetic:
        from research.scripts.w9_6b_scenario_fixture import write_fixture

        if any((args.config, args.output_dir, args.historical_authorization)):
            parser.error("--make-synthetic is a separate operation")
        print(write_fixture(args.make_synthetic))
        return
    if not args.config or not args.output_dir:
        parser.error("--config and --output-dir are required")
    if args.combine:
        parts = [json.loads((part / "result.json").read_bytes()) for part in args.combine]
        args.output_dir.mkdir(parents=True, exist_ok=False)
        result = combine_results(args.config, parts)
        result["combined_from"] = {
            part.name: _file_sha(part / "result.json") for part in args.combine
        }
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        details = args.output_dir / "details"
        with tempfile.TemporaryDirectory(prefix="w96b-scenario-") as scratch:
            result = run_config(
                args.config,
                Path(scratch),
                args.historical_authorization,
                details,
                None if args.fold_index is None else tuple(args.fold_index),
                None if args.runs is None else tuple(args.runs.split(",")),
            )
    raw = _render(result)
    (args.output_dir / "result.json").write_bytes(raw)
    members = sorted(
        path for path in args.output_dir.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [
        f"{_file_sha(path)} *{path.relative_to(args.output_dir).as_posix()}" for path in members
    ]
    with (args.output_dir / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
