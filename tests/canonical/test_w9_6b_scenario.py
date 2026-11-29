"""Synthetic qualification of the archived-prediction SP550 scenario runner (Route B)."""

import json
import math
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from crypto_quant.execution.capital_replay import HistoricalScenario
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from research.scripts import w9_6b_scenario_runner as runner
from research.scripts.w9_6b_scenario_fixture import write_fixture
from research.serving.integrated_verification import verify_scenario_route
from research.serving.sp550_scenario import (
    CONDITIONAL_ACCOUNTING,
    OBSERVED_ACCOUNTING,
    ScenarioCost,
    ScenarioTerms,
    prepare_evidence,
    reference_rows,
    replay_scenario,
)
from research.serving.tcn_capital import SP550_TRACKER, build_xsec_capital_targets


@pytest.fixture(scope="module")
def fixture_config(tmp_path_factory) -> Path:
    return write_fixture(tmp_path_factory.mktemp("w96b-scenario") / "fixture")


@pytest.fixture(scope="module")
def result(fixture_config, tmp_path_factory) -> dict[str, Any]:
    return runner.run_config(fixture_config, tmp_path_factory.mktemp("w96b-scenario-work"))


def test_runner_reuses_archives_and_verifies_every_replay(result):
    assert result["model_route"] == "ARCHIVED_PREDICTION_REUSE_NO_INFERENCE"
    assert result["execution_classification"] == "RETROSPECTIVE_MODELED_EXECUTION"
    assert result["primary_comparison"] == f"primary/{CONDITIONAL_ACCOUNTING}"
    assert len(result["folds"]) == 2
    for fold in result["folds"]:
        assert fold["support"]["common"] < fold["support"]["B0"]
        assert fold["disordered_valid_ohlc_bars"] == 1
        assert all(
            status == "PASS"
            for checks in fold["target_book_verification"].values()
            for _, status, _ in checks
        )
        for label, row in fold["runs"].items():
            for arm in ("B0", "B1"):
                summary = row[arm]
                assert summary["verification"]["disposition"] == "PASS", (label, arm)
                assert summary["complete_funding"] is None
                if label.endswith(OBSERVED_ACCOUNTING):
                    assert summary["total_return"] is None and summary["daily"] is None
                else:
                    assert summary["total_return"] is not None
                    assert "CONDITIONAL_OBSERVED_FUNDING_ONLY" in summary["flags"]
                    assert summary["unresolved_window_archive_classes"]
    capacity = result["folds"][0]["runs"]["primary/capital=100000000"]["B0"]
    assert capacity["order_status_counts"].get("PARTIAL", 0) > 0
    comparison = result["comparisons"][result["primary_comparison"]]
    assert comparison["paired_bootstrap"]["observations"] == 12
    assert result["predictive"]["cross_sections"] > 0


def test_historical_configuration_requires_a_matching_w9_6c_authorization(fixture_config, tmp_path):
    config = json.loads(fixture_config.read_text())
    config["data_class"] = "HISTORICAL_ARCHIVE"
    path = tmp_path / "historical.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="W9.6C"):
        runner.run_config(path, tmp_path)
    wrong = tmp_path / "authorization.json"
    wrong.write_text(
        json.dumps(
            {
                "authorized_phase": "W9.6C",
                "historical_archive_execution_authorized": True,
                "config_sha256": "0" * 64,
            }
        )
    )
    with pytest.raises(ValueError, match="exact frozen configuration"):
        runner.run_config(path, tmp_path, wrong)


def test_paired_bootstrap_matches_w8_4_index_construction():
    rng = np.random.default_rng(7)
    b0 = [list(rng.normal(0, 0.01, 45)), list(rng.normal(0, 0.01, 30))]
    b1 = [list(np.asarray(x) + 0.001) for x in b0]
    params = {**runner.STATISTICS, "replicates": 64}
    out = runner.paired_block_bootstrap(b0, b1, params)
    generator = np.random.default_rng(int(params["seed"]))
    means = []
    draws0, draws1 = [], []
    for fold0, fold1 in zip(b0, b1, strict=True):
        n = len(fold0)
        starts = generator.integers(0, n, size=(64, math.ceil(n / 20)))
        index = np.array([[(starts[r, j // 20] + j % 20) % n for j in range(n)] for r in range(64)])
        draws0.append(np.asarray(fold0)[index])
        draws1.append(np.asarray(fold1)[index])
    r0, r1 = np.concatenate(draws0, axis=1), np.concatenate(draws1, axis=1)
    means = r1.mean(axis=1) - r0.mean(axis=1)
    assert out["fraction_bootstrap_mean_nonpositive"] == float((means <= 0).mean())
    assert np.isclose(out["annualized_mean_difference"], 0.001 * 365)
    assert np.isclose(
        out["annualized_mean_difference_ci"][0], np.quantile(means, 0.025) * 365, rtol=0, atol=1e-15
    )


def _scenario_replay(config_path: Path, conditional: bool, tag: str = "a"):
    config = json.loads(config_path.read_text())
    fold = config["folds"][0]
    base = config_path.parent
    schedule = FoldSchedule(
        0, pd.Timestamp(fold["start_utc"]), pd.Timestamp(fold["end_exclusive_utc"])
    )
    market = pd.read_parquet(base / fold["market"]["path"])
    references, _ = reference_rows(market, fold["market"]["sha256"])
    roster = tuple(sorted(market["symbol"].unique()))
    closes = (
        pd.DataFrame(
            [{"t": r.open_at, "s": r.symbol, "c": float(r.close)} for r in references.values()]
        )
        .pivot(index="t", columns="s", values="c")
        .reindex(index=schedule.grid, columns=list(roster))
    )
    scores = pd.read_parquet(base / config["predictions"]["B1"]["path"])
    scores = scores[scores["fold"] == 0].set_index(["timestamp", "symbol"])["score_TCN_L24"]
    wide = scores.unstack("symbol").reindex(index=schedule.grid, columns=list(roster))
    clocks = tuple(schedule.grid[74::24])
    book = build_xsec_capital_targets(
        wide,
        schedule,
        closes,
        dict.fromkeys(roster, schedule.start),
        prediction_ids={key: f"p{i}" for i, key in enumerate(scores.index)},
        strategy_id="scenario-test",
        clocks=clocks,
        turnover_policy=SP550_TRACKER,
    )
    cost, terms = ScenarioCost(**config["scenarios"][0]), ScenarioTerms(**config["terms"])
    evidence = prepare_evidence(
        base / f"direct-{conditional}-{tag}.sqlite",
        "scenario-test-policy",
        "USDT",
        roster,
        schedule.start,
        schedule.end_exclusive,
        clocks,
        references,
        pd.read_parquet(base / fold["funding"]["path"]),
        cost,
        terms,
    )
    risk = runner._risk(config["risk"], config["risk"]["initial_capital"])
    times = tuple(pd.date_range(schedule.start, schedule.end_exclusive, freq="24h"))
    edges = tuple(pd.date_range(schedule.start, schedule.end_exclusive, freq="8h"))[1:]
    replay = replay_scenario(
        evidence,
        "scenario-test-policy",
        "B1",
        book.capital_targets,
        risk,
        times,
        edges,
        conditional=conditional,
    )
    accounting = CONDITIONAL_ACCOUNTING if conditional else OBSERVED_ACCOUNTING
    context: dict[str, Any] = dict(
        targets=book.capital_targets,
        evidence=evidence,
        scenario=HistoricalScenario("scenario-test-policy", conditional),
        risk_policy=risk,
        book_scope_id=f"B1-{accounting}",
        valuation_times=times,
        funding_edges=edges,
        references=references,
        cost=cost,
        terms=terms,
    )
    return replay, context


def test_scenario_verifier_rejects_modeled_quote_funding_and_classification_mutations(
    fixture_config,
):
    replay, context = _scenario_replay(fixture_config, conditional=True)
    assert verify_scenario_route(replay, **context).disposition == "PASS"
    order = next(row for row in replay.execution.orders if row.fill is not None)
    quote = replace(order.fill.quote, bid=order.fill.quote.bid - Decimal("0.01"))
    tampered = replace(order, fill=replace(order.fill, quote=quote))
    orders = tuple(tampered if row is order else row for row in replay.execution.orders)
    mutations = {
        "modeled quote not derived from its completed reference": replace(
            replay, execution=replace(replay.execution, orders=orders)
        ),
        "conditional result presented as complete funding": replace(
            replay,
            performance=replace(
                replay.performance, complete_funding=replay.performance.observed_funding
            ),
        ),
        "conditional equity with the conditional flag removed": replace(
            replay,
            reconciled=replay.reconciled[:-1]
            + (
                replace(
                    replay.reconciled[-1],
                    flags=tuple(
                        f for f in replay.reconciled[-1].flags if f != CONDITIONAL_ACCOUNTING
                    ),
                ),
            ),
        ),
    }
    accepted = [
        label
        for label, mutated in mutations.items()
        if verify_scenario_route(mutated, **context).disposition != "FAIL"
    ]
    assert not accepted, accepted
    wrong: dict[str, Any] = {
        **context,
        "scenario": HistoricalScenario("scenario-test-policy", False),
    }
    assert verify_scenario_route(replay, **wrong).disposition == "FAIL"
    observed, observed_context = _scenario_replay(fixture_config, conditional=False)
    assert verify_scenario_route(observed, **observed_context).disposition == "PASS"
    assert observed.performance.total_return is None
    inserted = replace(observed, performance=replay.performance)
    assert verify_scenario_route(inserted, **observed_context).disposition == "FAIL"


def test_scenario_evidence_refuses_an_existing_ledger(fixture_config):
    _scenario_replay(fixture_config, conditional=True, tag="reuse")
    with pytest.raises(ValueError, match="fresh ledger"):
        _scenario_replay(fixture_config, conditional=True, tag="reuse")


def test_parallel_partitions_combine_to_the_single_process_result(fixture_config, result, tmp_path):
    labels = list(result["folds"][0]["runs"])
    for directory in ("a", "b", "c"):
        (tmp_path / directory).mkdir()
    parts = [
        runner.run_config(fixture_config, tmp_path / "a", fold_indices=(0,)),
        runner.run_config(
            fixture_config, tmp_path / "b", fold_indices=(1,), run_labels=tuple(labels[:3])
        ),
        runner.run_config(
            fixture_config, tmp_path / "c", fold_indices=(1,), run_labels=tuple(labels[3:])
        ),
    ]
    assert not parts[0]["partition"]["complete"]
    combined = runner.combine_results(fixture_config, parts)
    assert combined["partition"]["complete"]
    assert combined["folds"] == result["folds"]
    assert combined["comparisons"] == result["comparisons"]
    assert combined["predictive"]["rank_ic"] == pytest.approx(result["predictive"]["rank_ic"])
    with pytest.raises(ValueError, match="Overlapping"):
        runner.combine_results(fixture_config, [parts[1], parts[1]])
