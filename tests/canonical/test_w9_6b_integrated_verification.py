"""Mutation gates for the independent integrated financial verifier."""

from dataclasses import replace
from fractions import Fraction
from typing import Any

from crypto_quant.execution.capital_replay import CapitalTarget
from research.scripts.w9_5b_capital_demo import CapitalScenario, at


def test_verifier_checks_authenticated_sizing_and_marked_equity(tmp_path):
    from research.serving import integrated_verification

    scenario = CapitalScenario(
        tmp_path, filename="verify.sqlite", slippage_bps="50", fee_bps="10", mark_age=1000
    )
    scenario.mark("AAA", 0, 100)
    scenario.quote("AAA", 12, bid="99", ask="100")
    for symbol in ("AAA", "BBB"):
        scenario.witness(symbol, 0, 100)
    target = CapitalTarget("AAA-test", "AAA", at(9), at(10), Fraction("0.3"))
    replay = scenario.run([target], (0, 50, 100), (100,))
    evidence: dict[str, Any] = dict(
        targets=(target,),
        ledger=scenario.ledger,
        checkpoint=replay.execution.checkpoint,
        roster=scenario.instruments,
        catalog_source_id="catalog",
        catalog_records=tuple(scenario.records),
        execution_policy=scenario.execution_policy,
        risk_policy=scenario.risk_policy,
        book_scope_id="w9-5b-account",
        valuation_times=tuple(map(at, (0, 50, 100))),
        funding_edges=(at(100),),
    )
    valid = integrated_verification.verify_financial_route(replay, **evidence)
    assert valid.disposition == "PASS", [check for check in valid.checks if check.status != "PASS"]
    wrong_sizing = replace(replay.sizing[0], requested_quantity=Fraction(31))
    corrupted = replace(replay, sizing=(wrong_sizing,))
    assert (
        integrated_verification.verify_financial_route(corrupted, **evidence).disposition == "FAIL"
    )
    corrupted = replace(
        replay,
        reconciled=(*replay.reconciled[:-1], replace(replay.reconciled[-1], equity=Fraction(1))),
    )
    assert (
        integrated_verification.verify_financial_route(corrupted, **evidence).disposition == "FAIL"
    )
