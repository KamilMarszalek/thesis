"""Adversarial C16 qualification of the integrated TCN and scenario financial routes.

Mutation families follow the W9.6B authorization section 12. Finance families are adapted
from the interrupted Codex reviewer scratch (review_oracle.finance_mutations).
"""

from collections.abc import Callable, Iterator
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest

from research.scripts import w9_6b_tcn_demo as demo
from research.serving.integrated_verification import (
    verify_financial_route,
    verify_tcn_pipeline,
)
from research.serving.tcn_capital import SP550_TRACKER, UNCAPPED_DIAGNOSTIC

HOUR = pd.Timedelta(hours=1)


def _first_changed(rows: tuple, predicate: Callable, change: Callable) -> tuple:
    index = next(i for i, row in enumerate(rows) if predicate(row))
    return rows[:index] + (change(rows[index]),) + rows[index + 1 :]


@pytest.fixture(scope="module")
def tcn(tmp_path_factory):
    fixture = demo.Fixture(tmp_path_factory.mktemp("w96b-adversarial-tcn"))
    return {
        "fixture": fixture,
        "baseline": fixture.run(),
        "tracked": fixture.run(turnover_policy=SP550_TRACKER),
        "incomplete": fixture.run(checkpoint=fixture.incomplete_checkpoint),
    }


def _verify(tcn, result, **options):
    return verify_tcn_pipeline(result, **tcn["fixture"].context(**options))


def _finance(tcn, replay, targets, **options):
    context = tcn["fixture"].context(**options)
    for key in ("model", "sources", "schedule", "admission_source", "decision_clocks"):
        context.pop(key)
    context.pop("turnover_policy")
    return verify_financial_route(replay, targets=targets, **context)


def test_valid_routes_pass_through_the_actual_verifier(tcn):
    assert _verify(tcn, tcn["baseline"]).disposition == "PASS"
    assert _verify(tcn, tcn["tracked"], turnover_policy=SP550_TRACKER).disposition == "PASS"
    incomplete = _verify(tcn, tcn["incomplete"], checkpoint=tcn["fixture"].incomplete_checkpoint)
    assert incomplete.disposition == "PASS" and incomplete.funding == "UNKNOWN_EXPOSED"
    assert tcn["incomplete"].replay.performance.total_return is None


def _tcn_model_and_input_mutations(tcn) -> Iterator[tuple[str, Any, dict[str, Any]]]:
    result = tcn["baseline"]
    first = result.predictions[0]
    batch = result.inputs[-1]
    for label, updates in (
        ("incorrect model output", {"score": first.score + 0.25}),
        ("in-tolerance coherent score substitution", {"score": first.score + 5e-8}),
        ("wrong input tensor identity", {"tensor_id": "sha256:" + "0" * 64}),
        ("wrong checkpoint binding", {"binding_id": "sha256:" + "1" * 64}),
        ("wrong activation", {"activation_id": "sha256:" + "2" * 64}),
        (
            "incorrect cross-sectional source membership",
            {"source_members": first.source_members[1:]},
        ),
        ("incorrect ready roster", {"ready_roster": first.ready_roster[1:]}),
        ("future information cutoff", {"cutoff": first.cutoff + HOUR}),
        ("prediction available after finalization", {"available_at": first.origin + 3 * HOUR}),
    ):
        yield (
            label,
            replace(result, predictions=(replace(first, **updates),) + result.predictions[1:]),
            {},
        )
    values = batch.values.copy()
    values[0, 0, -1] += np.float32(0.125)
    yield (
        "wrong feature tensor values",
        replace(result, inputs=result.inputs[:-1] + (replace(batch, values=values),)),
        {},
    )
    yield "wrong model or checkpoint", result, {"reverse": True}


def _tcn_allocation_and_replay_mutations(tcn) -> Iterator[tuple[str, Any, dict[str, Any]]]:
    result = tcn["baseline"]
    book = result.target_book
    members = book.support.members.copy()
    stamp = members.index[np.flatnonzero(members.any(axis=1).to_numpy())[0]]
    name = next(column for column in members.columns if members.loc[stamp, column])
    members.loc[stamp, name] = False
    yield (
        "incorrect admitted membership",
        replace(result, target_book=replace(book, support=replace(book.support, members=members))),
        {},
    )
    ranks = book.support.ranks.copy()
    ranks.loc[stamp, name] = 0.0123
    yield (
        "incorrect H72 ranking",
        replace(result, target_book=replace(book, support=replace(book.support, ranks=ranks))),
        {},
    )
    # Tie handling: move the leg from the canonical near-tie winner to the alternative name.
    weights = book.sleeves.weights.copy()
    short = weights[weights < 0]
    (origin, chosen), value = next(iter(short.items()))
    alternative = next(
        s for s in book.support.ranks.columns if (origin, s) not in weights.index and s != chosen
    )
    moved = weights.drop((origin, chosen))
    moved.loc[(origin, alternative)] = value
    yield (
        "incorrect tie or leg membership",
        replace(
            result,
            target_book=replace(book, sleeves=replace(book.sleeves, weights=moved.sort_index())),
        ),
        {},
    )
    flipped = book.sleeves.weights.copy()
    flipped.iloc[0] *= -1
    yield (
        "incorrect long/short weight",
        replace(result, target_book=replace(book, sleeves=replace(book.sleeves, weights=flipped))),
        {},
    )
    desired = book.desired.copy()
    desired.iloc[-1, 1] += 0.05
    yield (
        "wrong sleeve aggregation",
        replace(result, target_book=replace(book, desired=desired)),
        {},
    )
    targets = _first_changed(
        book.capital_targets,
        lambda row: bool(row.weight),
        lambda row: replace(row, weight=-row.weight),
    )
    yield (
        "incorrect capital target weight",
        replace(result, target_book=replace(book, capital_targets=targets)),
        {},
    )
    targets = _first_changed(
        book.capital_targets,
        lambda row: bool(row.weight),
        lambda row: replace(row, finalized_at=row.finalized_at - HOUR),
    )
    yield (
        "wrong target timing",
        replace(result, target_book=replace(book, capital_targets=targets)),
        {},
    )
    a, b = next(
        (x, y)
        for x, y in zip(book.capital_targets, book.capital_targets[1:], strict=False)
        if x.decision_at == y.decision_at and x.weight != y.weight
    )
    swapped = tuple(
        replace(row, symbol=b.symbol)
        if row is a
        else replace(row, symbol=a.symbol)
        if row is b
        else row
        for row in book.capital_targets
    )
    yield (
        "wrong instrument mapping",
        replace(result, target_book=replace(book, capital_targets=swapped)),
        {},
    )
    yield (
        "tracked policy mislabeled as uncapped",
        tcn["tracked"],
        {"turnover_policy": UNCAPPED_DIAGNOSTIC},
    )
    tracked = tcn["tracked"]
    altered = tracked.target_book.tracked.copy()
    altered.iloc[-1, 0] += 1e-6
    yield (
        "incorrect turnover tracker book",
        replace(tracked, target_book=replace(tracked.target_book, tracked=altered)),
        {"turnover_policy": SP550_TRACKER},
    )
    yield "replay of different targets", replace(result, replay=tcn["tracked"].replay), {}
    future = tcn["fixture"].run(checkpoint=tcn["fixture"].scenario.append_future())
    yield "later reconciled evidence substituted", replace(result, replay=future.replay), {}
    yield (
        "complete performance claimed despite unresolved funding",
        replace(
            tcn["incomplete"],
            replay=replace(tcn["incomplete"].replay, performance=result.replay.performance),
        ),
        {"checkpoint": tcn["fixture"].incomplete_checkpoint},
    )


def _assert_tcn_mutations_rejected(tcn, mutations: Iterator[tuple[str, Any, dict[str, Any]]]):
    failures = []
    for label, mutated, options in mutations:
        report = _verify(tcn, mutated, **options)
        if report.disposition != "FAIL":
            failures.append(label)
    assert not failures, failures


def test_tcn_model_and_input_mutations_are_rejected(tcn):
    _assert_tcn_mutations_rejected(tcn, _tcn_model_and_input_mutations(tcn))


def test_tcn_allocation_and_replay_mutations_are_rejected(tcn):
    _assert_tcn_mutations_rejected(tcn, _tcn_allocation_and_replay_mutations(tcn))


def finance_mutations(replay: Any) -> Iterator[tuple[str, Any]]:
    def with_fill(row):
        return row.fill is not None

    def order_mutation(fn):
        return replace(
            replay,
            execution=replace(
                replay.execution, orders=_first_changed(replay.execution.orders, with_fill, fn)
            ),
        )

    def fill_mutation(fn):
        return order_mutation(lambda row: replace(row, fill=fn(row.fill)))

    filled = next(row for row in replay.execution.orders if row.fill is not None)
    change = replay.execution.history.changes[0]
    funding = replay.reconciled_funding
    cash = next(row for row in funding.cashflows if row.amount)
    yield (
        "order before eligibility",
        order_mutation(
            lambda row: replace(
                row,
                order=replace(row.order, attempt_at=row.order.target.submitted_at - HOUR / 3600),
            )
        ),
    )
    yield (
        "fill before eligibility",
        fill_mutation(
            lambda fill: replace(
                fill, executed_at=fill.admission.order.earliest_execution_at - pd.Timedelta(1, "ns")
            )
        ),
    )
    yield (
        "fill beyond requested or admitted quantity",
        fill_mutation(
            lambda fill: replace(fill, quantity=fill.admission.order.requested_quantity + 1)
        ),
    )
    yield (
        "excess modeled liquidity",
        fill_mutation(
            lambda fill: replace(fill, quantity=max(fill.quote.ask_size, fill.quote.bid_size) + 1)
        ),
    )
    yield (
        "duplicate fill",
        replace(
            replay, execution=replace(replay.execution, orders=replay.execution.orders + (filled,))
        ),
    )
    yield (
        "invented fill source",
        order_mutation(
            lambda row: replace(
                row,
                order=replace(
                    row.order, target=replace(row.order.target, source_target_id="invented-size")
                ),
            )
        ),
    )
    yield (
        "position change without execution",
        replace(
            replay,
            execution=replace(
                replay.execution,
                history=replace(
                    replay.execution.history,
                    changes=replay.execution.history.changes
                    + (
                        replace(
                            change,
                            post_position_id="without-fill",
                            post_quantity=change.post_quantity + 1,
                        ),
                    ),
                ),
            ),
        ),
    )
    yield (
        "incorrect funding ownership",
        replace(
            replay,
            reconciled_funding=replace(
                funding,
                cashflows=_first_changed(
                    funding.cashflows,
                    lambda row: row is cash,
                    lambda row: replace(
                        row, ownership=replace(row.ownership, quantity=row.ownership.quantity + 1)
                    ),
                ),
            ),
        ),
    )
    yield (
        "incorrect funding sign",
        replace(
            replay,
            reconciled_funding=replace(
                funding,
                cashflows=_first_changed(
                    funding.cashflows,
                    lambda row: row is cash,
                    lambda row: replace(row, amount=-row.amount),
                ),
            ),
        ),
    )
    yield (
        "duplicate funding",
        replace(replay, reconciled_funding=replace(funding, cashflows=funding.cashflows + (cash,))),
    )
    yield (
        "duplicate funding recognition",
        replace(
            replay, funding_recognition=replay.funding_recognition + replay.funding_recognition[-1:]
        ),
    )
    yield "duplicate fee", fill_mutation(lambda fill: replace(fill, fee=2 * fill.fee))
    last = replay.reconciled[-1]
    yield (
        "incorrect realized P&L",
        replace(
            replay,
            reconciled=replay.reconciled[:-1]
            + (replace(last, realized_pnl=last.realized_pnl + 1),),
        ),
    )
    yield (
        "incorrect marked equity",
        replace(
            replay, reconciled=replay.reconciled[:-1] + (replace(last, equity=last.wallet + 1),)
        ),
    )
    yield (
        "incorrect capital-dependent sizing",
        replace(
            replay,
            sizing=_first_changed(
                replay.sizing,
                lambda row: bool(row.requested_quantity),
                lambda row: replace(row, requested_quantity=row.requested_quantity + 1),
            ),
        ),
    )
    yield (
        "future account state in earlier sizing",
        replace(
            replay,
            sizing=(replace(replay.sizing[0], account=replay.valuations[-1]),) + replay.sizing[1:],
        ),
    )

    def basis(row):
        holdings = _first_changed(
            row.account.holdings,
            lambda hold: bool(hold.lot.quantity),
            lambda hold: replace(hold, lot=replace(hold.lot, entry_price=hold.lot.entry_price + 1)),
        )
        return replace(row, account=replace(row.account, holdings=holdings))

    yield (
        "wrong entry basis",
        replace(
            replay,
            sizing=_first_changed(
                replay.sizing,
                lambda row: any(bool(h.lot.quantity) for h in row.account.holdings),
                basis,
            ),
        ),
    )
    perf = replay.performance
    yield (
        "incorrect total return",
        replace(
            replay, performance=replace(perf, total_return=perf.total_return + Fraction(1, 10**6))
        ),
    )
    yield "incorrect fees total", replace(replay, performance=replace(perf, fees=perf.fees + 1))


def test_tcn_finance_mutations_are_rejected(tcn):
    replay, targets = tcn["baseline"].replay, tcn["baseline"].target_book.capital_targets
    assert _finance(tcn, replay, targets).disposition == "PASS"
    failures = [
        label
        for label, mutated in finance_mutations(replay)
        if _finance(tcn, mutated, targets).disposition != "FAIL"
    ]
    assert not failures, failures
