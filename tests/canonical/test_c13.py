from dataclasses import replace
from datetime import timedelta

import pandas as pd
import pytest

from crypto_quant.execution.book_replay import (
    DesiredRow,
    MarketRow,
    SourceAvailability,
    desired_from_c12,
    desired_stream_sha256,
    market_tape_sha256,
    replay,
)
from crypto_quant.execution.book_tracking import HOURLY_TURNOVER_CAP
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import CAUSAL_TIE_POLICY_ID, CAUSAL_TIE_POLICY_SHA256
from crypto_quant.portfolio.sleeves.xsec_weights import TargetWeights, blend_targets

HOUR = timedelta(hours=1)
B = 1 / 365
FEE = 0.0015


def fixture(weights, prices, *, fold=0, start="2025-01-01T00:00:00Z", symbols=None):
    start = pd.Timestamp(start)
    schedule = FoldSchedule(fold, start, start + len(prices) * HOUR)
    symbols = symbols if symbols is not None else ("A", "B")[: len(prices[0])]
    sources = {symbol: f"synthetic.perpetual:{symbol}" for symbol in symbols}
    desired, tape = [], []
    for timestamp, weight_row, price_row in zip(schedule.grid, weights, prices, strict=True):
        for symbol, weight, price in zip(symbols, weight_row, price_row, strict=True):
            close = timestamp + HOUR
            desired.append(
                DesiredRow(
                    fold,
                    timestamp,
                    symbol,
                    sources[symbol],
                    CAUSAL_TIE_POLICY_ID,
                    CAUSAL_TIE_POLICY_SHA256,
                    timestamp,
                    close,
                    weight,
                    "XSEC+B3",
                )
            )
            tape.append(
                MarketRow(
                    fold,
                    timestamp,
                    symbol,
                    sources[symbol],
                    price,
                    price is not None,
                    close,
                    SourceAvailability.VERIFIED,
                )
            )
    return schedule, desired, tape, sources


def run(inputs, digest=None, *, target_digest=None):
    schedule, desired, tape, sources = inputs
    return replay(
        schedule,
        desired,
        tape,
        sources=sources,
        expected_tape_sha256=digest if digest is not None else market_tape_sha256(tape),
        expected_desired_sha256=(
            target_digest if target_digest is not None else desired_stream_sha256(desired)
        ),
    )


def c12_targets(schedule, arm, entries):
    index = pd.MultiIndex.from_tuples(
        [(schedule.start, symbol) for symbol, _ in entries], names=["timestamp", "symbol"]
    )
    series = pd.Series([weight for _, weight in entries], index=index, dtype=float)
    return TargetWeights(schedule, arm, series)


def test_single_entry_below_cap_and_no_terminal_liquidation():
    result = run(fixture([(B / 2,)], [(8.0,)]))
    row = result.terminal
    (position,) = row.positions
    assert HOURLY_TURNOVER_CAP == B
    assert position.previous_mark is None
    assert position.mark == 8
    assert position.pre_quantity == 0
    assert position.post_quantity == pytest.approx(B / 16)
    assert position.post_notional == pytest.approx(B / 2)
    assert row.discretionary_turnover == pytest.approx(B / 2)
    assert row.forced_turnover == 0
    assert row.fee == pytest.approx(FEE * B / 2)
    assert row.price_pnl == 0
    assert row.timestamp + HOUR == row.use_at == result.schedule.end_exclusive
    assert len(result.steps) == 1


def test_hand_calculated_four_hour_shared_inventory():
    result = run(
        fixture(
            [(B / 2, -B / 4), (3 * B, -9 * B / 8), (5 * B, 13 * B / 12), (0, B / 6)],
            [(8, 16), (16, 8), (None, 16), (None, 32)],
        )
    )
    expected = (
        ((B / 2, -B / 4), 0, 3 * B / 4, 0, 3 * B / 4, 1, 0),
        ((5 * B / 3, -11 * B / 24), 5 * B / 8, B, 0, 3 * B, 1 / 3, 9 * B / 8),
        ((0, B / 12), -11 * B / 24, B, 5 * B / 3, 2 * B, 1 / 2, 11 * B / 12),
        ((0, B / 6), B / 12, 0, 0, 0, 1, B / 6),
    )
    for step, (post, pnl, traded, forced, wanted, alpha, pre_gross) in zip(
        result.steps, expected, strict=True
    ):
        assert tuple(p.post_notional for p in step.positions) == pytest.approx(post, abs=1e-17)
        assert step.price_pnl == pytest.approx(pnl, abs=1e-17)
        assert step.discretionary_turnover == pytest.approx(traded, abs=1e-17)
        assert step.forced_turnover == pytest.approx(forced, abs=1e-17)
        assert step.turnover == pytest.approx(traded + forced, abs=1e-17)
        assert step.fee == pytest.approx(FEE * (traded + forced), abs=1e-17)
        assert step.cost == -step.fee
        assert step.price_less_fees == pytest.approx(pnl - step.fee, abs=1e-17)
        assert step.desired_turnover == pytest.approx(wanted, abs=1e-17)
        assert step.alpha == pytest.approx(alpha)
        assert step.pre_gross == pytest.approx(pre_gross, abs=1e-17)
        assert step.net == pytest.approx(sum(post), abs=1e-17)
        assert step.gross == pytest.approx(sum(map(abs, post)), abs=1e-17)
        assert step.cash_proxy == pytest.approx(1 - sum(map(abs, post)))
        assert step.tracking_error == pytest.approx(
            sum(abs(p.desired_weight - n) for p, n in zip(step.positions, post, strict=True)),
            abs=1e-17,
        )
        for pos in step.positions:
            assert pos.pre_notional == pytest.approx(pos.pre_quantity * (pos.mark or 0))
            assert pos.carried_notional == pytest.approx(
                pos.pre_quantity * (pos.previous_mark or 0)
            )
            assert pos.post_quantity - pos.pre_quantity == pytest.approx(
                (pos.forced_trade + pos.discretionary_trade) / (pos.mark or 1), abs=1e-17
            )
    moved = result.steps[1].positions
    assert moved[0].pre_quantity == pytest.approx(B / 16)
    assert moved[1].pre_quantity == pytest.approx(-B / 64)
    assert moved[0].discretionary_trade == pytest.approx(2 * B / 3)
    assert moved[1].discretionary_trade == pytest.approx(-B / 3)
    exit_a, trade_b = result.steps[2].positions
    assert exit_a.previous_mark == exit_a.mark == 16
    assert not exit_a.price_valid
    assert exit_a.forced_trade == pytest.approx(-5 * B / 3)
    assert exit_a.post_quantity == 0
    assert trade_b.discretionary_trade == pytest.approx(B)
    assert result.forced_exits == 1
    assert result.steps[0].longs == result.steps[0].shorts == 1
    assert result.steps[1].largest == pytest.approx(5 * B / 3)
    assert result.terminal.positions[1].post_quantity == pytest.approx(B / 192)


def test_no_unused_hourly_budget_carry_or_rebalance_when_already_at_target():
    result = run(fixture([(0,), (3 * B,), (B,)], [(8,), (8,), (8,)]))
    first, second, third = result.steps
    assert first.discretionary_turnover == 0
    assert second.discretionary_turnover == pytest.approx(B)
    assert second.alpha == pytest.approx(1 / 3)
    assert third.discretionary_turnover == pytest.approx(0, abs=1e-17)
    assert third.positions[0].pre_quantity == third.positions[0].post_quantity


def test_c12_shared_target_netting_and_missing_score_during_cohort():
    schedule, _, tape, sources = fixture([(0, 0)] * 5, [(8, 16)] * 5)
    xsec = c12_targets(schedule, "XSEC", [("A", 24 * B), ("B", -12 * B)])
    b3 = c12_targets(schedule, "B3", [("A", -24 * B), ("B", 6 * B)])
    with pytest.raises(ValueError, match="joint"):
        desired_from_c12(xsec, sources)
    rows = desired_from_c12(blend_targets(xsec, b3), sources)
    result = run((schedule, rows, tape, sources))
    early, warmup, entry, persistence, terminal = result.steps
    assert early.turnover == warmup.turnover == 0
    assert entry.timestamp == schedule.start + 2 * HOUR
    assert entry.target_finalized_at == entry.timestamp
    assert entry.use_at == schedule.start + 3 * HOUR
    assert entry.positions[0].desired_weight == 0
    assert entry.positions[1].desired_weight == pytest.approx(-B / 4)
    assert entry.discretionary_turnover == pytest.approx(B / 4)
    assert persistence.turnover == terminal.turnover == 0
    assert entry.positions[1].post_quantity == terminal.positions[1].post_quantity
    assert result.forced_exits == 0


def test_fold_reset_with_empty_signal_book_and_verified_absence():
    first = run(fixture([(B / 2,)], [(8,)]))
    schedule, _, tape, sources = fixture(
        [(0,), (0,)], [(None,), (32,)], fold=1, start="2025-01-01T01:00:00Z"
    )
    empty = c12_targets(schedule, "XSEC+B3", [])
    second = run((schedule, desired_from_c12(empty, sources), tape, sources))
    assert first.terminal.positions[0].post_quantity > 0
    assert second.steps[0].positions[0].mark is None
    assert second.steps[1].positions[0].previous_mark is None
    assert all(p.positions[0].post_quantity == p.turnover == p.price_pnl == 0 for p in second.steps)


def test_zero_target_with_valid_price_unwinds_only_under_discretionary_cap():
    result = run(fixture([(B,), (0,)], [(8,), (16,)]))
    row = result.terminal
    assert row.positions[0].post_notional == pytest.approx(B)
    assert row.discretionary_turnover == pytest.approx(B)
    assert row.forced_turnover == 0
    assert row.price_pnl == pytest.approx(B)


def test_replay_is_invariant_under_tape_and_target_row_permutations():
    inputs = fixture([(B, -B), (B, 0)], [(8, 16), (32, None)], symbols=("Z", "A"))
    schedule, desired, tape, sources = inputs
    digest = market_tape_sha256(tape)
    assert market_tape_sha256(tape[::-1]) == digest
    permuted = run((schedule, desired[::-1], tape[::-1], dict(reversed(list(sources.items())))))
    original = run(inputs, digest)
    assert original == permuted
    assert original.symbols == ("A", "Z")


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"policy_id": "SP550_B1_LEGACY_FOLD_WIDE_TIES_V1"}, "policy"),
        ({"policy_id": "SP550_B1_RETROSPECTIVE_COMMON_SUPPORT_LEXICAL_TIES_V1"}, "policy"),
        ({"policy_sha256": "0" * 64}, "policy"),
        ({"arm": "XSEC"}, "joint"),
        ({"source_id": "synthetic.spot:A"}, "source"),
        ({"fold": 1}, "fold"),
        ({"timestamp": pd.Timestamp("2025-01-01T00:00:00")}, "UTC"),
        ({"timestamp": pd.Timestamp("2025-01-01T00:01:00Z")}, "hour"),
        ({"timestamp": pd.Timestamp("2025-01-01T01:00:00Z")}, "key"),
        ({"use_at": pd.Timestamp("2025-01-01T00:00:00Z")}, "close"),
        ({"use_at": pd.Timestamp("2025-01-01T02:00:00Z")}, "close"),
        ({"finalized_at": pd.Timestamp("2025-01-01T02:00:00Z")}, "finaliz"),
        ({"finalized_at": pd.Timestamp("2025-01-01T00:05:00Z")}, "finaliz"),
        ({"weight": float("nan")}, "finite"),
        ({"weight": float("inf")}, "finite"),
        ({"weight": True}, "finite"),
        ({"weight": "0.001"}, "finite"),
    ],
)
def test_invalid_desired_rows(changes, error):
    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    with pytest.raises(ValueError, match=error):
        run(
            (schedule, [replace(desired[0], **changes)], tape, sources),
            target_digest=desired_stream_sha256(desired),
        )


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"availability": SourceAvailability.UNKNOWN}, "availability"),
        ({"available_at": None}, "UTC"),
        ({"available_at": pd.Timestamp("2025-01-01T01:00:01Z")}, "close"),
        ({"available_at": pd.Timestamp("2025-01-01T00:59:59Z")}, "close"),
        ({"source_id": "other.venue:A"}, "source"),
        ({"fold": True}, "fold"),
        ({"timestamp": pd.NaT}, "UTC"),
        ({"price": 0.0}, "positive"),
        ({"price": -1.0}, "positive"),
        ({"price": float("nan")}, "finite"),
        ({"price": float("inf")}, "finite"),
        ({"price": "8"}, "finite"),
        ({"price": True}, "finite"),
        ({"price_valid": False}, "price"),
        ({"price": None}, "price"),
    ],
)
def test_invalid_market_observations(changes, error):
    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    with pytest.raises(ValueError, match=error):
        run((schedule, desired, [replace(tape[0], **changes)], sources), market_tape_sha256(tape))


@pytest.mark.parametrize("stream", ["desired", "tape"])
@pytest.mark.parametrize("error", ["duplicate", "missing"])
def test_exact_dense_keys(stream, error):
    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    rows = desired if stream == "desired" else tape
    market_pin = market_tape_sha256(tape)
    target_pin = desired_stream_sha256(desired)
    if error == "duplicate":
        rows.append(rows[0])
    else:
        rows.clear()
    with pytest.raises(ValueError, match=error):
        run((schedule, desired, tape, sources), market_pin, target_digest=target_pin)


def test_market_tape_pin_rejects_valid_but_modified_price():
    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    pin = market_tape_sha256(tape)
    with pytest.raises(ValueError, match="digest"):
        run((schedule, desired, [replace(tape[0], price=16.0)], sources), pin)


def test_tiny_positive_mark_cannot_publish_an_infinite_quantity():
    inputs = fixture([(B,)], [(5e-324,)])
    with pytest.raises(ValueError, match="nonfinite"):
        run(inputs)


def test_target_and_tape_keys_match_the_exact_archival_symbol():
    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    with pytest.raises(ValueError, match="key"):
        run((schedule, desired, [replace(tape[0], symbol="a")], sources), market_tape_sha256(tape))


def test_target_pin_rejects_relabelled_or_different_c12_weights():
    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    trusted = desired_stream_sha256(desired)
    substituted = [replace(desired[0], weight=-B)]
    with pytest.raises(ValueError, match="Desired stream digest"):
        run((schedule, substituted, tape, sources), target_digest=trusted)


def test_verified_tape_at_archived_close_or_earlier_confirmed_absence():
    schedule, desired, tape, sources = fixture([(B,), (B,)], [(8,), (None,)])
    archived_close = tape[0].timestamp + HOUR - timedelta(milliseconds=1)
    prior_confirmed_absence = tape[1].timestamp
    tape = [
        replace(tape[0], available_at=archived_close),
        replace(tape[1], available_at=prior_confirmed_absence),
    ]
    first, second = run((schedule, desired, tape, sources)).steps
    assert first.positions[0].market_available_at == archived_close
    assert second.positions[0].market_available_at == prior_confirmed_absence
    assert second.positions[0].mark == 8
    assert second.forced_turnover == pytest.approx(B)
    assert second.positions[0].carried_notional == first.positions[0].post_notional


def test_unknown_missing_price_never_performs_a_forced_exit():
    schedule, desired, tape, sources = fixture([(B,), (B,)], [(8,), (None,)])
    trusted = market_tape_sha256(tape)
    tape[1] = replace(tape[1], availability=SourceAvailability.UNKNOWN)
    with pytest.raises(ValueError, match="availability"):
        run((schedule, desired, tape, sources), trusted)


def test_numeric_subclasses_cannot_supply_different_authenticated_and_executed_values():
    class ChangingFloat(float):
        calls = 0

        def __float__(self):
            self.calls += 1
            return 8.0 if self.calls == 1 else 16.0

    schedule, desired, tape, sources = fixture([(B,)], [(8,)])
    trusted = market_tape_sha256(tape)
    untrusted = replace(tape[0], price=ChangingFloat(8))
    with pytest.raises(ValueError, match="finite binary64"):
        run((schedule, desired, [untrusted], sources), trusted)
