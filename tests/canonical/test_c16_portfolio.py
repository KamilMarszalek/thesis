"""C16 synthetic C12–C14 pipeline, starting at the score and B3 anchor inputs."""

from fractions import Fraction

import pandas as pd
import pytest

from crypto_quant.accounting.funding import funding_events as c14
from crypto_quant.execution.book_replay import (
    BookReplay,
    MarketRow,
    SourceAvailability,
    desired_from_c12,
    desired_stream_sha256,
    market_tape_sha256,
    replay,
)
from crypto_quant.portfolio.sleeves import b3_signals, xsec_weights
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule

START = pd.Timestamp("2036-01-01T00:00:00Z")
HOUR = pd.Timedelta(hours=1)
MS = pd.Timedelta(milliseconds=1)
NS = pd.Timedelta(nanoseconds=1)
SYMBOLS = tuple(f"S{i:02d}" for i in range(20))
SCORES = (-3, -2, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 3, 1)
ANCHORS = (0, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1)
LONG = "S18"
SHORT = "S00"
ZERO_RATE_LONG = "S14"

# The synthetic score median is zero. XSEC strengths sum to 8 per leg. The
# B3 quintiles select four names per leg and each selected anchor weighs 1/8.
XSEC_NUMERATORS = {
    "S00": -3,
    "S01": -2,
    "S02": -2,
    "S03": -1,
    "S15": 1,
    "S16": 2,
    "S17": 2,
    "S18": 3,
}
B3_NUMERATORS = {
    "S01": -1,
    "S02": -1,
    "S03": -1,
    "S04": -1,
    "S14": 1,
    "S16": 1,
    "S17": 1,
    "S18": 1,
}
BLEND_NUMERATORS = {
    "S00": -3,
    "S01": -4,
    "S02": -4,
    "S03": -3,
    "S04": -2,
    "S14": 2,
    "S15": 1,
    "S16": 4,
    "S17": 4,
    "S18": 5,
}

# Independent exact-rational oracle for the execution and funding checkpoints.
CAP = Fraction(1, 365)
FEE = Fraction(15, 10000)
FIRST_LONG = 5 * CAP / 32
FIRST_SHORT = -3 * CAP / 32
MOVED_LONG = 16 * FIRST_LONG
PRICE_PNL = MOVED_LONG - FIRST_LONG
SECOND_ALPHA = CAP / (Fraction(1, 12) - (CAP + PRICE_PNL))
EXIT_LONG = MOVED_LONG + SECOND_ALPHA * (Fraction(5, 384) - MOVED_LONG)
UNKNOWN_SHORT = FIRST_SHORT + SECOND_ALPHA * (Fraction(-3, 384) - FIRST_SHORT)
TERMINAL_GROSS = 27 * CAP / 32 - (EXIT_LONG - MOVED_LONG)


def _frames(grid: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = pd.DataFrame([SCORES] * len(grid), index=grid, columns=SYMBOLS, dtype=float)
    anchors = pd.DataFrame([ANCHORS] * len(grid), index=grid, columns=SYMBOLS, dtype=float)
    return scores, anchors


def _primary_inputs(
    score_hours: int,
) -> tuple[FoldSchedule, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    schedule = FoldSchedule(0, START, START + 96 * HOUR)
    scores, anchors = _frames(schedule.grid[:score_hours])
    closes = pd.DataFrame(8.0, index=schedule.grid, columns=SYMBOLS)
    return schedule, scores, anchors, closes


def _replay(targets: xsec_weights.TargetWeights, closes: pd.DataFrame) -> BookReplay:
    sources = {symbol: f"c16:synthetic:perpetual:{symbol}" for symbol in SYMBOLS}
    schedule = targets.schedule
    desired = desired_from_c12(targets, sources)
    tape = []
    for stamp in schedule.grid:
        for symbol in SYMBOLS:
            close = float(closes.at[stamp, symbol])
            valid = not pd.isna(close)
            tape.append(
                MarketRow(
                    schedule.fold,
                    stamp,
                    symbol,
                    sources[symbol],
                    close if valid else None,
                    valid,
                    stamp + HOUR - MS,
                    SourceAvailability.VERIFIED,
                )
            )
    return replay(
        schedule,
        desired,
        tape,
        sources=sources,
        expected_tape_sha256=market_tape_sha256(tape),
        expected_desired_sha256=desired_stream_sha256(desired),
    )


def _targets(
    schedule: FoldSchedule,
    scores: pd.DataFrame,
    anchors: pd.DataFrame,
    closes: pd.DataFrame,
) -> xsec_weights.TargetWeights:
    archive = dict.fromkeys(SYMBOLS, START)
    support = xsec_weights.prepare_futures(
        scores, schedule, closes, archive, schedule.end_exclusive
    )
    return xsec_weights.blend_targets(
        xsec_weights.weights_from_support(support),
        b3_signals.weights_from_anchors(support, anchors),
    )


@pytest.fixture(scope="module")
def causal_book() -> BookReplay:
    schedule, scores, anchors, closes = _primary_inputs(72)
    closes.loc[schedule.grid[74], LONG] = 128.0
    closes.loc[schedule.grid[75] :, LONG] = float("nan")
    return _replay(_targets(schedule, scores, anchors, closes), closes)


@pytest.fixture(scope="module")
def causal_reset_book(causal_book: BookReplay) -> BookReplay:
    start = causal_book.schedule.end_exclusive
    schedule = FoldSchedule(1, start, start + 24 * HOUR)
    scores, anchors = _frames(pd.date_range(START, schedule.grid[-1], freq="h"))
    closes = pd.DataFrame(16.0, index=schedule.grid, columns=SYMBOLS)
    closes.loc[start, LONG] = float("nan")
    return _replay(_targets(schedule, scores, anchors, closes), closes)


def _settle(
    book: BookReplay,
    events: dict[tuple[int, str], tuple[tuple[pd.Timestamp, float], ...]],
    unknowns: frozenset[tuple[int, str]],
) -> c14.FundingReplay:
    schedule = book.schedule
    provenance = "fa" * 32
    instruments = tuple(
        c14.FundingInstrument(
            symbol,
            f"c16:synthetic:perpetual:{symbol}",
            f"c16:settlements:{symbol}",
            f"c16:epoch:{symbol}",
            schedule.start - HOUR,
            schedule.end_exclusive,
        )
        for symbol in SYMBOLS
    )
    intervals = []
    for hour, stamp in enumerate(schedule.grid):
        for item in instruments:
            key = hour, item.symbol
            known = key not in unknowns
            settlements = tuple(
                c14.FundingEvent(
                    schedule.fold,
                    item.symbol,
                    item.funding_source_id,
                    item.epoch_id,
                    instant,
                    rate,
                    c14.FundingReceipt(provenance, instant + HOUR),
                )
                for instant, rate in events.get(key, ())
            )
            intervals.append(
                c14.FundingInterval(
                    schedule.fold,
                    stamp,
                    item.symbol,
                    item.funding_source_id,
                    item.epoch_id,
                    c14.FundingCoverage.COMPLETE if known else c14.FundingCoverage.UNKNOWN,
                    c14.FundingReceipt(provenance, stamp + 2 * HOUR) if known else None,
                    settlements,
                )
            )
    rows = tuple(intervals)
    pin = c14.funding_tape_sha256(schedule, book.tape_sha256, instruments, rows)
    return c14.canonical_funding(
        book, c14.FundingEvents(schedule, book.tape_sha256, instruments, rows, pin)
    )


def funding_for_causal_book(
    book: BookReplay,
    *,
    include_unknown: bool = False,
) -> c14.FundingReplay:
    u74, u75, u76 = book.schedule.grid[74:77]
    events = {
        (73, SHORT): ((u74 - MS, 0.25),),
        (74, LONG): ((u74 - MS + NS, 0.125), (u75 - MS, -0.0625)),
        (74, SHORT): ((u74 + 13 * MS, 0.25),),
        (74, ZERO_RATE_LONG): ((u74 + 20 * MS, 0.0),),
        (75, LONG): ((u76 - MS, 0.125),),
    }
    unknowns = frozenset({(75, SHORT), (76, LONG)}) if include_unknown else frozenset()
    return _settle(book, events, unknowns)


@pytest.fixture(scope="module")
def causal_funding(causal_book: BookReplay) -> c14.FundingReplay:
    return funding_for_causal_book(causal_book, include_unknown=True)


@pytest.fixture(scope="module")
def causal_reset_funding(causal_reset_book: BookReplay) -> c14.FundingReplay:
    return _settle(causal_reset_book, {}, frozenset())


def test_c12_lexical_cutoffs_use_only_finalized_h72_support() -> None:
    schedule, scores, anchors, closes = _primary_inputs(83)
    origin = START + 71 * HOUR
    cutoff = origin + 2 * HOUR
    archive = dict.fromkeys(SYMBOLS, START)
    early = xsec_weights.prepare_futures(scores, schedule, closes, archive, cutoff - NS)
    assert xsec_weights.weights_from_support(early).weights.empty
    assert b3_signals.weights_from_anchors(early, anchors).weights.empty

    prefix = xsec_weights.prepare_futures(
        scores.loc[:origin], schedule, closes.loc[: origin + HOUR], archive, cutoff
    )
    assert prefix.ranks.iloc[:71].isna().all().all()
    assert prefix.ranks.loc[origin, "S03"] == pytest.approx(4.5 / 20)
    assert prefix.ranks.loc[origin, "S15"] == pytest.approx(16.5 / 20)
    assert prefix.ranks.loc[origin, "S04"] == prefix.ranks.loc[origin, "S03"]
    assert prefix.ranks.loc[origin, "S19"] == prefix.ranks.loc[origin, "S15"]
    xsec = xsec_weights.weights_from_support(prefix)
    b3 = b3_signals.weights_from_anchors(prefix, anchors)
    assert xsec.weights.loc[origin].to_dict() == {s: w / 16 for s, w in XSEC_NUMERATORS.items()}
    assert b3.weights.loc[origin].to_dict() == {s: w / 8 for s, w in B3_NUMERATORS.items()}
    target = xsec_weights.blend_targets(xsec, b3)
    assert target.weights.loc[origin].to_dict() == {s: w / 32 for s, w in BLEND_NUMERATORS.items()}
    assert tuple(target.clock(origin)) == (origin + HOUR, cutoff, cutoff, cutoff + HOUR)
    assert (xsec_weights.desired_futures(target, cutoff) == 0).all().all()
    first_desired = xsec_weights.desired_futures(target, cutoff + HOUR).loc[cutoff]
    assert first_desired.to_dict() == pytest.approx(
        {s: w / 384 for s, w in BLEND_NUMERATORS.items()}
    )

    # Extend and permute the source rows. The later entrant and changed scores
    # can alter future cohorts, while the finalized first origin must stay fixed.
    scores["LATE"] = 0.0
    anchors["LATE"] = 100.0
    closes["LATE"] = 8.0
    scores.loc[origin + HOUR :, list(SYMBOLS)] *= -1
    scores.loc[origin + HOUR :, "LATE"] = 100.0
    anchors.loc[origin + HOUR :, "LATE"] = -100.0
    archive["LATE"] = cutoff + HOUR
    extended = xsec_weights.prepare_futures(
        scores.iloc[::-1, ::-1], schedule, closes.iloc[::-1, ::-1], archive, schedule.end_exclusive
    )
    assert pd.notna(extended.ranks.loc[origin, "LATE"])
    assert not extended.members.loc[origin, "LATE"]
    assert extended.members.loc[origin + HOUR, "LATE"]
    changed = xsec_weights.blend_targets(
        xsec_weights.weights_from_support(extended),
        b3_signals.weights_from_anchors(extended, anchors),
    )
    pd.testing.assert_series_equal(changed.weights.loc[origin], target.weights.loc[origin])


def test_c12_twelve_overlapping_contributions_ramp_and_expire() -> None:
    schedule, scores, anchors, closes = _primary_inputs(83)
    target = _targets(schedule, scores, anchors, closes)
    assert list(target.weights.index.get_level_values("timestamp").unique()) == list(
        schedule.grid[71:83]
    )
    desired = xsec_weights.desired_futures(target, schedule.end_exclusive, symbols=SYMBOLS)
    counts = [0] * 73 + list(range(1, 13)) + list(range(11, 0, -1))
    assert desired[LONG].tolist() == pytest.approx([5 * count / 384 for count in counts])
    assert desired[SHORT].tolist() == pytest.approx([-3 * count / 384 for count in counts])
    assert not desired[["S05", "S19"]].to_numpy().any()

    # The last nonzero cohort expires beyond the first fold. Continuous
    # synthetic input in the next fold still starts a new 72-hour history.
    start = schedule.end_exclusive
    next_schedule = FoldSchedule(1, start, start + 24 * HOUR)
    scores, anchors = _frames(pd.date_range(START, next_schedule.grid[-1], freq="h"))
    closes = pd.DataFrame(8.0, index=next_schedule.grid, columns=SYMBOLS)
    next_targets = _targets(next_schedule, scores, anchors, closes)
    assert next_targets.weights.empty
    next_desired = xsec_weights.desired_futures(
        next_targets, next_schedule.end_exclusive, symbols=SYMBOLS
    )
    assert list(next_desired.index) == list(next_schedule.grid)
    assert not next_desired.to_numpy().any()


def test_c13_joint_cap_carry_and_forced_exit(causal_book: BookReplay) -> None:
    before, opening, move, forced = causal_book.steps[72:76]
    assert before.turnover == 0
    assert opening.timestamp == opening.target_finalized_at == START + 73 * HOUR
    assert opening.use_at == START + 74 * HOUR
    assert opening.desired_turnover == pytest.approx(1 / 12)
    assert opening.discretionary_turnover == pytest.approx(float(CAP))
    assert opening.longs == opening.shorts == 5
    assert opening.gross == pytest.approx(float(CAP))
    assert opening.net == pytest.approx(0, abs=1e-17)
    for p in opening.positions:
        expected_trade = float(CAP * BLEND_NUMERATORS.get(p.symbol, 0) / 32)
        assert p.pre_quantity == p.forced_trade == 0
        assert p.discretionary_trade == pytest.approx(expected_trade, abs=1e-17)
        assert p.post_quantity == pytest.approx(expected_trade / 8, abs=1e-17)

    long_move = move.positions[18]
    assert long_move.previous_mark == 8
    assert long_move.mark == 128
    assert long_move.pre_quantity == pytest.approx(float(FIRST_LONG / 8))
    assert long_move.carried_notional == pytest.approx(float(FIRST_LONG))
    assert long_move.pre_notional == pytest.approx(float(MOVED_LONG))
    assert long_move.post_notional == pytest.approx(float(EXIT_LONG))
    assert move.price_pnl == pytest.approx(float(PRICE_PNL))
    assert move.alpha == pytest.approx(float(SECOND_ALPHA))
    assert move.discretionary_turnover == pytest.approx(float(CAP))
    assert move.positions[0].post_notional == pytest.approx(float(UNKNOWN_SHORT))

    long_exit = forced.positions[18]
    assert long_exit.previous_mark == long_exit.mark == 128
    assert not long_exit.price_valid
    assert long_exit.desired_weight == pytest.approx(5 / 384)
    assert long_exit.pre_quantity == pytest.approx(float(EXIT_LONG / 128))
    assert long_exit.forced_trade == pytest.approx(-float(EXIT_LONG))
    assert long_exit.discretionary_trade == long_exit.post_quantity == 0
    assert forced.positions[0].discretionary_trade < 0 < forced.positions[14].discretionary_trade
    assert forced.forced_turnover == pytest.approx(float(EXIT_LONG))
    assert forced.discretionary_turnover == pytest.approx(float(CAP))
    assert forced.forced_exits == causal_book.forced_exits == 1
    assert forced.price_pnl == 0

    for step in causal_book.steps[73:]:
        expected_turnover = CAP + (EXIT_LONG if step.timestamp == forced.timestamp else 0)
        assert step.turnover == pytest.approx(float(expected_turnover))
        assert step.fee == pytest.approx(float(FEE * expected_turnover))
        assert step.cost == pytest.approx(-float(FEE * expected_turnover))
    assert causal_book.steps[84].positions[0].desired_weight == pytest.approx(-3 / 384)
    assert causal_book.steps[85].positions[0].desired_weight == 0
    assert causal_book.steps[85].positions[0].discretionary_trade > 0
    assert causal_book.terminal.gross == pytest.approx(float(TERMINAL_GROSS))
    assert causal_book.terminal.use_at == causal_book.schedule.end_exclusive


def test_c12_c13_fold_reset_clears_h72_inventory_and_marks(
    causal_book: BookReplay,
    causal_reset_book: BookReplay,
) -> None:
    assert causal_book.terminal.gross > 0
    assert causal_book.terminal.positions[18].mark == 128
    first = causal_reset_book.steps[0]
    assert first.timestamp == causal_book.schedule.end_exclusive
    assert all(p.previous_mark is None for p in first.positions)
    assert first.positions[18].mark is None
    assert causal_reset_book.steps[1].positions[18].previous_mark is None
    for step in causal_reset_book.steps:
        assert step.price_pnl == step.gross == step.turnover == step.fee == 0
        for p in step.positions:
            assert p.desired_weight == p.pre_quantity == p.post_quantity == 0


def test_c14_settles_right_closed_on_pretrade_quantity_and_preceding_mark(
    causal_book: BookReplay,
    causal_funding: c14.FundingReplay,
) -> None:
    entry, marked, exit_, flat = causal_funding.steps[73:77]
    (entry_event,) = entry.positions[0].settlements
    assert entry_event.event.timestamp == entry.settlement_end
    assert entry_event.cashflow == 0
    assert entry.settlement_end == causal_book.steps[73].use_at - MS
    assert marked.settlement_end == causal_book.steps[74].use_at - MS
    long_cell = marked.positions[18]
    assert long_cell.carried_notional == pytest.approx(float(FIRST_LONG))
    assert tuple(event.event.timestamp for event in long_cell.settlements) == (
        entry.settlement_end + NS,
        marked.settlement_end,
    )
    assert [event.cashflow for event in long_cell.settlements] == pytest.approx(
        [-float(FIRST_LONG / 8), float(FIRST_LONG / 16)]
    )
    short_cell = marked.positions[0]
    (short_event,) = short_cell.settlements
    assert short_event.event.timestamp == marked.timestamp + 13 * MS
    assert short_event.cashflow == pytest.approx(float(-FIRST_SHORT / 4))
    zero_cell = marked.positions[14]
    (zero_event,) = zero_cell.settlements
    assert zero_cell.carried_notional > 0
    assert zero_event.event.rate == zero_event.cashflow == 0
    assert zero_cell.interval.coverage is c14.FundingCoverage.COMPLETE
    assert zero_cell.complete_cashflow == 0
    assert marked.positions[15].settlements == ()
    assert marked.positions[15].complete_cashflow == 0
    assert marked.totals.event_count == 4
    assert marked.interval_method_cashflow == pytest.approx(float(7 * CAP / 512))
    assert marked.totals.complete_cashflow == pytest.approx(float(7 * CAP / 512))

    assert exit_.positions[18].observed_cashflow == pytest.approx(-float(EXIT_LONG / 8))
    assert exit_.positions[0].carried_notional == pytest.approx(float(UNKNOWN_SHORT))
    assert exit_.positions[0].interval.coverage is c14.FundingCoverage.UNKNOWN
    assert exit_.positions[0].complete_cashflow is None
    assert exit_.totals.complete_cashflow is None
    assert exit_.totals.observed_cashflow == pytest.approx(-float(EXIT_LONG / 8))
    assert exit_.totals.unknown_exposed_intervals == 1
    assert exit_.totals.unknown_gross_notional == pytest.approx(-float(UNKNOWN_SHORT))

    assert flat.positions[18].interval.coverage is c14.FundingCoverage.UNKNOWN
    assert flat.positions[18].carried_notional == 0
    assert flat.positions[18].complete_cashflow is None
    assert flat.totals.unknown_intervals == 1
    assert flat.totals.unknown_exposed_intervals == 0
    assert flat.totals.complete_cashflow == 0

    totals = causal_funding.totals
    assert totals.event_count == 6
    assert totals.covered_intervals == 1918
    assert totals.unknown_intervals == 2
    assert totals.unknown_exposed_intervals == 1
    assert totals.observed_cashflow == pytest.approx(float(7 * CAP / 512 - EXIT_LONG / 8))
    assert totals.complete_cashflow is None
