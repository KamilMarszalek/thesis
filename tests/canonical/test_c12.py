"""Synthetic C12 tests with independent inputs and expected targets."""

import pandas as pd
import pytest

from crypto_quant.portfolio.sleeves import b3_signals, persistence, trend, xsec_weights
from crypto_quant.portfolio.sleeves.persistence import FoldSchedule
from crypto_quant.portfolio.sleeves.sizing import size_target

H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)
START = pd.Timestamp("2024-01-01", tz="UTC")
NAMES = [f"S{i:02d}USDT" for i in range(20)]


def fixture(hours=90):
    schedule = FoldSchedule(0, START, START + hours * H)
    scores = pd.DataFrame([range(20)] * hours, index=schedule.grid, columns=NAMES, dtype=float)
    closes = scores * 0 + 100
    archive = {symbol: START for symbol in NAMES}
    return schedule, scores, closes, archive


def test_h72_full_grid_with_missing_reset_and_average_ranks():
    schedule, scores, _, _ = fixture(160)
    scores.loc[START + 70 * H, NAMES[0]] = float("nan")
    scores["EXTRA"] = 1.0
    rank, strength = persistence.persistent_signals(scores)
    assert rank.loc[START + 70 * H].isna().all()
    assert rank.loc[START + 71 * H, NAMES[1]] > 0
    assert pd.isna(rank.loc[START + 141 * H, NAMES[0]])
    assert rank.loc[START + 142 * H, NAMES[0]] == pytest.approx(1 / 21)
    assert strength.loc[START + 142 * H, NAMES[0]] == -9.0
    assert rank.index.equals(schedule.grid)


def test_hour_below_minimum_breaks_every_name_and_fold_resets():
    schedule, scores, _, _ = fixture(160)
    scores.loc[START + 75 * H, NAMES[0]] = float("nan")
    rank, _ = persistence.persistent_signals(scores)
    assert rank.iloc[:71].isna().all().all()
    assert rank.iloc[71].notna().sum() == 20
    assert rank.iloc[75:147].isna().all().all()
    assert rank.iloc[147].notna().sum() == 20
    next_fold = FoldSchedule(1, schedule.grid[80], schedule.end_exclusive)
    restarted, _ = persistence.persistent_signals(scores.reindex(next_fold.grid))
    assert restarted.iloc[:71].isna().all().all()
    assert restarted.iloc[71].notna().sum() == 20


def test_magnitude_weighting_gross_zeros_and_no_rescue():
    scores = pd.Series(range(20), index=NAMES, dtype=float)
    strength = scores - 9.5
    got = size_target(scores, strength)
    assert sum(got[got > 0]) == pytest.approx(0.5)
    assert sum(got[got < 0]) == pytest.approx(-0.5)
    assert got[NAMES[19]] == pytest.approx(0.5 * 9.5 / 32)
    assert got[NAMES[0]] == pytest.approx(-0.5 * 9.5 / 32)
    strength.iloc[-4:] = 0
    assert not (size_target(scores, strength) > 0).any()
    assert size_target(scores.iloc[:19], strength).empty


def test_average_rank_preserved_and_both_cutoffs_prefer_ascending_symbols():
    _, scores, _, _ = fixture()
    scores.loc[:, NAMES[15]] = 16
    scores.loc[:, NAMES[4]] = 3
    rank, strength = persistence.persistent_signals(scores)
    assert rank.iloc[71][NAMES[15]] == pytest.approx(16.5 / 20)
    assert rank.iloc[71][NAMES[4]] == pytest.approx(4.5 / 20)
    expected = {
        **dict(zip(NAMES[:4], [-9.5 / 64, -8.5 / 64, -7.5 / 64, -6.5 / 64], strict=True)),
        **dict(
            zip([NAMES[15], *NAMES[17:]], [6.5 / 64, 7.5 / 64, 8.5 / 64, 9.5 / 64], strict=True)
        ),
    }
    assert size_target(rank.iloc[71, ::-1], strength.iloc[71]).to_dict() == expected
    equal = size_target(scores.iloc[71, ::-1])
    assert equal[equal > 0].index.tolist() == [NAMES[15], *NAMES[17:]]
    assert equal[equal < 0].index.tolist() == NAMES[:4]
    assert set(equal.abs()) == {0.125}


def test_all_equal_legs_are_selected_independently_and_net_on_the_same_keys():
    from crypto_quant.portfolio.sleeves.sizing import select_quintiles

    section = pd.Series(0.0, index=NAMES[::-1])
    long, short = select_quintiles(section)
    assert long.tolist() == short.tolist() == NAMES[:4]
    assert size_target(section).empty
    assert size_target(section, section).empty


def test_duplicate_archival_symbol_fails_closed_even_below_minimum():
    with pytest.raises(ValueError, match="Duplicate symbol"):
        size_target(pd.Series([1.0, float("nan")], index=[NAMES[0], NAMES[0]]))


def test_ties_wholly_within_leg_have_known_membership():
    section = pd.Series(range(20), index=NAMES, dtype=float)
    section.iloc[18] = 19
    section.iloc[9] = 10  # An interior tie outside both selected legs.
    got = size_target(section, section - 9.5)
    assert got[got > 0].index.tolist() == NAMES[-4:]
    pd.testing.assert_series_equal(got, size_target(section.iloc[::-1], (section - 9.5)))


def test_two_close_delays_and_excludes_missing_price_or_archive():
    schedule, scores, closes, archive = fixture()
    origin = START + 71 * H
    forecast = origin + H
    admitted = xsec_weights.prepare_futures(scores, schedule, closes, archive, forecast)
    assert origin not in admitted.members.index
    archive[NAMES[0]] = origin + 3 * H
    for missing_hour in (0, 1):
        missing = closes.copy()
        missing.loc[origin + missing_hour * H, NAMES[1]] = float("nan")
        result = xsec_weights.prepare_futures(scores, schedule, missing, archive, origin + 2 * H)
        assert result.ranks.loc[origin].notna().sum() == 20
        assert result.members.loc[origin].sum() == 18
        assert xsec_weights.weights_from_support(result).weights.empty
    archive.pop(NAMES[0])
    assert (
        xsec_weights.prepare_futures(scores, schedule, closes, archive, origin + 2 * H)
        .members.loc[origin]
        .sum()
        == 19
    )
    archive[NAMES[0]] = origin + 2 * H
    result = xsec_weights.prepare_futures(scores, schedule, closes, archive, origin + 2 * H)
    weights = xsec_weights.weights_from_support(result)
    assert weights.weights.index.get_level_values("timestamp").unique().tolist() == [origin]
    assert weights.clock(origin) == (forecast, origin + 2 * H, origin + 2 * H, origin + 3 * H)


def test_prefix_targets_invariant_to_future_bars_scores_and_order():
    schedule, scores, closes, archive = fixture()
    cutoff = START + 77 * H
    base = xsec_weights.weights_from_support(
        xsec_weights.prepare_futures(scores, schedule, closes, archive, cutoff)
    )
    closes.loc[cutoff:] = float("nan")
    scores.loc[cutoff:] = 0
    changed = xsec_weights.weights_from_support(
        xsec_weights.prepare_futures(scores.iloc[::-1, ::-1], schedule, closes, archive, cutoff)
    )
    assert base.serialize() == changed.serialize()
    assert base.sha256 == changed.sha256


def test_b3_positive_momentum_same_live_support_and_missing_anchor():
    schedule, scores, closes, archive = fixture()
    origin = START + 71 * H
    support = xsec_weights.prepare_futures(scores, schedule, closes, archive, origin + 2 * H)
    anchors = scores.loc[[origin]].copy()
    anchors.iloc[0] = list(reversed(range(20)))
    got = b3_signals.weights_from_anchors(support, anchors)
    assert got.weights.loc[(origin, NAMES[0])] == 0.125
    assert got.weights.loc[(origin, NAMES[-1])] == -0.125
    with pytest.raises(ValueError, match="anchor"):
        b3_signals.weights_from_anchors(support, anchors.drop(columns=NAMES[0]))


def test_runtime_rejects_unbound_scores_and_b3_file(tmp_path):
    import pyarrow as pa

    from crypto_quant.scores.contracts import RawScores

    schedule, _, closes, archive = fixture()
    scores = RawScores(pa.table({"score": [1.0]}), "forged", b"{}")
    with pytest.raises(ValueError, match="frozen C11"):
        xsec_weights.build_xsec(scores, schedule, closes, archive, START)
    forged = tmp_path / "b3_completed_anchors.parquet"
    forged.write_bytes(b"ordinary file bytes")
    with pytest.raises(ValueError, match="B3.*digest"):
        b3_signals.load_b3_anchors(forged)


def weights(schedule, arm, rows):
    index = pd.MultiIndex.from_tuples([(t, s) for t, s, _ in rows], names=["timestamp", "symbol"])
    return xsec_weights.TargetWeights(
        schedule, arm, pd.Series([w for _, _, w in rows], index=index, dtype=float)
    )


def test_blend_before_shared_stagger_no_rescaling_on_missing_or_cancellation():
    schedule, _, _, _ = fixture()
    t = START + 71 * H
    w = weights(schedule, "XSEC", [(t, NAMES[0], 0.5), (t, NAMES[1], -0.5)])
    b = weights(schedule, "B3", [(t, NAMES[0], -0.5), (t + H, NAMES[1], 0.5)])
    result = xsec_weights.blend_targets(w, b)
    assert result.weights.to_dict() == {(t, NAMES[1]): -0.25, (t + H, NAMES[1]): 0.25}
    book = xsec_weights.desired_futures(result, t + 4 * H)
    assert book.loc[t + 2 * H, NAMES[1]] == pytest.approx(-0.25 / 12)
    assert book.loc[t + 3 * H, NAMES[1]] == 0


def test_cohorts_missing_expiry_and_right_edge():
    schedule, _, _, _ = fixture()
    t = START + 71 * H
    w = weights(
        schedule,
        "XSEC",
        [(t, NAMES[0], 0.5), (t + 2 * H, NAMES[0], 0.5), (schedule.grid[-2], NAMES[0], 0.5)],
    )
    assert xsec_weights.desired_futures(w, t + 2 * H).shape[0] == 73
    book = xsec_weights.desired_futures(w, schedule.end_exclusive + 15 * H)
    assert book.index.equals(schedule.grid)
    expected = [0, 0, 1, 1, *([2] * 10), 1, 1, 0]
    assert book.loc[t : t + 16 * H, NAMES[0]].tolist() == pytest.approx(
        [v * 0.5 / 12 for v in expected]
    )
    assert book.loc[schedule.grid[-1], NAMES[0]] == 0
    next_schedule = FoldSchedule(1, schedule.end_exclusive, schedule.end_exclusive + 24 * H)
    empty = weights(next_schedule, "XSEC", [])
    assert xsec_weights.desired_futures(empty, next_schedule.end_exclusive).empty
    with pytest.raises(ValueError, match="fold"):
        xsec_weights.blend_targets(w, empty)


def test_twelve_equal_contributions_and_canonical_serialization():
    schedule, _, _, _ = fixture()
    rows = [(START + t * H, NAMES[0], 0.5) for t in range(71, 83)]
    targets = weights(schedule, "XSEC", rows)
    assert targets.serialize() == weights(schedule, "XSEC", rows[::-1]).serialize()
    assert targets.sha256 == weights(schedule, "XSEC", rows[::-1]).sha256
    book = xsec_weights.desired_futures(targets, schedule.end_exclusive)
    assert book.loc[START + 84 * H, NAMES[0]] == pytest.approx(0.5)
    assert book.loc[START + 85 * H, NAMES[0]] == pytest.approx(11 * 0.5 / 12)


def test_trend_separate_spot_lagged_membership_vol_band_and_cash():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(end=day + D, periods=191, freq="D")
    closes = pd.DataFrame(
        {
            "AAUSDT": [100 * (1.01**i) for i in range(len(grid))],
            "BBUSDT": [100 * (0.99**i) for i in range(len(grid))],
            "USDCUSDT": [100.0] * len(grid),
        },
        index=grid,
    )
    volumes = closes * 0 + 100
    volumes["USDCUSDT"] = 1e9
    first = trend.signal_for_day(trend.Daily(closes, volumes), day, day)
    assert first.members == ("AAUSDT", "BBUSDT")
    assert first.indicator_targets.to_dict() == {"AAUSDT": 0.1, "BBUSDT": 0}
    altered = closes.copy()
    altered.loc[day:] = float("nan")
    second = trend.signal_for_day(trend.Daily(altered, volumes), day, day)
    pd.testing.assert_series_equal(first.indicator_targets, second.indicator_targets)
    assert first.sha256 == second.sha256
    with pytest.raises(ValueError, match="daily close"):
        trend.apply_band(first, pd.Series({"AAUSDT": 0.09, "BBUSDT": 0.01}), day)
    book = trend.apply_band(first, pd.Series({"AAUSDT": 0.09, "BBUSDT": 0.01}), day + D)
    assert book.weights.to_dict() == {"AAUSDT": 0.09, "BBUSDT": 0}
    assert book.cash_weight == pytest.approx(0.91)
    assert (trend.FUTURES_RETURN_COEFFICIENT, trend.TREND_RETURN_COEFFICIENT) == (
        0.669608,
        0.330392,
    )


def test_trend_missing_recent_bar_midmonth_and_volatility_formula():
    import numpy as np

    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(end=day + 2 * D, periods=200, freq="D")
    returns = np.array([0.22 if i % 2 else -0.16 for i in range(len(grid))])
    closes = pd.DataFrame({"AAUSDT": np.exp(np.cumsum(returns)), "BBUSDT": 100.0}, index=grid)
    closes.loc[day - D, "BBUSDT"] = float("nan")
    volumes = closes * 0 + 100
    source = trend.Daily(closes, volumes)
    first = trend.signal_for_day(source, day, day)
    sigma = np.std(returns[(len(grid) - 3 - 60) : (len(grid) - 3)], ddof=1) * np.sqrt(365)
    assert first.indicator_targets["AAUSDT"] == pytest.approx(0.05 / sigma)
    assert first.members == ("AAUSDT",)
    with pytest.raises(ValueError, match="previous"):
        trend.signal_for_day(source, day + D, day)
    nxt = trend.signal_for_day(source, day + D, day, previous=first)
    assert nxt.members == first.members
    assert nxt.available_at == day + D


def test_spot_mark_uses_only_known_closes_and_band_does_not_rescue_gross():
    grid = pd.date_range("2024-01-01", periods=3, tz="UTC")
    closes = pd.DataFrame({"AAUSDT": [50.0, float("nan"), 200.0]}, index=grid)
    source = trend.Daily(closes, closes * 0 + 100)
    with pytest.raises(ValueError, match="daily close"):
        trend.mark_for_day(source, grid[1], grid[1])
    assert trend.mark_for_day(source, grid[1], grid[2])["AAUSDT"] == 50.0
    targets = pd.Series(0.1, index=NAMES[:10])
    drifted = pd.Series([0.119] * 8 + [0.0] * 2, index=NAMES[:10])
    signal = trend.TrendSignal(grid[1], tuple(NAMES[:10]), targets)
    got = trend.apply_band(signal, drifted, grid[2])
    assert got.weights.to_list() == [0.119] * 8 + [0.1] * 2
    assert got.cash_weight == pytest.approx(-0.152)


def test_target_roster_and_utc_serialization():
    s, _, _, _ = fixture()
    origin = s.grid[71]
    w = weights(s, "XSEC", [(origin, NAMES[0], 0.5)])
    alt_clock = origin.tz_convert("Europe/Warsaw")
    assert w.serialize() == weights(s, "XSEC", [(alt_clock, NAMES[0], 0.5)]).serialize()
    book = xsec_weights.desired_futures(w, origin + 3 * H, symbols=(NAMES[1], NAMES[0]))
    assert list(book.columns) == NAMES[:2]
    assert book.iloc[-1].to_dict() == {NAMES[0]: 0.5 / 12, NAMES[1]: 0.0}
    with pytest.raises(ValueError, match="roster"):
        xsec_weights.desired_futures(w, origin + 3 * H, symbols=(NAMES[1],))


def test_missing_anchor_fails_before_two_close_filter():
    schedule, scores, closes, archive = fixture()
    origin = schedule.grid[71]
    archive.pop(NAMES[0])
    support = xsec_weights.prepare_futures(scores, schedule, closes, archive, origin + 2 * H)
    assert not support.members.loc[origin, NAMES[0]]
    with pytest.raises(ValueError, match="anchor"):
        b3_signals.weights_from_anchors(support, scores.drop(columns=NAMES[0]))


def test_archived_global_sort_can_move_a_tied_cutoff_using_future_rows():
    def archived_long(later):
        rows = [(START, symbol, i // 5) for i, symbol in enumerate(NAMES)]
        if later:
            rows += [(START + 3 * H, symbol, i // 5) for i, symbol in enumerate(NAMES)]
        df = pd.DataFrame(rows, columns=["timestamp", "symbol", "signal"]).set_index("timestamp")
        live = pd.concat([part for _, part in df.groupby("symbol", sort=False)]).sort_index()
        return set(
            live.loc[START].set_index("symbol").signal.sort_values(ascending=False).index[:4]
        )

    assert archived_long(False) != archived_long(True)
    scores = pd.Series([i // 5 for i in range(20)], index=NAMES, dtype=float)
    for source_order in (scores, scores.iloc[::-1]):
        causal = size_target(source_order)
        assert causal[causal > 0].index.tolist() == NAMES[15:19]
        assert causal[causal < 0].index.tolist() == NAMES[:4]


def test_public_historical_entrypoints_require_bound_bytes_and_preserve_inputs(
    monkeypatch, tmp_path
):
    import hashlib
    import struct
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq

    from crypto_quant.predictions.contracts import _immutable, canonical_metadata_bytes
    from crypto_quant.scores.contracts import RawScores

    schedule, scores, closes, archive = fixture(74)
    records = hashlib.sha256(b"SP550_B1_RAW_SCORE_ROWS_V1\0")
    records.update((len(scores) * len(NAMES)).to_bytes(8, "big"))
    rows = []
    for i, origin in enumerate(scores.index):
        for j, symbol in enumerate(NAMES):
            rows.append((origin, symbol, i, 0, origin + H, float(j)))
            symbol_bytes = symbol.encode("utf-8")
            records.update(struct.pack(">qI", origin.value, len(symbol_bytes)) + symbol_bytes)
            records.update(struct.pack(">iBqd", i, 0, (origin + H).value, float(j)))
    identity = records.hexdigest()
    monkeypatch.setattr(xsec_weights, "SCORE_SHA256", identity)
    monkeypatch.setattr(xsec_weights, "_N_SCORES", len(rows))
    monkeypatch.setattr(
        xsec_weights,
        "_RELEASE",
        SimpleNamespace(
            folds=[
                SimpleNamespace(start=schedule.start, end=schedule.end_exclusive),
            ]
        ),
    )
    metadata = canonical_metadata_bytes(
        {
            "arm_id": xsec_weights.ARM_ID,
            "model_id": xsec_weights.MODEL_ID,
            "logical_sha256": identity,
            "prediction_binding_id": xsec_weights._PREDICTION_BINDING_ID,
            "source_sha256": xsec_weights._SOURCE_SHA256,
        }
    )
    data = list(zip(*rows, strict=True))
    raw = pa.Table.from_arrays(
        [
            pa.array(values, type=dtype)
            for values, dtype in zip(
                data,
                [
                    pa.timestamp("ns", "UTC"),
                    pa.string(),
                    pa.int32(),
                    pa.uint8(),
                    pa.timestamp("ns", "UTC"),
                    pa.float64(),
                ],
                strict=True,
            )
        ],
        names=["timestamp", "symbol", "origin_index", "window", "decision_timestamp_utc", "score"],
    )
    raw = raw.replace_schema_metadata({b"crypto_quant.c11": metadata})
    c11 = RawScores(_immutable(raw), identity, metadata)
    t = schedule.grid[71]
    x = xsec_weights.build_xsec(c11, schedule, closes, archive, t + 2 * H)
    assert x.weights.loc[(t, NAMES[-1])] == pytest.approx(0.5 * 9.5 / 32)
    with pytest.raises(ValueError, match="digest"):
        xsec_weights.build_xsec(
            RawScores(
                _immutable(raw.slice(0).take(pa.array(list(reversed(range(len(rows))))))),
                identity,
                metadata,
            ),
            schedule,
            closes,
            archive,
            t + 2 * H,
        )
    b3file = tmp_path / "b3_completed_anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "fold": [0] * 20,
                "timestamp": [t] * 20,
                "symbol": NAMES,
                "B3_WEEKLY": list(range(19, -1, -1)),
            }
        ),
        b3file,
    )
    monkeypatch.setattr(
        b3_signals, "B3_ANCHOR_SHA256", hashlib.sha256(b3file.read_bytes()).hexdigest()
    )
    b = b3_signals.build_b3(b3file, c11, schedule, closes, archive, t + 2 * H)
    assert b.weights.loc[(t, NAMES[0])] == 0.125
    assert c11.logical_sha256 == identity


def test_mismatched_finalization_and_market_support_cannot_be_blended():
    schedule, scores, closes, archive = fixture()
    t = schedule.grid[71]
    x_ready = xsec_weights.prepare_futures(scores, schedule, closes, archive, t + 2 * H)
    b_early = xsec_weights.prepare_futures(scores, schedule, closes, archive, t + H)
    x = xsec_weights.weights_from_support(x_ready)
    with pytest.raises(ValueError, match="support"):
        xsec_weights.blend_targets(x, b3_signals.weights_from_anchors(b_early, scores))
    with pytest.raises(ValueError, match="finalized"):
        xsec_weights.desired_futures(x, t + 4 * H)
    closes.loc[t, NAMES[0]] = float("nan")
    b_diff = xsec_weights.prepare_futures(scores, schedule, closes, archive, t + 2 * H)
    with pytest.raises(ValueError, match="support"):
        xsec_weights.blend_targets(x, b3_signals.weights_from_anchors(b_diff, scores))
    both = xsec_weights.blend_targets(x, b3_signals.weights_from_anchors(x_ready, scores))
    assert not xsec_weights.desired_futures(both, t + 3 * H).empty


def test_last_two_unusable_origins_cannot_block_target_construction():
    schedule, scores, closes, archive = fixture(76)
    anchors = scores.copy()
    anchors.iloc[-2:] = 1
    support = xsec_weights.prepare_futures(
        scores, schedule, closes, archive, schedule.end_exclusive
    )
    b = b3_signals.weights_from_anchors(support, anchors)
    assert b.weights.index.get_level_values("timestamp").max() == schedule.grid[-3]


def test_trend_signal_does_not_need_a_row_for_the_unclosed_day():
    past = pd.date_range(end=START - D, periods=182, freq="D")
    closes = pd.DataFrame({"AAUSDT": [10 * 1.001**i for i in range(len(past))]}, index=past)
    volumes = closes * 0 + 100
    first = trend.signal_for_day(trend.Daily(closes, volumes), START, START)
    assert first.indicator_targets["AAUSDT"] == pytest.approx(0.1)


def test_causal_cutoffs_invariant_to_extended_fold_inputs_and_later_admission():
    schedule, scores, closes, archive = fixture(90)
    t = schedule.grid[71]
    cutoff = t + 2 * H
    scores.loc[:, NAMES[15]] = 16
    scores.loc[:, NAMES[4]] = 3
    scores["LATE"] = 9.5
    closes["LATE"] = 100
    known = xsec_weights.prepare_futures(
        scores.loc[:t], schedule, closes.loc[: t + H], archive, cutoff
    )
    x = xsec_weights.weights_from_support(known)
    b = b3_signals.weights_from_anchors(known, scores.loc[:t])
    expected_long = [NAMES[15], *NAMES[17:]]
    assert b.weights.loc[t][b.weights.loc[t] > 0].index.tolist() == expected_long
    assert b.weights.loc[t][b.weights.loc[t] < 0].index.tolist() == NAMES[:4]
    assert x.weights.loc[(t, NAMES[15])] == 6.5 / 64

    # These data add a new member, another future-only symbol, a missing score and a missing close.
    scores.loc[cutoff:, "NEW"] = 4.0
    scores.loc[cutoff, NAMES[4]] = float("nan")
    closes.loc[cutoff:, "NEW"] = 100.0
    closes.loc[cutoff, NAMES[15]] = float("nan")
    archive.update({"LATE": cutoff + H, "NEW": cutoff + H})
    for as_of in (cutoff, schedule.end_exclusive):
        extended = xsec_weights.prepare_futures(
            scores.iloc[::-1, ::-1], schedule, closes.iloc[::-1, ::-1], archive, as_of
        )
        x_ext = xsec_weights.weights_from_support(extended)
        b_ext = b3_signals.weights_from_anchors(extended, scores.iloc[::-1, ::-1])
        for before, after in ((x, x_ext), (b, b_ext)):
            pd.testing.assert_series_equal(before.weights.loc[t], after.weights.loc[t])
            if as_of == cutoff:
                assert before.serialize() == after.serialize()
        if as_of > cutoff:
            assert extended.members.loc[t + H, "LATE"] and not extended.members.loc[t, "LATE"]
            assert not extended.members.loc[t + H, NAMES[15]]
            assert pd.isna(extended.ranks.loc[t + 2 * H, NAMES[4]])
            assert b_ext.weights.index.get_level_values("timestamp").max() > t


def test_causal_tied_cohort_has_twelve_staggers_and_cannot_cross_a_fold():
    schedule, scores, closes, archive = fixture(90)
    t = schedule.grid[71]
    scores.loc[:, NAMES[15]] = 16
    closes.loc[t + 2 * H :] = float("nan")
    support = xsec_weights.prepare_futures(
        scores, schedule, closes, archive, schedule.end_exclusive
    )
    x = xsec_weights.weights_from_support(support)
    b = b3_signals.weights_from_anchors(support, scores)
    blend = xsec_weights.blend_targets(x, b)
    expected = (6.5 / 64 + 0.125) * 0.5 / 12
    book = xsec_weights.desired_futures(blend, schedule.end_exclusive)
    assert book[NAMES[15]].loc[t : t + 14 * H].tolist() == pytest.approx(
        [0, 0, *([expected] * 12), 0]
    )
    assert NAMES[16] not in book.columns

    # The same data starting 12 hours later still require 72 observations in the new fold.
    restarted = FoldSchedule(1, schedule.grid[12], schedule.end_exclusive)
    restarted_support = xsec_weights.prepare_futures(scores, restarted, closes, archive, t + 2 * H)
    assert xsec_weights.weights_from_support(restarted_support).weights.empty
    assert b3_signals.weights_from_anchors(restarted_support, scores).weights.empty


def test_causal_target_serialization_binds_the_versioned_policy():
    import hashlib
    import json

    from crypto_quant.portfolio.sleeves import sizing

    schedule, _, _, _ = fixture()
    x = weights(schedule, "XSEC", [(schedule.grid[71], NAMES[0], 0.5)])
    b = weights(schedule, "B3", [])
    for target in (x, b, xsec_weights.blend_targets(x, b)):
        metadata = json.loads(target.serialize())
        assert metadata["tie_policy_id"] == "SP550_B1_CAUSAL_ASOF_TIES_V1"
        assert (
            metadata["tie_policy_sha256"]
            == hashlib.sha256(sizing.CAUSAL_TIE_POLICY_CONFIG).hexdigest()
        )


def test_legacy_reference_only_decodes_targets_and_cannot_supply_execution_targets(
    monkeypatch, tmp_path
):
    import hashlib

    import numpy as np

    from crypto_quant.portfolio.sleeves import legacy_reference

    schedule, _, _, _ = fixture()
    path = tmp_path / "B1_XSEC_B3_w0.npz"
    np.savez(
        path,
        grid_ns=[schedule.grid[71].value],
        symbols=[NAMES[0]],
        desired=[[0.125]],
        # Access would fail with allow_pickle=False. Target decoding must never access it.
        economic_only=np.array([None], dtype=object),
    )
    monkeypatch.setattr(
        legacy_reference,
        "_FROZEN_SHA256",
        {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    reference = legacy_reference.read_retrospective_desired_reference(path)
    assert reference.policy_id == "SP550_B1_LEGACY_FOLD_WIDE_TIES_V1"
    assert reference.grid_ns.tolist() == [schedule.grid[71].value]
    assert reference.symbols.tolist() == [NAMES[0]]
    assert reference.desired.tolist() == [[0.125]]
    with pytest.raises(ValueError, match="causal"):
        xsec_weights.desired_futures(reference, schedule.end_exclusive)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="causal"):
        xsec_weights.blend_targets(weights(schedule, "XSEC", []), reference)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="reference"):
        legacy_reference.read_retrospective_desired_reference(path.with_name("unbound.npz"))
    path.write_bytes(b"wrong bytes")
    with pytest.raises(ValueError, match="digest"):
        legacy_reference.read_retrospective_desired_reference(path)
