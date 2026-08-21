import pandas as pd
import pytest

from research.analysis.windows import (
    EMBARGO_BARS,
    apply_embargo,
    generate_windows,
    require_enough_bars,
)

DATA_START = pd.Timestamp("2019-01-08", tz="UTC")
DATA_END = pd.Timestamp("2025-12-30 23:00", tz="UTC")


def _utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


class TestGenerateWindows:
    def test_real_data_range_yields_the_six_frozen_windows(self):
        windows = generate_windows(DATA_START, DATA_END)

        assert [w.window_id for w in windows] == [
            "w1_2023H1",
            "w2_2023H2",
            "w3_2024H1",
            "w4_2024H2",
            "w5_2025H1",
            "w6_2025H2",
        ]

    def test_first_window_matches_the_frozen_table(self):
        first = generate_windows(DATA_START, DATA_END)[0]

        assert first.index == 1
        assert first.train_start == _utc("2019-07-01")
        assert first.train_end == _utc("2022-07-01")
        assert first.val_start == _utc("2022-07-01")
        assert first.val_end == _utc("2023-01-01")
        assert first.test_start == _utc("2023-01-01")
        assert first.test_end == _utc("2023-07-01")

    def test_a_window_without_a_full_training_span_is_rejected(self):
        """2022 H2 would need training from 2019-01-01, but the data starts 2019-01-08."""
        windows = generate_windows(DATA_START, DATA_END)

        assert all(w.test_start != _utc("2022-07-01") for w in windows)
        assert all(w.train_start >= DATA_START for w in windows)

    def test_one_week_more_history_unlocks_the_rejected_window(self):
        windows = generate_windows(_utc("2019-01-01"), DATA_END)

        assert windows[0].test_start == _utc("2022-07-01")
        assert len(windows) == 7

    def test_split_boundaries_touch_without_overlapping(self):
        for window in generate_windows(DATA_START, DATA_END):
            assert window.train_end == window.val_start
            assert window.val_end == window.test_start

    def test_test_windows_do_not_overlap(self):
        windows = generate_windows(DATA_START, DATA_END)

        for earlier, later in zip(windows, windows[1:], strict=False):
            assert earlier.test_end <= later.test_start

    def test_window_ids_are_unique(self):
        windows = generate_windows(DATA_START, DATA_END)

        assert len({w.window_id for w in windows}) == len(windows)

    def test_indices_are_consecutive_from_one(self):
        windows = generate_windows(DATA_START, DATA_END)

        assert [w.index for w in windows] == list(range(1, len(windows) + 1))

    def test_no_window_starts_testing_after_the_data_ends(self):
        for window in generate_windows(DATA_START, DATA_END):
            assert window.test_start < DATA_END

    def test_too_short_a_history_yields_nothing(self):
        assert generate_windows(_utc("2024-01-01"), _utc("2025-01-01")) == []


class TestApplyEmbargo:
    def _frame(self, periods: int) -> pd.DataFrame:
        index = pd.date_range("2024-01-01", periods=periods, freq="1h", tz="UTC")
        return pd.DataFrame({"close": range(periods)}, index=index)

    def test_drops_exactly_the_requested_number_of_trailing_bars(self):
        result = apply_embargo(self._frame(100), 24)

        assert len(result) == 76
        assert result.index[-1] == pd.Timestamp("2024-01-04 03:00", tz="UTC")

    def test_zero_embargo_is_a_no_op(self):
        """`df.iloc[:-0]` is an empty frame, not an untouched one."""
        frame = self._frame(100)

        pd.testing.assert_frame_equal(apply_embargo(frame, 0), frame)

    def test_embargo_at_or_past_the_frame_length_is_rejected(self):
        with pytest.raises(ValueError, match="embargo"):
            apply_embargo(self._frame(24), 24)

    def test_negative_embargo_is_rejected(self):
        with pytest.raises(ValueError, match="embargo"):
            apply_embargo(self._frame(100), -1)

    def test_default_embargo_matches_the_label_horizon(self):
        assert EMBARGO_BARS == 24


class TestRequireEnoughBars:
    def _index(self, start: str, periods: int) -> pd.DatetimeIndex:
        return pd.date_range(start, periods=periods, freq="1h", tz="UTC")

    def test_accepts_a_window_with_room_for_a_full_sequence_and_a_return(self):
        window = generate_windows(DATA_START, DATA_END)[0]
        index = self._index("2019-07-01", 35000)

        require_enough_bars(window, index, seq_length=168)

    def test_rejects_a_test_span_too_short_to_execute_one_bar(self):
        window = generate_windows(DATA_START, DATA_END)[0]
        index = self._index("2023-01-01", 169)

        with pytest.raises(ValueError, match="w1_2023H1"):
            require_enough_bars(window, index, seq_length=168)

    def test_rejects_a_train_span_shorter_than_one_sequence(self):
        window = generate_windows(DATA_START, DATA_END)[0]
        index = self._index("2022-06-30", 3000)

        with pytest.raises(ValueError, match="train"):
            require_enough_bars(window, index, seq_length=168)
