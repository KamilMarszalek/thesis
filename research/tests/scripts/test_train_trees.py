import numpy as np
import pandas as pd
import pytest

from research.analysis.windows import Window
from research.scripts.train_trees import evaluate_window

WINDOW = Window(
    index=1,
    window_id="w1_2023H1",
    train_start=pd.Timestamp("2020-01-01", tz="UTC"),
    train_end=pd.Timestamp("2022-07-01", tz="UTC"),
    val_start=pd.Timestamp("2022-07-01", tz="UTC"),
    val_end=pd.Timestamp("2023-01-01", tz="UTC"),
    test_start=pd.Timestamp("2023-01-01", tz="UTC"),
    test_end=pd.Timestamp("2023-07-01", tz="UTC"),
)


def _frame(val_targets: np.ndarray | None = None) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", "2023-06-30 23:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    target = rng.integers(0, 2, size=len(index)).astype(np.int8)
    df = pd.DataFrame(
        {
            "close": rng.normal(size=len(index)),
            "log_return_1h": rng.normal(size=len(index)),
            "rsi": rng.normal(size=len(index)),
            "future_return": rng.normal(size=len(index)),
            "target": target,
        },
        index=index,
    )
    if val_targets is not None:
        in_val = (df.index >= WINDOW.val_start) & (df.index < WINDOW.test_start)
        df.loc[in_val, "target"] = val_targets
    return df


class TestEvaluateWindow:
    def test_the_row_identifies_the_run(self):
        row = evaluate_window(_frame(), WINDOW, "random_forest", seed=0, embargo_bars=1)

        assert row["window_id"] == "w1_2023H1"
        assert row["model"] == "random_forest"

    def test_the_margin_is_the_entropy_less_the_loss(self):
        row = evaluate_window(_frame(), WINDOW, "random_forest", seed=0, embargo_bars=1)

        assert row["margin"] == pytest.approx(row["entropy"] - row["val_loss"])

    def test_a_validation_span_with_one_class_reports_no_margin_instead_of_crashing(self):
        row = evaluate_window(_frame(val_targets=np.int8(0)), WINDOW, "random_forest", 0, 1)

        assert row["base_rate"] == 0.0
        assert row["entropy"] is None
        assert row["margin"] is None

    def test_the_trivial_accuracy_is_the_majority_class_share(self):
        row = evaluate_window(_frame(), WINDOW, "random_forest", seed=0, embargo_bars=1)

        assert row["trivial_accuracy"] == pytest.approx(max(row["base_rate"], 1 - row["base_rate"]))
