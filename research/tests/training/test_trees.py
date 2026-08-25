import math

import numpy as np
import pytest

from research.models.dataset import TabularSplit
from research.training.trees import (
    MODEL_NAMES,
    base_rate_entropy,
    build_model,
    fit_and_score,
)


def _split(train_rows: int = 400, val_rows: int = 200, learnable: bool = True) -> TabularSplit:
    rng = np.random.default_rng(0)
    import pandas as pd

    def block(n, offset):
        x = rng.normal(size=(n, 3))
        if learnable:
            y = (x[:, 0] > 0).astype(np.int8)
        else:
            y = rng.integers(0, 2, size=n).astype(np.int8)
        index = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC") + pd.Timedelta(
            hours=offset
        )
        return x, y, index

    tx, ty, ti = block(train_rows, 0)
    vx, vy, vi = block(val_rows, train_rows)
    return TabularSplit(tx, ty, vx, vy, ti, vi, ["a", "b", "c"])


class TestBuildModel:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_every_advertised_name_builds(self, name):
        assert build_model(name, seed=0) is not None

    def test_an_unknown_name_is_refused_with_the_valid_ones(self):
        with pytest.raises(ValueError, match="xgboost"):
            build_model("xgboost", seed=0)

    def test_the_seed_makes_a_fit_reproducible(self):
        split = _split(learnable=False)

        first = fit_and_score(build_model("random_forest", seed=7), split)
        second = fit_and_score(build_model("random_forest", seed=7), split)
        assert (
            first.true_positives,
            first.false_positives,
            first.true_negatives,
            first.false_negatives,
        ) == (
            second.true_positives,
            second.false_positives,
            second.true_negatives,
            second.false_negatives,
        )
        assert first.loss == pytest.approx(second.loss)


class TestFitAndScore:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_a_learnable_target_is_actually_learned(self, name):
        metrics = fit_and_score(build_model(name, seed=0), _split(learnable=True))
        assert metrics.accuracy > 0.9

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_pure_noise_lands_near_the_base_rate(self, name):
        metrics = fit_and_score(build_model(name, seed=0), _split(learnable=False))

        assert 0.35 < metrics.accuracy < 0.65


class TestBaseRateEntropy:
    def test_a_balanced_split_gives_ln_two(self):
        assert base_rate_entropy(0.5) == pytest.approx(math.log(2))

    def test_a_skewed_split_gives_less_than_ln_two(self):
        assert base_rate_entropy(0.25) < math.log(2)

    def test_a_single_class_split_has_no_defined_reference(self):
        assert base_rate_entropy(0.0) is None
        assert base_rate_entropy(1.0) is None
