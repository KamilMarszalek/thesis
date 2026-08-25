import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research.training.evaluate import (
    _safe_divide,
    evaluate_model,
    metrics_from_probabilities,
)


class _LogitPassthroughModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(-1)


def _loader(logits: list[float], targets: list[float], batch_size: int = 2) -> DataLoader:
    features = torch.tensor(logits).reshape(-1, 1)
    labels = torch.tensor(targets)
    return DataLoader(TensorDataset(features, labels), batch_size=batch_size)


class TestSafeDivide:
    def test_normal_division(self):
        assert _safe_divide(1.0, 4.0) == 0.25

    def test_zero_denominator_returns_zero(self):
        assert _safe_divide(5.0, 0.0) == 0.0


class TestEvaluateModel:
    def _evaluate(self, loader: DataLoader):
        return evaluate_model(
            model=_LogitPassthroughModel(),
            data_loader=loader,
            criterion=nn.BCEWithLogitsLoss(),
            device=torch.device("cpu"),
            threshold=0.5,
        )

    def test_confusion_matrix_counts(self):
        loader = _loader(
            logits=[10.0, 10.0, -10.0, -10.0],
            targets=[1.0, 0.0, 0.0, 1.0],
        )

        metrics = self._evaluate(loader)

        assert metrics.true_positives == 1
        assert metrics.false_positives == 1
        assert metrics.true_negatives == 1
        assert metrics.false_negatives == 1

    def test_derived_metrics(self):
        loader = _loader(
            logits=[10.0, 10.0, -10.0, -10.0],
            targets=[1.0, 0.0, 0.0, 1.0],
        )

        metrics = self._evaluate(loader)

        assert metrics.accuracy == pytest.approx(0.5)
        assert metrics.precision == pytest.approx(0.5)
        assert metrics.recall == pytest.approx(0.5)
        assert metrics.f1 == pytest.approx(0.5)
        assert metrics.target_positive_rate == pytest.approx(0.5)
        assert metrics.prediction_positive_rate == pytest.approx(0.5)

    def test_precision_is_zero_when_no_positive_predictions(self):
        loader = _loader(logits=[-10.0, -10.0], targets=[1.0, 0.0])

        metrics = self._evaluate(loader)

        assert metrics.prediction_positive_rate == 0.0
        assert metrics.precision == 0.0

    def test_raises_on_empty_loader(self):
        loader = _loader(logits=[], targets=[])

        with pytest.raises(ValueError, match="empty data loader"):
            self._evaluate(loader)


class TestMetricsFromProbabilities:
    LOGITS = [2.5, -1.0, 0.25, -3.0, 0.75, -0.5, 4.0, -2.0]
    TARGETS = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    def _both_paths(self, threshold: float = 0.5):
        from_network = evaluate_model(
            model=_LogitPassthroughModel(),
            data_loader=_loader(self.LOGITS, self.TARGETS),
            criterion=nn.BCEWithLogitsLoss(),
            device=torch.device("cpu"),
            threshold=threshold,
        )
        probabilities = torch.sigmoid(torch.tensor(self.LOGITS)).numpy()
        from_probabilities = metrics_from_probabilities(
            probabilities, np.array(self.TARGETS), threshold=threshold
        )
        return from_network, from_probabilities

    def test_the_confusion_matrix_matches_the_network_path(self):
        network, probabilities = self._both_paths()

        assert (
            probabilities.true_positives,
            probabilities.false_positives,
            probabilities.true_negatives,
            probabilities.false_negatives,
        ) == (
            network.true_positives,
            network.false_positives,
            network.true_negatives,
            network.false_negatives,
        )

    def test_the_loss_matches_the_network_path(self):
        network, probabilities = self._both_paths()
        assert probabilities.loss == pytest.approx(network.loss, rel=1e-6)

    def test_the_derived_metrics_match_the_network_path(self):
        network, probabilities = self._both_paths()

        for field in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "target_positive_rate",
            "prediction_positive_rate",
        ):
            assert getattr(probabilities, field) == pytest.approx(getattr(network, field)), field

    def test_a_non_default_threshold_is_honoured_the_same_way(self):
        network, probabilities = self._both_paths(threshold=0.8)

        assert probabilities.prediction_positive_rate == pytest.approx(
            network.prediction_positive_rate
        )

    def test_an_empty_input_is_refused_like_an_empty_loader(self):
        with pytest.raises(ValueError, match="empty"):
            metrics_from_probabilities(np.array([]), np.array([]))
