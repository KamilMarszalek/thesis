import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research.training.evaluate import _safe_divide, evaluate_model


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
