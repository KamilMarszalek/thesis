import copy
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research.training import train as train_module
from research.training.evaluate import EvaluationMetrics
from research.training.runtime import TrainingRuntime
from research.training.train import train_model, train_one_epoch


def _metrics(loss: float) -> EvaluationMetrics:
    return EvaluationMetrics(
        loss=loss,
        accuracy=0.0,
        precision=0.0,
        recall=0.0,
        f1=0.0,
        target_positive_rate=0.0,
        prediction_positive_rate=0.0,
        true_positives=0,
        false_positives=0,
        true_negatives=0,
        false_negatives=0,
    )


class _TrackedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value.expand(x.size(0))


class TestTrainOneEpoch:
    def _loader(self) -> DataLoader:
        features = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8,)).float()
        return DataLoader(TensorDataset(features, targets), batch_size=4)

    def test_updates_parameters_and_returns_loss(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(3, 1), nn.Flatten(0))
        before = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        loss = train_one_epoch(
            model=model,
            train_loader=self._loader(),
            criterion=nn.BCEWithLogitsLoss(),
            optimizer=optimizer,
            device=torch.device("cpu"),
        )

        assert isinstance(loss, float)
        assert not torch.equal(before["0.weight"], model.state_dict()["0.weight"])

    def test_raises_on_empty_loader(self):
        model = nn.Sequential(nn.Linear(3, 1), nn.Flatten(0))
        empty_loader = DataLoader(TensorDataset(torch.empty(0, 3), torch.empty(0)))

        with pytest.raises(ValueError, match="empty train loader"):
            train_one_epoch(
                model=model,
                train_loader=empty_loader,
                criterion=nn.BCEWithLogitsLoss(),
                optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                device=torch.device("cpu"),
            )


@pytest.fixture
def cpu_runtime():
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    debug_mode = torch.get_deterministic_debug_mode()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    with torch.random.fork_rng(devices=[]):
        try:
            yield TrainingRuntime(device="cpu")
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            torch.set_deterministic_debug_mode(debug_mode)
            torch.backends.cudnn.deterministic = cudnn_deterministic
            torch.backends.cudnn.benchmark = cudnn_benchmark


class TestTrainModelEarlyStopping:
    def test_restores_weights_from_best_validation_epoch(self, monkeypatch, cpu_runtime):
        def fake_train_one_epoch(*, model, **_):
            model.value.data += 1.0
            return 0.0

        val_losses = iter([1.0, 0.5, 0.8, 0.9])

        def fake_evaluate_model(**_):
            return _metrics(next(val_losses))

        monkeypatch.setattr(train_module, "train_one_epoch", fake_train_one_epoch)
        monkeypatch.setattr(train_module, "evaluate_model", fake_evaluate_model)

        model = _TrackedModel()
        trained = train_model(
            model=model,
            train_loader=[],
            val_loader=[],
            num_epochs=10,
            learning_rate=0.1,
            patience=2,
            runtime=cpu_runtime,
        )

        assert trained is model
        assert model.value.item() == pytest.approx(2.0)

    def test_stops_after_patience_exhausted(self, monkeypatch, cpu_runtime):
        epochs_run = {"count": 0}

        def fake_train_one_epoch(*, model, **_):
            epochs_run["count"] += 1
            return 0.0

        val_losses = iter([1.0, 0.5, 0.8, 0.9, 0.95, 0.99])

        def fake_evaluate_model(**_):
            return _metrics(next(val_losses))

        monkeypatch.setattr(train_module, "train_one_epoch", fake_train_one_epoch)
        monkeypatch.setattr(train_module, "evaluate_model", fake_evaluate_model)

        train_model(
            model=_TrackedModel(),
            train_loader=[],
            val_loader=[],
            num_epochs=10,
            learning_rate=0.1,
            patience=2,
            runtime=cpu_runtime,
        )

        assert epochs_run["count"] == 4
