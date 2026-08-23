import copy
import logging

import torch
from torch import nn
from torch.utils.data import DataLoader

from research.training.evaluate import EvaluationMetrics, evaluate_model

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    """Fail loudly when GPU training was asked for and is not available."""
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch reports it unavailable. "
            f"Installed build: {torch.__version__}"
        )
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, targets in train_loader:
        features = features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits = model(features)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        batch_size = features.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot train model on an empty train loader")

    return total_loss / total_samples


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    learning_rate: float,
    patience: int = 10,
    min_delta: float = 1e-4,
    threshold: float = 0.5,
    weight_decay: float = 0.0,
    device: str = "auto",
) -> nn.Module:
    device = resolve_device(device)
    logger.info("Using device: %s", device)

    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_model_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
        )

        if val_metrics.loss < best_val_loss - min_delta:
            best_val_loss = val_metrics.loss
            best_model_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        _log_epoch_metrics(
            epoch=epoch,
            num_epochs=num_epochs,
            train_loss=train_loss,
            val_metrics=val_metrics,
            best_val_loss=best_val_loss,
        )

        if epochs_without_improvement >= patience:
            logger.info(
                "Early stopping triggered after %d epochs without improvement.",
                patience,
            )
            logger.info("Best Val Loss: %.4f", best_val_loss)
            break

    model.load_state_dict(best_model_dict)
    return model


def _log_epoch_metrics(
    epoch: int,
    num_epochs: int,
    train_loss: float,
    val_metrics: EvaluationMetrics,
    best_val_loss: float,
) -> None:
    logger.info(
        (
            "Epoch %d/%d | "
            "Train Loss: %.4f | "
            "Val Loss: %.4f | "
            "Best Val Loss: %.4f | "
            "Val Acc: %.4f | "
            "Precision: %.4f | "
            "Recall: %.4f | "
            "F1: %.4f | "
            "Target + Rate: %.4f | "
            "Pred + Rate: %.4f"
        ),
        epoch + 1,
        num_epochs,
        train_loss,
        val_metrics.loss,
        best_val_loss,
        val_metrics.accuracy,
        val_metrics.precision,
        val_metrics.recall,
        val_metrics.f1,
        val_metrics.target_positive_rate,
        val_metrics.prediction_positive_rate,
    )
