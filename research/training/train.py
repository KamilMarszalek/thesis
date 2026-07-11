import copy
import logging

import torch
from torch import nn
from torch.utils.data import DataLoader

from research.training.evaluate import (
    EvaluationMetrics,
    evaluate_model,
)

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float | None = None,
) -> float:
    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, targets in train_loader:
        features = features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)
        loss = criterion(logits, targets)

        loss.backward()

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm,
            )

        optimizer.step()

        batch_size = features.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot train model on an empty train loader")

    return total_loss / total_samples


def _log_epoch_metrics(
    epoch: int,
    num_epochs: int,
    train_loss: float,
    val_metrics: EvaluationMetrics,
    best_val_loss: float,
    learning_rate: float,
) -> None:
    logger.info(
        (
            "Epoch %d/%d | "
            "Train Loss: %.4f | "
            "Val Loss: %.4f | "
            "Best Val Loss: %.4f | "
            "Val Acc: %.4f | "
            "Majority Acc: %.4f | "
            "Acc Lift: %+.4f | "
            "Balanced Acc: %.4f | "
            "Precision: %.4f | "
            "Recall: %.4f | "
            "Specificity: %.4f | "
            "F1: %.4f | "
            "Target + Rate: %.4f | "
            "Pred + Rate: %.4f | "
            "LR: %.2e"
        ),
        epoch + 1,
        num_epochs,
        train_loss,
        val_metrics.loss,
        best_val_loss,
        val_metrics.accuracy,
        val_metrics.majority_accuracy,
        val_metrics.accuracy_lift,
        val_metrics.balanced_accuracy,
        val_metrics.precision,
        val_metrics.recall,
        val_metrics.specificity,
        val_metrics.f1,
        val_metrics.target_positive_rate,
        val_metrics.prediction_positive_rate,
        learning_rate,
    )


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
    max_grad_norm: float | None = None,
) -> nn.Module:
    if num_epochs <= 0:
        raise ValueError("num_epochs must be positive")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    if patience <= 0:
        raise ValueError("patience must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Using device: %s", device)

    model.to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    best_val_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_grad_norm=max_grad_norm,
        )

        val_metrics = evaluate_model(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
        )

        improved = val_metrics.loss < best_val_loss - min_delta

        if improved:
            best_val_loss = val_metrics.loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        scheduler.step(val_metrics.loss)

        current_learning_rate = float(optimizer.param_groups[0]["lr"])

        _log_epoch_metrics(
            epoch=epoch,
            num_epochs=num_epochs,
            train_loss=train_loss,
            val_metrics=val_metrics,
            best_val_loss=best_val_loss,
            learning_rate=current_learning_rate,
        )

        if epochs_without_improvement >= patience:
            logger.info(
                ("Early stopping after %d epochs without improvement"),
                patience,
            )
            break

    model.load_state_dict(best_model_state)

    logger.info(
        "Restored checkpoint with best Val Loss: %.4f",
        best_val_loss,
    )

    return model
