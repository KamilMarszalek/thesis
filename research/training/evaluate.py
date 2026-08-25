from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EvaluationMetrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    target_positive_rate: float
    prediction_positive_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator != 0 else 0.0


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    model.eval()

    total_loss = 0.0
    total_samples = 0

    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0

    target_positive_count = 0
    prediction_positive_count = 0

    with torch.no_grad():
        for features, targets in data_loader:
            features = features.to(device)
            targets = targets.to(device)

            logits = model(features)
            loss = criterion(logits, targets)

            batch_size = features.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= threshold).float()

            true_positives += ((predictions == 1) & (targets == 1)).sum().item()
            false_positives += ((predictions == 1) & (targets == 0)).sum().item()
            true_negatives += ((predictions == 0) & (targets == 0)).sum().item()
            false_negatives += ((predictions == 0) & (targets == 1)).sum().item()

            target_positive_count += (targets == 1).sum().item()
            prediction_positive_count += (predictions == 1).sum().item()

    if total_samples == 0:
        raise ValueError("Cannot evaluate model on an empty data loader")

    accuracy = _safe_divide(true_positives + true_negatives, total_samples)
    precision = _safe_divide(true_positives, true_positives + false_positives)
    recall = _safe_divide(true_positives, true_positives + false_negatives)
    f1 = _safe_divide(2 * precision * recall, precision + recall)

    return EvaluationMetrics(
        loss=total_loss / total_samples,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        target_positive_rate=target_positive_count / total_samples,
        prediction_positive_rate=prediction_positive_count / total_samples,
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
    )


def metrics_from_probabilities(
    probabilities: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    if len(probabilities) == 0:
        raise ValueError("Cannot evaluate a model on empty predictions")
    if len(probabilities) != len(targets):
        raise ValueError(
            f"probabilities and targets must have the same length: "
            f"{len(probabilities)} != {len(targets)}"
        )

    predictions = probabilities >= threshold
    positives = targets == 1

    true_positives = int((predictions & positives).sum())
    false_positives = int((predictions & ~positives).sum())
    true_negatives = int((~predictions & ~positives).sum())
    false_negatives = int((~predictions & positives).sum())
    total = len(probabilities)

    clipped = np.clip(probabilities, np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).eps)
    loss = float(-np.mean(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped)))

    accuracy = _safe_divide(true_positives + true_negatives, total)
    precision = _safe_divide(true_positives, true_positives + false_positives)
    recall = _safe_divide(true_positives, true_positives + false_negatives)

    return EvaluationMetrics(
        loss=loss,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=_safe_divide(2 * precision * recall, precision + recall),
        target_positive_rate=float(positives.mean()),
        prediction_positive_rate=float(predictions.mean()),
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
    )
