from dataclasses import dataclass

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
    majority_accuracy: float
    accuracy_lift: float
    balanced_accuracy: float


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
            positive_rate = target_positive_count / total_samples
            negative_rate = 1.0 - positive_rate
            majority_accuracy = max(positive_rate, negative_rate)

            true_positive_rate = _safe_divide(
                true_positives,
                true_positives + false_negatives,
            )
            true_negative_rate = _safe_divide(
                true_negatives,
                true_negatives + false_positives,
            )

            balanced_accuracy = (true_positive_rate + true_negative_rate) / 2.0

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
        majority_accuracy=majority_accuracy,
        balanced_accuracy=balanced_accuracy,
        accuracy_lift=accuracy - majority_accuracy,
    )
