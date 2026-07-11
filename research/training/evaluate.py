from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EvaluationMetrics:
    loss: float

    accuracy: float
    majority_accuracy: float
    accuracy_lift: float
    balanced_accuracy: float

    precision: float
    recall: float
    specificity: float
    f1: float

    roc_auc: float
    average_precision: float
    brier_score: float

    target_positive_rate: float
    prediction_positive_rate: float

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


def _safe_divide(
    numerator: float,
    denominator: float,
) -> float:
    if denominator == 0:
        return 0.0

    return numerator / denominator


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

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
        all_probabilities: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        for features, targets in data_loader:
            features = features.to(device)
            targets = targets.to(device)

            logits = model(features)
            loss = criterion(logits, targets)

            batch_size = features.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probabilities = torch.sigmoid(logits)
            all_probabilities.append(probabilities.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
            predictions = (probabilities >= threshold).to(targets.dtype)

            true_positives += int(((predictions == 1) & (targets == 1)).sum().item())

            false_positives += int(((predictions == 1) & (targets == 0)).sum().item())

            true_negatives += int(((predictions == 0) & (targets == 0)).sum().item())

            false_negatives += int(((predictions == 0) & (targets == 1)).sum().item())

            target_positive_count += int((targets == 1).sum().item())

            prediction_positive_count += int((predictions == 1).sum().item())

    if total_samples == 0:
        raise ValueError("Cannot evaluate model on an empty data loader")
    targets_np = np.concatenate(all_targets)
    probabilities_np = np.concatenate(all_probabilities)

    roc_auc = roc_auc_score(
        targets_np,
        probabilities_np,
    )

    average_precision = average_precision_score(
        targets_np,
        probabilities_np,
    )

    brier_score = brier_score_loss(
        targets_np,
        probabilities_np,
    )
    target_positive_rate = target_positive_count / total_samples
    prediction_positive_rate = prediction_positive_count / total_samples

    majority_accuracy = max(
        target_positive_rate,
        1.0 - target_positive_rate,
    )

    accuracy = _safe_divide(
        true_positives + true_negatives,
        total_samples,
    )

    precision = _safe_divide(
        true_positives,
        true_positives + false_positives,
    )

    recall = _safe_divide(
        true_positives,
        true_positives + false_negatives,
    )

    specificity = _safe_divide(
        true_negatives,
        true_negatives + false_positives,
    )

    balanced_accuracy = (recall + specificity) / 2.0

    f1 = _safe_divide(
        2.0 * precision * recall,
        precision + recall,
    )

    return EvaluationMetrics(
        loss=total_loss / total_samples,
        accuracy=accuracy,
        majority_accuracy=majority_accuracy,
        accuracy_lift=accuracy - majority_accuracy,
        balanced_accuracy=balanced_accuracy,
        precision=precision,
        recall=recall,
        specificity=specificity,
        f1=f1,
        roc_auc=roc_auc,
        average_precision=average_precision,
        brier_score=brier_score,
        target_positive_rate=target_positive_rate,
        prediction_positive_rate=prediction_positive_rate,
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
    )
