import math

from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from research.models.dataset import TabularSplit
from research.training.evaluate import EvaluationMetrics, metrics_from_probabilities

MODEL_NAMES = ("gradient_boosting", "random_forest")


def build_model(name: str, seed: int) -> ClassifierMixin:
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unknown model '{name}'. Valid models: {', '.join(MODEL_NAMES)}")


def fit_and_score(
    model: ClassifierMixin,
    split: TabularSplit,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    model.fit(split.train_x, split.train_y)
    probabilities = model.predict_proba(split.val_x)[:, 1]
    return metrics_from_probabilities(probabilities, split.val_y, threshold=threshold)


def base_rate_entropy(positive_rate: float) -> float | None:
    if positive_rate <= 0.0 or positive_rate >= 1.0:
        return None
    return -(
        positive_rate * math.log(positive_rate) + (1 - positive_rate) * math.log(1 - positive_rate)
    )
