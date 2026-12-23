"""The common model contract and the versioned model package manifest.

Contract (independent of the network architecture):
  input  float32 array [batch_size, sequence_length, num_features], features in package order;
  output float64 array [batch_size], one finite ranking score per sample, same sample order;
  orientation: a higher score means a better *relative* expected outcome inside one hourly
  cross-section. The score is not a return forecast and its scale is model specific; the
  strategy only consumes cross-sectional ranks and cross-sectionally centred values of it.

Everything architecture specific (channel-first layouts, output squeezing) lives in adapters.
"""

from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, Field

SUPPORTED_FORMAT_VERSIONS = {"1.0"}


class ModelContractError(RuntimeError):
    """The package, the model or its output violates the contract. No decision may use it."""


class RankingModel(Protocol):
    sequence_length: int
    num_features: int

    def score(self, x: np.ndarray) -> np.ndarray: ...


class Architecture(BaseModel):
    type: str
    config: dict = Field(default_factory=dict)


class Checkpoint(BaseModel):
    path: str
    sha256: str
    format: Literal["torch_state_dict"] = "torch_state_dict"
    original_path: str | None = None


class FeaturePipelineRef(BaseModel):
    name: str
    version: str


class Preprocessing(BaseModel):
    dtype: Literal["float32"] = "float32"
    regime_lag_hours: int = 48
    min_cross_section: int = 20
    window_rule: str = "consecutive same-asset hourly rows ending at the origin hour, no fill"
    base_normalisation: str = "cross-sectional percentile rank per hour (holdout.build_panel)"


class Normalisation(BaseModel):
    """Fitted normalisation parameters, if any. Cross-sectional ranks need none."""

    type: Literal["none", "cross_sectional_rank"] = "cross_sectional_rank"
    parameters: dict = Field(default_factory=dict)


class ScoreSemantics(BaseModel):
    orientation: Literal["higher_is_better"] = "higher_is_better"
    semantics: str = "uncalibrated relative ranking score"
    finite_required: bool = True


class Training(BaseModel):
    window_start_utc: str | None = None
    window_end_exclusive_utc: str | None = None
    last_label_close_utc: str | None = None
    protocol_sha256: str | None = None
    seed: int | None = None
    epochs: int | None = None
    trained: bool = True
    note: str = ""


class ModelManifest(BaseModel):
    format_version: str
    model_id: str
    model_version: str
    display_name: str = ""
    architecture: Architecture
    checkpoint: Checkpoint
    sequence_length: int = Field(gt=0)
    features: list[str] = Field(min_length=1)
    feature_pipeline: FeaturePipelineRef
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    normalisation: Normalisation = Field(default_factory=Normalisation)
    score: ScoreSemantics = Field(default_factory=ScoreSemantics)
    strategy_file: str = "strategy.json"
    training: Training = Field(default_factory=Training)
    synthetic: bool = False
    provenance: dict = Field(default_factory=dict)


def check_scores(scores: ArrayLike, batch: int) -> np.ndarray:
    """Shape, dtype and finiteness of a model's output: the part of the contract callers rely on."""
    scores = np.asarray(scores, dtype="float64").reshape(-1)
    if scores.shape != (batch,):
        raise ModelContractError(f"Model returned {scores.shape}, expected ({batch},)")
    if not np.isfinite(scores).all():
        raise ModelContractError(
            f"Model returned {int((~np.isfinite(scores)).sum())} non-finite scores"
        )
    return scores
