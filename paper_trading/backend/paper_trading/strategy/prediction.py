"""Prediction Engine: model scores for the ready origins of each decision hour.

The model is scored one decision hour at a time, so batching and reduction shape never depend on
later hours. A score is an uncalibrated ranking score: higher = more attractive; only its order
inside the hour and its distance from the hour's median are used downstream.
"""

import numpy as np
import pandas as pd

from paper_trading.model.architectures import TorchRankingModel
from paper_trading.model.contract import ModelManifest
from paper_trading.strategy.features import FeatureBatch

SCORE = "score"


class PredictionEngine:
    def __init__(self, model: TorchRankingModel, manifest: ModelManifest) -> None:
        self.model = model
        self.manifest = manifest

    def score(self, batch: FeatureBatch) -> pd.DataFrame:
        """DataFrame[timestamp, symbol, score, return_168h_rank] for the ready origins of `batch`."""
        ready = batch.ready_keys
        if ready.empty:
            return pd.DataFrame(
                {
                    "timestamp": pd.DatetimeIndex([], tz="UTC"),
                    "symbol": pd.Series(dtype=str),
                    SCORE: pd.Series(dtype=float),
                    "return_168h_rank": pd.Series(dtype=float),
                }
            )
        if len(ready) != len(batch.x):
            raise RuntimeError("Feature batch rows do not align with ready origins")
        out = np.empty(len(ready))
        for _, positions in ready.groupby("timestamp", sort=True).indices.items():
            out[positions] = self.model.score(np.ascontiguousarray(batch.x[positions]))
        ready[SCORE] = out
        ranks = batch.ranks[["timestamp", "symbol", "return_168h_rank"]]
        scored = ready.merge(ranks, on=["timestamp", "symbol"], how="left", validate="one_to_one")
        scored["return_168h_rank"] = scored.return_168h_rank.astype(float)
        return scored
