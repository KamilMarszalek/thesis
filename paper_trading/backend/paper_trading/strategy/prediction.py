"""Prediction Engine: model scores for the ready origins of each decision hour.

The model is scored one decision hour at a time ("group by decision time so batching and
reduction shape never depend on the suffix", as `audit_full_causality.score` does). A score is
an uncalibrated ranking score: higher = more attractive; only its order inside the hour and its
distance from the hour's median are used downstream.
"""

import numpy as np
import pandas as pd

from research.tcn_l24_final_2026 import causal_execution as causal

PRED = causal.PRED


class PredictionEngine:
    def __init__(self, model, manifest):
        self.model = model
        self.manifest = manifest

    def score(self, batch):
        """DataFrame[timestamp, symbol, score, return_168h_rank] for the ready origins of `batch`."""
        ready = batch.origins.loc[batch.origins.ready, ["timestamp", "symbol"]].reset_index(drop=True)
        if ready.empty:
            return pd.DataFrame(
                {"timestamp": pd.DatetimeIndex([], tz="UTC"), "symbol": pd.Series(dtype=str),
                 PRED: pd.Series(dtype=float), "return_168h_rank": pd.Series(dtype=float)}
            )
        if len(ready) != len(batch.x):
            raise RuntimeError("Feature batch rows do not align with ready origins")
        out = np.empty(len(ready))
        for _, positions in ready.groupby("timestamp", sort=True).indices.items():
            out[positions] = self.model.score(np.ascontiguousarray(batch.x[positions]))
        ready[PRED] = out
        spot = batch.panel[["timestamp", "symbol", "return_168h_rank"]].copy()
        spot["timestamp"] = pd.to_datetime(spot.timestamp, utc=True).dt.as_unit("ns")
        return ready.merge(spot, on=["timestamp", "symbol"], how="left", validate="one_to_one")
