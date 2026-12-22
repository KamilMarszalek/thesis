"""Frozen sample, target and batch identities for the deployed training run."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.features import FEATURES, SEQUENCE_LENGTH
from train.dataset import Dataset

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "paper_trading/model_packages/tcn_l24_repaired_final_pre2026_v2"
)
SEED = 1735
EPOCHS = 9
BATCH_SEED = 1729
BUDGET = 16_384
WINDOW_HASH = "16a9b4d27dfa50ac0fdd7e37c774d698d384881c7d84de67b8237883acb46738"
TARGET_HASH = "584e4ff2027b56e8bf8d65348db9967d17a889b72d83004df692eef96f566850"


def reference() -> dict:
    return json.loads((REFERENCE / "manifest.json").read_text(encoding="utf-8"))


def batches(sizes: np.ndarray, epoch: int) -> list[np.ndarray]:
    """Shuffle whole hours on an independent stream, never splitting an hour."""
    rng = np.random.default_rng(np.random.SeedSequence([BATCH_SEED, epoch]))
    order = rng.permutation(len(sizes))
    result = []
    start = count = 0
    for i, size in enumerate(sizes[order]):
        if count and count + size > BUDGET:
            result.append(order[start:i])
            start = i
            count = 0
        count += size
    result.append(order[start:])
    return result


def row_ids(batch: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return np.concatenate([np.arange(offsets[i], offsets[i + 1], dtype="<i8") for i in batch])


def winsor_bounds_match(bounds: np.ndarray, original: list[float]) -> bool:
    """The direct formula rounds both reference bounds one float64 step outwards."""
    linear = np.nextafter(original, [-np.inf, np.inf])
    return np.array_equal(bounds, original) or np.array_equal(bounds, linear)


def verify(data: Dataset, allow_changed_metrics: bool = False) -> dict:
    """Compare every input window, clipped label, row key and batch with the original fit.

    Changed metrics alter only the input windows, so all other checks always apply.
    """
    manifest = reference()
    expected = manifest["provenance"]
    n = len(data.rows)
    if (
        n != expected["train_rows"]
        or data.windows.shape != (n, SEQUENCE_LENGTH)
        or data.targets.shape != (n,)
        or data.values.shape[1] != len(FEATURES)
        or data.values.dtype != np.float32
        or data.targets.dtype != np.float32
        or list(FEATURES) != manifest["features"]
        or not winsor_bounds_match(data.bounds, expected["winsor_bounds"])
    ):
        raise ValueError(f"Training contract mismatch: {n} rows, bounds {data.bounds.tolist()}")
    stamps = pd.DatetimeIndex(data.rows.timestamp).as_unit("ns").asi8
    keys = hashlib.sha256(stamps.tobytes())
    keys.update("\x1f".join(data.rows.symbol).encode())
    times, sizes = np.unique(stamps, return_counts=True)
    offsets = np.r_[0, sizes.cumsum()]
    plan = hashlib.sha256(keys.hexdigest().encode())
    for epoch in range(EPOCHS):
        plan.update(b"E" + np.int64(epoch).tobytes())
        for batch in batches(sizes, epoch):
            plan.update(b"B" + np.int64(len(batch)).tobytes())
            plan.update(times[batch].tobytes())
            plan.update(row_ids(batch, offsets).tobytes())
    windows = hashlib.sha256()
    for block in np.array_split(data.windows, 128):
        windows.update(data.values[block].tobytes())
    hashes = {
        "train_row_key_sha256": keys.hexdigest(),
        "plan_sha256": plan.hexdigest(),
        "target_sha256": hashlib.sha256(data.targets.tobytes()).hexdigest(),
        "windows_sha256": windows.hexdigest(),
    }
    required = {**expected, "target_sha256": TARGET_HASH, "windows_sha256": WINDOW_HASH}
    for name, value in hashes.items():
        if value != required[name] and not (allow_changed_metrics and name == "windows_sha256"):
            raise ValueError(f"{name} mismatch: {value}, expected {required[name]}")
    return dict(
        **hashes,
        original_inputs=hashes["windows_sha256"] == WINDOW_HASH,
        train_rows=n,
        winsor_bounds=data.bounds.tolist(),
        batch_seed=BATCH_SEED,
        row_budget=BUDGET,
    )
