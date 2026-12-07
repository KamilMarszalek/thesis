"""Deterministic fit and tensor provenance utilities."""

import hashlib
import json
import struct
from collections.abc import Iterator

import torch
from torch.utils.data import BatchSampler


class RecordedBatchSampler(BatchSampler):
    """Hash the batch lengths and dataset indices yielded in each complete pass."""

    def __init__(self, sampler, batch_size: int, drop_last: bool) -> None:
        super().__init__(sampler, batch_size, drop_last)
        self.epoch_sha256: list[str] = []

    def __iter__(self) -> Iterator[list[int]]:
        digest = hashlib.sha256()
        for batch in super().__iter__():
            digest.update(struct.pack(f"<{len(batch) + 1}Q", len(batch), *batch))
            yield batch
        self.epoch_sha256.append(digest.hexdigest())


def tensor_identity(tensor: torch.Tensor) -> dict[str, object]:
    """Identify effective CPU input values in row-major order."""
    array = tensor.detach().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "sha256": hashlib.sha256(memoryview(array)).hexdigest(),
    }


def configuration_id(config: dict[str, object]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
