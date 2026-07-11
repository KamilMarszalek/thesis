import numpy as np
import torch

from research.models.dataset import CryptoDataset


def test_dataset_uses_all_targets_for_stride_one() -> None:
    features = np.arange(
        40,
        dtype=np.float32,
    ).reshape(10, 4)

    targets = np.array(
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        dtype=np.float32,
    )

    dataset = CryptoDataset(
        features=features,
        targets=targets,
        seq_length=3,
        stride=1,
    )

    assert len(dataset) == 8
    assert dataset.end_indices.tolist() == list(range(2, 10))


def test_stride_is_applied_to_eligible_samples() -> None:
    features = np.arange(
        40,
        dtype=np.float32,
    ).reshape(10, 4)

    targets = np.zeros(
        10,
        dtype=np.float32,
    )

    dataset = CryptoDataset(
        features=features,
        targets=targets,
        seq_length=3,
        stride=3,
    )

    assert dataset.end_indices.tolist() == [
        2,
        5,
        8,
    ]


def test_dataset_returns_expected_window() -> None:
    features = np.arange(
        20,
        dtype=np.float32,
    ).reshape(5, 4)

    targets = np.array(
        [0, 0, 1, 0, 1],
        dtype=np.float32,
    )

    dataset = CryptoDataset(
        features=features,
        targets=targets,
        seq_length=3,
    )

    x, y = dataset[0]

    assert torch.equal(
        x,
        torch.from_numpy(features[:3]),
    )
    assert y.item() == 1.0
