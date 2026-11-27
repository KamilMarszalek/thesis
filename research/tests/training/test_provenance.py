import hashlib
import json
import struct

import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

from research.training.provenance import RecordedBatchSampler, configuration_id


def test_batch_receipt_preserves_original_sampler_and_rng():
    dataset = TensorDataset(torch.arange(17))
    for shuffle in (False, True):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            original = DataLoader(dataset, batch_size=4, shuffle=shuffle)
            before = [[batch.tolist() for (batch,) in original] for _ in range(3)]
            original_rng = torch.get_rng_state()

            torch.random.default_generator.manual_seed(123)
            sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
            recorded = RecordedBatchSampler(sampler, batch_size=4, drop_last=False)
            observed = [
                [batch.tolist() for (batch,) in DataLoader(dataset, batch_sampler=recorded)]
                for _ in range(3)
            ]
            assert observed == before
            assert torch.equal(torch.get_rng_state(), original_rng)
            assert recorded.epoch_sha256 == [
                hashlib.sha256(
                    b"".join(
                        struct.pack(f"<{len(batch) + 1}Q", len(batch), *batch) for batch in epoch
                    )
                ).hexdigest()
                for epoch in before
            ]


def test_configuration_id_binds_canonical_json():
    payload = {"seed": 0, "numerics": {"dtype": "float32"}}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert configuration_id(payload) == hashlib.sha256(encoded).hexdigest()
    assert configuration_id({**payload, "seed": 1}) != configuration_id(payload)
