"""The timestamp-aware batch packer both arms share.

Pairwise ranking needs every asset of a timestamp in the same optimiser step, so the historical
row-shuffled minibatch cannot be used. The packer below is the one replacement, and both arms
receive the identical plan: same timestamps, same rows, same boundaries, same order. The plan is
a pure function of the window's (timestamp, N_t) metadata, the epoch number and the packer seed;
it never sees a feature, a target or a model, so it cannot differ between REG and RANK.

Rows must be stored in canonical order -- sorted by timestamp, then symbol -- so that a timestamp
is the contiguous row range offsets[t] : offsets[t] + sizes[t].
"""

import hashlib

import numpy as np

from research.xsec_ranking.contract import FIXED_EPOCHS, PACKER_SEED, ROW_BUDGET


def epoch_permutation(n_timestamps, epoch, seed=PACKER_SEED):
    """The epoch's timestamp order, from its own PCG64 stream (independent of torch RNG)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))
    return rng.permutation(int(n_timestamps))


def pack(order, sizes, budget=ROW_BUDGET):
    """Greedy packing of whole timestamps, in the given order, under a row budget.

    A timestamp is never split. One that alone exceeds the budget becomes its own batch.
    Returns a list of int64 arrays of timestamp positions.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    batches, current, rows = [], [], 0
    for position in np.asarray(order, dtype=np.int64):
        n = int(sizes[position])
        if current and rows + n > budget:
            batches.append(np.asarray(current, dtype=np.int64))
            current, rows = [], 0
        current.append(int(position))
        rows += n
    if current:
        batches.append(np.asarray(current, dtype=np.int64))
    return batches


def offsets_of(sizes):
    sizes = np.asarray(sizes, dtype=np.int64)
    return np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)


def rows_of(batch, offsets, sizes):
    """Canonical row ids of a batch: whole timestamps, in batch order, symbols in canonical order."""
    return np.concatenate([np.arange(offsets[t], offsets[t] + sizes[t], dtype=np.int64) for t in batch])


def build_plan(sizes, epochs=FIXED_EPOCHS, budget=ROW_BUDGET, seed=PACKER_SEED):
    """The whole training plan of one window: epochs x batches x timestamp positions."""
    sizes = np.asarray(sizes, dtype=np.int64)
    return [pack(epoch_permutation(len(sizes), epoch, seed), sizes, budget) for epoch in range(epochs)]


def row_key_sha256(timestamps_ns, symbols):
    """Digest of the canonical row keys (timestamp ns, symbol), in canonical row order."""
    digest = hashlib.sha256()
    digest.update(np.asarray(timestamps_ns, dtype=np.int64).tobytes())
    digest.update("\x1f".join(map(str, symbols)).encode("utf-8"))
    return digest.hexdigest()


def plan_sha256(plan, sizes, stamp_ns, row_keys_digest):
    """Digest of timestamp order, batch boundaries and row ids over every epoch.

    `stamp_ns` maps a timestamp position to its int64 ns value, so the digest names real hours,
    and the row-key digest binds the row ids to concrete (timestamp, symbol) rows.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    offsets = offsets_of(sizes)
    stamp_ns = np.asarray(stamp_ns, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(row_keys_digest.encode("ascii"))
    for epoch, batches in enumerate(plan):
        digest.update(b"E" + np.int64(epoch).tobytes())
        for batch in batches:
            digest.update(b"B" + np.int64(len(batch)).tobytes())
            digest.update(stamp_ns[batch].tobytes())
            digest.update(rows_of(batch, offsets, sizes).tobytes())
    return digest.hexdigest()


def plan_statistics(plan, sizes):
    """Rows, timestamps and pairs per batch over the whole plan (feasibility only)."""
    sizes = np.asarray(sizes, dtype=np.int64)
    rows, stamps, pairs, padded = [], [], [], []
    for batches in plan:
        for batch in batches:
            n = sizes[batch]
            rows.append(int(n.sum()))
            stamps.append(len(batch))
            pairs.append(int((n * (n - 1) // 2).sum()))
            padded.append(int(len(batch) * int(n.max()) ** 2))
    return dict(rows=np.asarray(rows), timestamps=np.asarray(stamps),
                pairs=np.asarray(pairs), padded_entries=np.asarray(padded))


def check_plan(plan, sizes, budget=ROW_BUDGET):
    """Integrity facts of a plan: every timestamp exactly once per epoch, never split."""
    sizes = np.asarray(sizes, dtype=np.int64)
    facts = dict(epochs=len(plan), every_timestamp_once_per_epoch=True,
                 batches_over_budget=0, over_budget_batches_are_single_oversized_timestamps=True)
    for batches in plan:
        seen = np.concatenate(batches)
        if len(seen) != len(sizes) or not np.array_equal(np.sort(seen), np.arange(len(sizes))):
            facts["every_timestamp_once_per_epoch"] = False
        for batch in batches:
            total = int(sizes[batch].sum())
            if total > budget:
                facts["batches_over_budget"] += 1
                if not (len(batch) == 1 and sizes[batch[0]] > budget):
                    facts["over_budget_batches_are_single_oversized_timestamps"] = False
    return facts
