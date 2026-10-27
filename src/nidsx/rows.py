"""Attribution rows shared by every model (docs/SPLIT_PLAN.md section 10.6, P2): for a (task, test set), 2,000 rows
stratified by class with water-filling, in a fixed random order (so the first k rows are a random subsample of
them). Same function, same data -> identical rows in the tree kernels and the neural-network kernel."""
from __future__ import annotations

import zlib

import numpy as np

SEED = 20261029


def water_fill(counts: np.ndarray, n: int) -> np.ndarray:
    """Per-class quota: classes smaller than an equal share are kept whole, the rest share the remainder."""
    quota = np.zeros_like(counts)
    left, open_ = n, [i for i in range(len(counts)) if counts[i] > 0]
    while open_ and left > 0:
        share = left // len(open_)
        small = [i for i in open_ if counts[i] - quota[i] <= share]
        if not small:
            for j, i in enumerate(open_):
                quota[i] += share + (1 if j < left - share * len(open_) else 0)
            break
        for i in small:
            left -= counts[i] - quota[i]
            quota[i] = counts[i]
            open_.remove(i)
    return quota


def attribution_rows(y: np.ndarray, task: str, ds: str, n: int = 2000) -> np.ndarray:
    """Indices into the test part (as loaded by data.load_parts), in a fixed random order."""
    rng = np.random.default_rng([SEED, zlib.crc32(f"{task}/{ds}".encode())])
    counts = np.bincount(y)
    quota = water_fill(counts, min(n, len(y)))
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), q, replace=False) for c, q in enumerate(quota) if q > 0])
    return rng.permutation(idx)
