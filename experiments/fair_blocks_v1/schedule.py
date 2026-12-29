"""One-pass maximal independent sets, with the longest untouched vertices first."""

import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from experiments.cut_readout_v1.kernel import greedy
from experiments.contract_feedback_v1.archive import require


def age(ptr, col, n, cid, s, steps=37):
    rng = np.random.default_rng(seed(cid, s, "free162"))
    last = np.full(n, -1, dtype=np.int64)
    deg = np.diff(ptr)
    blocks = []
    for j in range(steps):
        order = rng.permutation(n)
        order = order[np.argsort(last[order], kind="stable")]
        chosen = greedy(ptr, col, order)
        last[chosen] = j
        require(np.all(j - last <= deg), "maximum wait")
        blocks.append(chosen)
    return blocks


def trim(left, right, cid, s):
    rng = np.random.default_rng(seed(cid, s, "width"))
    a, b = [], []
    for x, y in zip(left, right, strict=True):
        size = min(len(x), len(y))
        a.append(
            x if len(x) == size else x[np.sort(rng.choice(len(x), size, replace=False))]
        )
        b.append(
            y if len(y) == size else y[np.sort(rng.choice(len(y), size, replace=False))]
        )
    return a, b


def summary(a, blocks):
    freq = np.bincount(np.concatenate(blocks), minlength=a.shape[0])
    return dict(
        vertices=len(freq),
        unseen=int(np.count_nonzero(freq == 0)),
        low=int(np.count_nonzero((freq == 0) & (np.diff(a.indptr) < len(blocks)))),
        draws=int(freq.sum()),
        imbalance=float(np.std(freq) / np.mean(freq)),
    )
