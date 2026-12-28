"""Exact completion between two feasible covers; extract one proposal per p-bit chain."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from qihc.experiment_runtime.pbit_control import seed
from experiments.msrc_cover_v1.kernel import blocks, min_degree, independent


def is_cover(a, x):
    free = np.flatnonzero(np.asarray(x) == 0)
    return not a[np.ix_(free, free)].any()


def combine(a, base, other):
    """Use the alternating forest from unmatched left vertices (Konig's theorem)."""
    x, y = np.asarray(base, dtype=int), np.asarray(other, dtype=int)
    left = np.flatnonzero((x == 1) & (y == 0))
    right = np.flatnonzero((x == 0) & (y == 1))
    if not len(left):
        return x.tolist()
    h = a[np.ix_(left, right)]
    if not len(right):
        return y.tolist()
    match = maximum_bipartite_matching(csr_matrix(h), perm_type="column")
    visit = match < 0
    if not visit.any():
        return x.tolist()
    while True:
        adjacent = h[visit].any(0)
        extended = visit | ((match >= 0) & adjacent[np.maximum(match, 0)])
        if np.array_equal(extended, visit):
            break
        visit = extended
    result = x.copy()
    result[left[visit]] = 0
    result[right[adjacent]] = 1
    assert result.sum() == (x & y).sum() + np.sum(match >= 0)
    assert result.sum() <= min(x.sum(), y.sum()) and is_cover(a, result)
    return result.tolist()


def chain_records(a, cid, s):
    """Track 16 answers at the same 37 steps as E005-1.68, no extra proposals."""
    n = len(a)
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, n))

    def costs(y):
        free = 1 - y
        return (((free @ a) * free).sum(1) // 2) * (n + 1) + y.sum(1)

    best = x.copy()
    cost = costs(x)
    answer = x[cost.argmin()].tolist()
    for j, ix in enumerate(blocks(a, cid, s)):
        u = (1 - x) @ a[:, ix]
        field = 1 / n - 3 * u
        t = min(0.02, 1 / (4 * n)) ** ((16 + 48 * j) / 2048)
        x[:, ix] = rng.random(field.shape) < 1 / (
            1 + np.exp(np.clip(field / t, -700, 700))
        )
        y = x.copy()
        y[:, ix] = u > 0
        val = costs(y)
        if val.min() < cost.min():
            answer = y[val.argmin()].tolist()
        improved = val < cost
        best[improved] = y[improved]
        cost = np.minimum(cost, val)
    return [p.tolist() for p, v in zip(best, cost) if v <= n], answer


def alternatives(a, cid, s):
    rng = np.random.default_rng(seed(cid, s, "restart69"))
    deg = []
    basic = []
    for _ in range(16):
        order = rng.permutation(len(a))
        cover = np.empty(len(a), dtype=int)
        cover[order] = min_degree(a[np.ix_(order, order)])
        deg.append(cover.tolist())
        x = np.ones(len(a), int)
        x[independent(a != 0, order)] = 0
        basic.append(x.tolist())
    return deg, basic


def improve(a, start, pool):
    x = start
    for p in pool:
        x = combine(a, x, p)
    return x


def policy(a, cid, s, expected):
    start = min_degree(a)
    samples, x = chain_records(a, cid, s)
    if x != expected:
        raise ValueError("parent replay")
    deg, basic = alternatives(a, cid, s)
    if not all(is_cover(a, p) for p in [start, *samples, *deg, *basic]):
        raise ValueError("invalid input")
    mixed = [p for pair in zip(deg[:8], samples[:8]) for p in pair]
    results = dict(
        anchor=start,
        select=min([start, *samples], key=sum),
        merged=improve(a, start, samples),
        degree_best=min([start, *deg], key=sum),
        degree_merge=improve(a, start, deg),
        mixed=improve(a, start, mixed),
        random_merge=improve(a, start, basic),
    )
    if not all(is_cover(a, p) and sum(p) <= sum(start) for p in results.values()):
        raise ValueError("invalid output")
    return results, len(samples)
