"""Exact specialization of the frozen p-bit prefix for unit vertex-cover constraints."""

import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from experiments.conditional_search_v1.block import independent
from experiments.matched_blocks_v1.masks import bijections


def select(a, x, best):
    # Count uncovered undirected edges, then minimize the size of the proposed cover.
    z = 1 - x
    v = ((z @ a) * z).sum(1) // 2
    f = x.sum(1)
    i = int(np.lexsort((np.arange(len(x)), f, v))[0])
    if best is None or (v[i], f[i]) < best[:2]:
        return (int(v[i]), int(f[i]), x[i].tolist())
    return best


def blocks(a, cid, s):
    rng = np.random.default_rng(seed(cid, s, "free162"))
    return [independent(a != 0, rng.permutation(len(a))) for _ in range(37)]


def draw(a, cid, s, masks, mode):
    """Two corners cancel analytically. A bit's field only counts uncovered neighbors."""
    n = len(a)
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, n), dtype=np.int64)
    best = visited = select(a, x, None)
    perm = bijections(a != 0, cid, s)["by_degree"] if mode == "degree" else np.arange(n)
    for j, mask in enumerate(masks):
        free = perm[mask]
        old = x[:, free]
        u = (1 - x) @ a[:, free]
        d = 1 / n - 3 * u
        t = min(0.02, 1 / (4 * n)) ** ((16 + 48 * j) / 2048)
        z = rng.random(d.shape)
        optimum = u > 0
        if mode == "greedy":
            proposal = optimum
        elif mode == "coin":
            proposal = z < 0.5
        elif mode == "metro":
            flip = z < np.exp(np.minimum(0, -d * (1 - 2 * old) / t))
            proposal = np.where(flip, 1 - old, old)
        elif mode in ("gibbs", "degree"):
            proposal = z < 1 / (1 + np.exp(np.clip(d / t, -700, 700)))
        else:
            raise ValueError(mode)
        x[:, free] = proposal
        y = x.copy()
        y[:, free] = optimum
        best = select(a, y, best)
        if mode == "gibbs":
            visited = select(a, x, visited)
    if mode == "gibbs" and best[:2] > visited[:2]:
        raise ValueError("readout dominance")
    return best[2], visited[2]


def serial(a, cid, s, steps):
    """Single-bit heat bath with cached degrees and the same fractional cooling span."""
    n = len(a)
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, n))
    u = (1 - x) @ a
    v = (u * (1 - x)).sum(1) // 2
    f = x.sum(1)
    best = select(a, x, None)
    order = np.arange(16)
    for j in range(steps):
        k = int(rng.integers(n))
        delta = 1 - 2 * x[:, k]
        dv = -delta * u[:, k]
        t = min(0.02, 1 / (4 * n)) ** (((j + 1) / (steps + 1)) * (1792 / 2048))
        take = rng.random(16) < 1 / (
            1 + np.exp(np.clip((delta / n + 3 * dv) / t, -700, 700))
        )
        update = take * delta
        v += take * dv
        f += update
        u -= update[:, None] * a[k]
        x[:, k] += update
        i = int(np.lexsort((order, f, v))[0])
        if (v[i], f[i]) < best[:2]:
            best = int(v[i]), int(f[i]), x[i].tolist()
    if not np.array_equal(u, (1 - x) @ a):
        raise ValueError("degree cache")
    return best[2]


def min_degree(a):
    """Complement of a maximal independent set, smallest current degree first."""
    free = np.ones(len(a), bool)
    x = np.ones(len(a), int)
    while free.any():
        js = np.flatnonzero(free)
        i = js[(a @ free)[js].argmin()]
        x[i] = 0
        free[a[i] != 0] = False
        free[i] = False
    return x.tolist()
