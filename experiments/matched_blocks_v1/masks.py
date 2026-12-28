"""Matched synchronous updates with exact one-variable response for every proposal."""

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from qihc.experiment_runtime.pbit_control import seed
from experiments.conditional_search_v1.block import independent
from experiments.program_control_v1.policy import after


def linear(m):
    n = len(m["variables"])
    rows = m["constraints"]
    a = np.array([r["a"] for r in rows], float).reshape(-1, n)
    rhs = np.array([r["rhs"] for r in rows], float)
    s = np.array([{"ge": -1, "eq": 0, "le": 1}[r["op"]] for r in rows])
    return a, rhs, s


def jacobi(params, fac, x, free, scale):
    """Given the same two complete corners, evaluate individual responses analytically.

    A synchronous update freezes *all other* old bits for each selected bit.
    If two selected bits share a row or interaction this is not a block draw.
    """
    a, rhs, s = params
    _, _, q, b, sign = fac
    lo = x.copy()
    hi = x.copy()
    lo[:, free] = 0
    hi[:, free] = 1
    left, right = np.split(np.vstack([lo, hi]) @ a.T - rhs, 2)
    sub = a[:, free]
    # Recover each row's old signed slack before removing a single bit.
    old = (left + right) / 2 + (x[:, free] - 0.5) @ sub.T
    i, j = np.nonzero(sub)
    weight = sub[i, j]
    incidence = np.zeros((len(j), len(free)))
    incidence[np.arange(len(j)), j] = 1.0
    z = old[:, i] - x[:, free[j]] * weight

    def violation(slack):
        return np.where(s[i] == 0, np.abs(slack), np.maximum(0, slack * s[i]))

    v0 = violation(z)
    v1 = violation(z + weight)
    dv = (v1 - v0) @ incidence
    dc = sign * (b[free] + x @ q[:, free])
    field = dc / scale + 3 * ((v1**2 - v0**2) @ incidence)
    return field, dv, dc


def bijections(adj, cid, s):
    """A bijection is held fixed across the 37 blocks. No label information."""
    n = len(adj)
    ids = np.arange(n)
    out = dict(
        aligned=ids,
        shuffled=np.random.default_rng(seed(cid, s, "perm66")).permutation(n),
    )
    degrees = (adj & ~np.eye(n, dtype=bool)).sum(axis=1)
    perm = ids.copy()
    rng = np.random.default_rng(seed(cid, s, "degree66"))
    for k in np.unique(degrees):
        ix = ids[degrees == k]
        perm[ix] = rng.permutation(ix)
    out["by_degree"] = perm
    return out


def calc(m, fac, params, cid, s, perm):
    n = len(perm)
    rng = np.random.default_rng(seed(cid, s, "search"))
    mask = np.random.default_rng(seed(cid, s, "free162"))
    scale = objective_scale(m)
    low = min(0.02, 1 / (4 * scale))
    state = rng.integers(0, 2, (16, n))
    read = state
    best = None
    widths = 0
    conflicts = 0
    for used in range(16, 1793, 48):
        v = violations(m, read).sum(1)
        f = fac[-1] * objective(m, read) / scale
        i = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[i], f[i]) < best:
            best = (v[i], f[i])
            inc = read[i].tolist()
        if used == 1792:
            return after(m, fac, cid, s, inc, False)["program"], widths, conflicts
        free = perm[independent(fac[1], mask.permutation(n))]
        widths += len(free)
        conflicts += int(np.triu(fac[1][np.ix_(free, free)], 1).any())
        d, dv, dc = jacobi(params, fac, state, free, scale)
        draw = rng.random(d.shape)
        state[:, free] = draw < 1 / (
            1 + np.exp(np.clip(d / low ** (used / 2048), -700, 700))
        )
        read = state.copy()
        read[:, free] = np.where(
            (dv == 0) & (dc == 0), state[:, free], (dv < 0) | ((dv == 0) & (dc < 0))
        )
