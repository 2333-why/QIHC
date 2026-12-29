"""Signed-cut specialization, coupled candidate records, and scalar update controls."""

import math
import numpy as np
from numba import njit
from qihc.experiment_runtime.pbit_control import seed
from experiments.contract_feedback_v1.archive import require


def cuts(a, x):
    z = np.asarray(x, dtype=np.int64)
    return ((a @ z.T).T * (1 - z)).sum(axis=-1)


@njit(cache=True, boundscheck=True)
def greedy(indptr, indices, order):
    blocked = np.zeros(indptr.size - 1, dtype=np.bool_)
    picked = np.empty_like(order)
    n = 0
    for i in order:
        if not blocked[i]:
            picked[n] = i
            n += 1
            for j in range(indptr[i], indptr[i + 1]):
                blocked[indices[j]] = True
    return picked[:n].copy()


def masks(a, cid, s):
    rng = np.random.default_rng(seed(cid, s, "free162"))
    return [greedy(a.indptr, a.indices, rng.permutation(a.shape[0])) for _ in range(37)]


def temps(a, local, steps=37, scalar=False):
    idx = np.arange(steps, dtype=float)
    if local:
        start = max(1.0, math.sqrt(a.nnz / a.shape[0]) / 2)
        return start * (0.125 / start) ** (idx / (steps - 1))
    scale = max(1, int(np.abs(a.sum(axis=1)).sum()) + a.nnz)
    if not scalar:
        power = (16 + 48 * idx) / 2048
    elif steps == 111:
        power = (16 + 16 * idx) / 2048
    else:
        power = (idx + 1) / (steps + 1) * (1792 / 2048)
    return scale * min(0.02, 1 / (4 * scale)) ** power


def keep(best, x, val, j):
    i = int(np.argmax(val))
    if not best or val[i] > best[0]:
        return int(val[i]), x[i].copy(), j
    return best


def draw(a, cid, s, blocks, mode, local=False):
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, a.shape[0]))
    val = cuts(a, x)
    best = sampled = keep(None, x, val, -1)
    trace = []
    for j, (f, t) in enumerate(zip(blocks, temps(a, local), strict=True)):
        old = x[:, f]
        h = (a[f] @ (1 - 2 * x).T).T
        z = rng.random(h.shape)
        if mode == "heat":
            proposal = z < 1 / (1 + np.exp(np.clip(-h / t, -700, 700)))
        elif mode == "metro":
            flip = z < np.exp(np.minimum(0, h * (1 - 2 * old) / t))
            proposal = np.where(flip, 1 - old, old)
        elif mode == "greedy":
            proposal = np.where(h == 0, old, h > 0)
        elif mode == "coin":
            proposal = z < 0.5
        else:
            raise ValueError(mode)
        # Each edge touches at most one updated bit.
        new = val + np.sum((proposal.astype(np.int64) - old) * h, axis=1)
        read = np.where(h == 0, proposal, h > 0).astype(np.int64)
        gain = np.sum((read - old) * h, axis=1)
        x[:, f] = read
        best = keep(best, x, val + gain, j)
        x[:, f] = proposal
        sampled = keep(sampled, x, new, j)
        if mode == "heat":
            d = np.abs(h)
            predicted = np.sum(d / (1 + np.exp(np.minimum(700, d / t))))
            realized = (val + gain - new).sum()
            trace.append([int(realized), float(predicted), best[0] - sampled[0]])
        val = new
        require(best[0] >= sampled[0], "archive dominance")
    require(np.array_equal(val, cuts(a, x)), "incremental drift")
    require(
        cuts(a, best[1]) == best[0] and cuts(a, sampled[1]) == sampled[0], "cut value"
    )
    return best, sampled, trace, x


@njit(cache=True, boundscheck=True)
def serial_moves(ptr, col, weight, x, val, sites, z, temp):
    best = int(val.max())
    inc = x[np.argmax(val)].copy()
    step = -1
    for j, k in enumerate(sites):
        for r in range(x.shape[0]):
            h = 0
            for b in range(ptr[k], ptr[k + 1]):
                h += weight[b] * (1 - 2 * x[r, col[b]])
            p = 1.0 / (1.0 + math.exp(max(-700.0, min(700.0, -h / temp[j]))))
            nxt = int(z[j, r] < p)
            val[r] += h * (nxt - x[r, k])
            x[r, k] = nxt
            if val[r] > best:
                best = val[r]
                inc[:] = x[r]
                step = j
    return best, inc, step


def serial(a, cid, s, steps, local=False):
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, a.shape[0]))
    v = cuts(a, x)
    order = rng.integers(0, a.shape[0], steps)
    z = rng.random((steps, 16))
    temp = temps(a, local, steps, True)
    result = serial_moves(a.indptr, a.indices, a.data, x, v, order, z, temp)
    require(
        np.array_equal(v, cuts(a, x)) and cuts(a, result[1]) == result[0],
        "serial drift",
    )
    return result
