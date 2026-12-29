"""Unit-weight parity with E005-1.82 and RMS-based units on integer weights."""

import math
from numba import njit
import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from experiments.cut_readout_v1.kernel import greedy, cuts, serial_moves
from experiments.contract_feedback_v1.archive import require


def masks(a, name, s, steps):
    r = np.random.default_rng(seed(name, s, "free162"))
    return [
        greedy(a.indptr, a.indices, r.permutation(a.shape[0])) for _ in range(steps)
    ]


def coloring(a, name, s, steps):
    r = np.random.default_rng(seed(name, s, "free162"))
    order = r.permutation(a.shape[0])
    classes = []
    while len(order):
        choice = greedy(a.indptr, a.indices, order)
        classes.append(choice)
        used = np.zeros(a.shape[0], bool)
        used[choice] = True
        order = order[~used[order]]
    return [classes[i % len(classes)] for i in range(steps)]


def temperatures(a, steps):
    w = a.data.astype(float)
    total = np.dot(w, w)
    unit = math.sqrt(total / len(w))
    first = max(unit, math.sqrt(total / a.shape[0]) / 2)
    return first * (0.125 * unit / first) ** (np.arange(steps) / (steps - 1))


@njit(cache=True, boundscheck=True)
def move(ptr, col, w, vals, x, flat, ends, z, temp, mode):
    idx = 0
    best = vals.max()
    rec = x[vals.argmax()].copy()
    top = best
    point = rec.copy()
    step = -1
    tstep = -1
    done = 0
    y = rec.copy()
    for j in range(len(ends)):
        for r in range(16):
            value = vals[r]
            finish = value
            y[:] = x[r]
            for k in range(done, ends[j]):
                v = flat[k]
                h = 0
                for b in range(ptr[v], ptr[v + 1]):
                    h += w[b] * (1 - 2 * x[r, col[b]])
                old = x[r, v]
                u = z[idx]
                idx += 1
                if mode == 0:
                    new = int(
                        u < 1 / (1 + math.exp(max(-700.0, min(700.0, -h / temp[j]))))
                    )
                elif mode == 1:
                    delta = (1 - 2 * old) * h
                    new = 1 - old if u < math.exp(min(0.0, delta / temp[j])) else old
                else:
                    new = old if h == 0 else int(h > 0)
                chosen = new if h == 0 else int(h > 0)
                value += h * (new - old)
                finish += h * (chosen - old)
                x[r, v] = new
                y[v] = chosen
            vals[r] = value
            if finish > best:
                best = finish
                rec[:] = y
                step = j
            if value > top:
                top = value
                point[:] = x[r]
                tstep = j
        done = ends[j]
    assert idx == len(z)
    return (best, rec, step), (top, point, tstep)


def run(a, name, s, blocks, mode):
    rng = np.random.default_rng(seed(name, s, "search"))
    x = rng.integers(0, 2, (16, a.shape[0]))
    v = cuts(a, x)
    flat = np.concatenate(blocks)
    p = np.cumsum(list(map(len, blocks)))
    if mode == "single":
        ix = rng.integers(0, a.shape[0], size=len(flat))
        u = rng.random((len(flat), 16))
        res = serial_moves(
            a.indptr, a.indices, a.data, x, v, ix, u, temperatures(a, len(flat))
        )
        require(
            np.array_equal(cuts(a, x), v) and cuts(a, res[1]) == res[0], "single drift"
        )
        return res, None
    z = rng.random(16 * len(flat))
    kind = {"heat": 0, "metro": 1, "greedy": 2}[mode]
    full, sample = move(
        a.indptr,
        a.indices,
        a.data,
        v,
        x,
        flat,
        p,
        z,
        temperatures(a, len(blocks)),
        kind,
    )
    require(np.array_equal(cuts(a, x), v), "transition drift")
    require(
        full[0] >= sample[0]
        and cuts(a, full[1]) == full[0]
        and cuts(a, sample[1]) == sample[0],
        "record drift",
    )
    return full, sample
