"""Enlarge the winning independent block and read a balanced region by minimum cut."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from qihc.experiment_runtime.pbit_control import seed
from experiments.contract_feedback_v1.archive import require
from .kernel import greedy, cuts


def region(a, first, cid, s):
    p = np.zeros(a.shape[0], np.int32)
    p[first] = 1
    h = a @ p
    deg = abs(a) @ p
    order = np.random.default_rng(seed(cid, s, "extend")).permutation(len(p))
    ok = (p == 0) & (np.abs(h) == deg)
    second = greedy(a.indptr, a.indices, order[ok[order]])
    # y=x for A and for B with only negative links to A.
    flip = np.r_[np.zeros(len(first), bool), h[second] > 0]
    return first, second, flip


def alternate(a, x, first, second):
    y = x.copy()
    for it in range(a.nnz // 2 + 2):
        changed = False
        for part in (first, second):
            h = a[part] @ (1 - 2 * y)
            bits = np.where(h == 0, y[part], h > 0)
            changed = changed or not np.array_equal(y[part], bits)
            y[part] = bits
        if not changed:
            return y, it
    raise RuntimeError("strict alternation must terminate")


def solve(a, x, first, second, flip):
    free = np.r_[first, second]
    size = len(free)
    old = x[free].astype(np.int64) ^ flip
    row = a[free].astype(np.int64)
    sub = row[:, free].tocoo()
    require(np.all((sub.data > 0) == (flip[sub.row] ^ flip[sub.col])), "gauge")
    # Fixed-neighbor advantage of x_i=1. Clip away the smaller unary constant.
    spin = 1 - 2 * x.astype(np.int64)
    spin[free] = 0
    delta = (row @ spin) * np.where(flip, -1, 1)
    d0 = np.maximum(delta, 0)
    d1 = np.maximum(-delta, 0)
    factor = size + 1
    source, sink = size, size + 1
    v = np.arange(size)
    u = np.r_[np.full(size, source), v, sub.row]
    w = np.r_[v, np.full(size, sink), sub.col]
    caps = np.r_[d0 * factor + old, d1 * factor + 1 - old, np.abs(sub.data) * factor]
    require(
        int(caps.max()) < 2**31 and int((d0 * factor + old).sum()) < 2**31, "flow width"
    )
    net = csr_matrix((caps, (u, w)), shape=(size + 2, size + 2), dtype=np.int64)
    net.eliminate_zeros()
    result = maximum_flow(net, source, sink, method="dinic")
    residual = net - result.flow
    residual.eliminate_zeros()
    reach = breadth_first_order(
        residual, source, directed=True, return_predecessors=False
    )
    info = np.zeros(size + 2, dtype=bool)
    info[reach] = True
    require(
        not info[sink] and int(caps[info[u] & ~info[w]].sum()) == result.flow_value,
        "cut certificate",
    )
    z = x.copy()
    z[free] = info[:size] ^ flip
    improvement = int(cuts(a, z) - cuts(a, x))
    before = int(
        (d0 * (1 - old) + d1 * old).sum()
        + (np.abs(sub.data) * (old[sub.row] != old[sub.col])).sum() // 2
    )
    require(
        (before - improvement) * factor + np.count_nonzero(z != x) == result.flow_value,
        "encoding",
    )
    return z
