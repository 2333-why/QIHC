"""Change only the block sequence in E005-1.81. The original chain must replay exactly."""

import numpy as np
from scipy.sparse import csr_matrix
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from experiments.conditional_archive_v1.readout import corners, after
from experiments.fair_blocks_v1.schedule import age, trim, summary
from experiments.fair_cut_test_v1.weighted import coloring, masks
from experiments.order_envelope_v1.envelope import eligible, require

NAMES = ("redraw", "wait", "color", "short_redraw", "short_wait")
PAIRS = (("wait", "redraw"), ("wait", "color"), ("short_wait", "short_redraw"))


def schedule(adjacency, cid, s):
    a = np.asarray(adjacency, bool).copy()
    np.fill_diagonal(a, False)
    require(np.array_equal(a, a.T), "undirected graph")
    graph = csr_matrix(a)
    random = masks(graph, cid, s, 37)
    fair = age(graph.indptr, graph.indices, len(a), cid, s)
    fixed = coloring(graph, cid, s, 37)
    smaller = trim(random, fair, cid, s)
    choices = dict(zip(NAMES, [random, fair, fixed, *smaller], strict=True))
    info = {k: summary(graph, b) for k, b in choices.items()}
    require(info["wait"]["low"] == 0, "coverage")
    require(info["short_redraw"]["draws"] == info["short_wait"]["draws"], "matched")
    return choices, info


def chain(choices, cid, s, m, fac, adj):
    cover = adj is not None
    n = len(adj) if cover else len(m["variables"])
    scale = n if cover else objective_scale(m)
    temp = min(0.02, 1 / (4 * scale))
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, n))
    best = None
    for j in range(38):
        if not j:
            y = x
        else:
            free = choices[j - 1]
            if cover:
                dv = -((1 - x) @ adj[:, free])
                dc = np.ones_like(dv)
                fields = 1 / n + 3 * dv
            else:
                fields, dv, dc = corners(m, fac, x, free, scale)
            t = temp ** ((16 + 48 * (j - 1)) / 2048)
            prob = 1 / (1 + np.exp(np.clip(fields / t, -700, 700)))
            x[:, free] = rng.random(prob.shape) < prob
            y = x.copy()
            y[:, free] = np.where(
                (dv == 0) & (dc == 0), x[:, free], (dv < 0) | ((dv == 0) & (dc < 0))
            )
        if cover:
            v = (((1 - y) @ adj) * (1 - y)).sum(axis=1) // 2
            f = y.sum(axis=1)
        else:
            v = violations(m, y).sum(1)
            f = fac[-1] * objective(m, y)
        i = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[i], f[i]) < best:
            best = v[i], f[i]
            inc = y[i].tolist()
    return inc


def solve(cid, s, parent, m=None, adj=None):
    fac = eligible(m) if adj is None else None
    if adj is None and fac is None:
        require(not parent["eligible"], "fallback")
        return dict(
            coverage={},
            **{
                k: dict.fromkeys(NAMES, parent[k]["conditional"])
                for k in ("pre", "final")
            },
        )
    require(parent["eligible"], "eligibility")
    choices, coverage = schedule(fac[1] if adj is None else adj, cid, s)
    pre = {k: chain(bs, cid, s, m, fac, adj) for k, bs in choices.items()}
    require(pre["redraw"] == parent["pre"]["conditional"], "prefix identity")
    if adj is not None:
        return dict(pre=pre, coverage=coverage)
    cache, final = {}, {}
    for k, x in pre.items():
        if tuple(x) not in cache:
            cache[tuple(x)] = after(m, fac, cid, s, x, False)["program"]
        final[k] = cache[tuple(x)]
    require(final["redraw"] == parent["final"]["conditional"], "final identity")
    return dict(pre=pre, final=final, coverage=coverage)
