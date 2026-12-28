"""Explicit comparators to the conditionally independent heat-bath policy."""

import numpy as np
import warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from qihc.experiment_runtime.pbit_control import seed
from experiments.feedback_blocks_v1.kernel import differences, independent


def metropolis(m, fac, cid, s, block):
    n = len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    mr = np.random.default_rng(seed(cid, s, "free162"))
    scale = objective_scale(m)
    temp = min(0.02, 1 / (4 * scale))
    x = rng.integers(0, 2, (16, n))

    def score(a):
        v = violations(m, a)
        f = fac[-1] * objective(m, a) / scale
        return v.sum(1), f, f + 3 * (v**2).sum(1)

    v, f, e = score(x)
    used = 16
    best = None
    while True:
        j = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[j], f[j]) < best:
            best = (v[j], f[j])
            inc = x[j].tolist()
        if used == 1792:
            return inc
        t = temp ** (used / 2048)
        if block:
            free = independent(fac[1], mr.permutation(n))
            d = differences(m, fac, x, free) * (1 - 2 * x[:, free])
            accept = rng.random(d.shape) < np.exp(np.minimum(0, -d / t))
            x[:, free] = np.where(accept, 1 - x[:, free], x[:, free])
            v, f, e = score(x)
            used += 48
        else:
            k = int(rng.integers(n))
            y = x.copy()
            y[:, k] = 1 - y[:, k]
            nv, nf, ne = score(y)
            accept = rng.random(16) < np.exp(np.minimum(0, (e - ne) / t))
            x[accept] = y[accept]
            v[accept], f[accept], e[accept] = nv[accept], nf[accept], ne[accept]
            used += 16


def highs(m):
    if not m:
        return None, "no_parse"
    if m["logic"] or any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"]):
        return None, "unsupported"
    n = len(m["variables"])
    o = m["objective"]
    q = o["quadratic"]
    k = n + len(q)
    costs = np.array([*o["linear"], *[w for _, _, w in q]], float)
    sign = 1 if o["sense"] == "min" else -1
    A = []
    low = []
    high = []
    for r in m["constraints"]:
        A.append([*r["a"], *[0] * len(q)])
        low.append(-np.inf if r["op"] == "le" else r["rhs"])
        high.append(np.inf if r["op"] == "ge" else r["rhs"])
    for g, (i, j, _) in enumerate(q, n):
        for inds, bnd in [([i], 0), ([j], 0), ([i, j], 1)]:
            row = np.zeros(k)
            if len(inds) == 1:
                row[g] = 1
                row[inds[0]] -= 1
            else:
                row[g] = -1
                for v in inds:
                    row[v] += 1
            A.append(row)
            low.append(-np.inf)
            high.append(bnd)
    cons = LinearConstraint(np.asarray(A), low, high) if len(A) else None
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options.*", category=RuntimeWarning
        )
        result = milp(
            costs * sign,
            integrality=np.ones(k),
            bounds=Bounds(0, 1),
            constraints=cons,
            options=dict(threads=1, time_limit=5.0, mip_rel_gap=0.0),
        )
    state = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded"}.get(
        result.status, "other"
    )
    if result.x is None:
        return None, state
    x = np.rint(result.x[:n]).astype(int).tolist()
    if violations(m, x).sum() or abs(objective(m, x) - sign * result.fun) > 1e-5:
        raise ValueError("solution verification failed")
    return x, state
