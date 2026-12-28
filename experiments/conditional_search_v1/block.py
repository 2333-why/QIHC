"""Conditional completion under a learned binary program, with all full states charged."""

import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from experiments.decision_audit_v1.policies import schedule
from experiments.contract_feedback_v1.moves import neighbors


def factors(m):
    if m["logic"] or any((x["lower"], x["upper"]) != (0, 1) for x in m["variables"]):
        raise ValueError("binary linear constraints required")
    n = len(m["variables"])
    a = np.asarray([r["a"] for r in m["constraints"]], dtype=int).reshape(-1, n)
    support = (a != 0).astype(int)
    conn = support.T @ support
    obj = m["objective"]
    q = np.zeros((n, n), float)
    for i, j, w in obj["quadratic"]:
        q[i, j] += w
    q = q + q.T
    b = np.array(obj["linear"], float) + np.diag(q) / 2
    np.fill_diagonal(q, 0)
    return support, (conn != 0) | (q != 0), q, b, (1 if obj["sense"] == "min" else -1)


def independent(adj, order):
    picked = []
    blocked = np.zeros(len(adj), bool)
    for i in order:
        if not blocked[i]:
            picked.append(i)
            blocked |= adj[i]
    return np.array(picked)


def complete(m, fac, parents, free):
    """Use two corner evaluations of each face. Row residuals identify the cheaper bit."""
    u, _, q, b, sign = fac
    z = parents.copy()
    z[:, free] = 0
    h = z.copy()
    h[:, free] = 1
    v = violations(m, np.vstack([z, h]))
    v0, v1 = np.split(v[:, 1:], 2)
    dv = (v1 - v0) @ u[:, free]
    dc = sign * (b[free] + z @ q[:, free])
    ones = (dv < 0) | ((dv == 0) & (dc < 0))
    # Preserve the parent's bit on an exact conditional tie.
    y = parents.copy()
    y[:, free] = np.where((dv == 0) & (dc == 0), parents[:, free], ones)
    return y


def conditional(m, fac, start, cid, s, op, single=False):
    """Each batch charges 20 corners, 10 closures, the incumbent, and one raw proposal."""
    x = np.asarray(start, int)
    n = len(x)
    cols = np.arange(n)
    widths = []
    coverage = set()
    for t, j in enumerate(schedule(op), 1):
        mask_rng = np.random.default_rng(seed(cid, s, "blocks", t))
        free = independent(fac[1], mask_rng.permutation(n))
        if single:
            free = free[:1]
        widths.append(len(free))
        k = sum(int(a) << i for i, a in enumerate(x))
        draws, _ = neighbors(
            k,
            n,
            j,
            set(coverage),
            np.random.default_rng(seed(cid, s, "probe141", j, t)),
        )
        p = (np.array(draws[:12])[:, None] >> cols) & 1
        # Select parents once. Only the corner and final states are scored.
        children = complete(m, fac, p[2:], free)
        states = np.vstack([p[:2], children])
        score = violations(m, states).sum(1)
        cost = fac[-1] * objective(m, states)
        i = np.lexsort((np.arange(len(states)), cost, score))[0]
        x = states[i]
        coverage.update((states @ (1 << cols)).tolist())
    return x.tolist(), widths
