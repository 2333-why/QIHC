"""Deterministic structural feedback. Inputs are the question and the predicted program only."""

import json
from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment

from qihc.generic.bounded import objective, validate, violations


def symmetric(m):
    """Average f(x) and f(1-x), dropping the intercept. Clear half-integers if needed."""
    obj = m["objective"]
    if m["constraints"] or not obj["quadratic"]:
        return m
    a = [0] * len(m["variables"])
    for i, j, w in obj["quadratic"]:
        if i == j:
            return m
        a[i] -= w
        a[j] -= w
    k = 1 if all(w % 2 == 0 for w in a) else 2
    out = deepcopy(m)
    out["objective"]["linear"] = [k * w // 2 for w in a]
    out["objective"]["quadratic"] = [[i, j, k * w] for i, j, w in obj["quadratic"]]
    return validate(out)


def distance(a, b):
    """Minimum number of incidence flips, allowing permutations and empty padding."""
    n = max(len(a), len(b))
    p, q = (np.pad(z, ((0, n - len(z)), (0, 0))) for z in (a, b))
    costs = p.sum(1)[:, None] + q.sum(1)[None, :] - 2 * (p @ q.T)
    return int(costs[linear_sum_assignment(costs)].sum())


def incidence(m, edges):
    rows = m["constraints"]
    if len(rows) < 2 or len({(r["op"], r["rhs"]) for r in rows}) != 1:
        return m, "none"
    a = np.asarray([r["a"] for r in rows], dtype=int)
    if not np.isin(a, [0, 1]).all() or not a.any() or not edges:
        return m, "none"
    n = a.shape[1]
    pair = np.zeros((len(edges), n), int)
    star = np.eye(n, dtype=int)
    for z, (i, j) in enumerate(edges):
        if not 0 <= i < j < n:
            return m, "none"
        pair[z, [i, j]] = 1
        star[i, j] = star[j, i] = 1
    d, e = distance(a, pair), distance(a, star)
    if d == e or min(d, e) == 0:
        return m, "none"
    b, kind = (pair, "pair") if d < e else (star, "star")
    if 3 * min(d, e) > a.sum() + b.sum():
        return m, "none"
    y = deepcopy(m)
    y["constraints"] = [
        dict(id=f"slot_{i}", a=v, op=rows[0]["op"], rhs=rows[0]["rhs"])
        for i, v in enumerate(b.tolist())
    ]
    return validate(y), kind


def project(question, m):
    if (
        not m
        or m["logic"]
        or any(
            (v["lower"], v["upper"], v["name"]) != (0, 1, f"x{i}")
            for i, v in enumerate(m["variables"])
        )
    ):
        return m, "none"
    if "for side labels." in question:
        y = symmetric(m)
        return y, ("sym" if y != m else "none")
    payload = [line for line in question.splitlines() if line.startswith("{")]
    if len(payload) != 1:
        return m, "none"
    r = json.loads(payload[0])
    if set(r) not in ({"undirected edges"}, {"nonedges"}):
        return m, "none"
    return incidence(m, next(iter(r.values())))


def displaced(m, y, kind):
    """Negative control on the same interventions. Shift the supplied coordinates by one."""
    if kind == "none":
        return m
    z = deepcopy(y)
    if kind == "sym":
        a, b = (np.asarray(v["objective"]["linear"]) for v in (m, y))
        z["objective"]["linear"] = (a + np.roll(b - a, 1)).tolist()
    else:
        for r in z["constraints"]:
            r["a"] = r["a"][-1:] + r["a"][:-1]
    return validate(z)


def witness(x, m, y, kind):
    if kind == "none":
        return False
    x = np.asarray(x, dtype=int)
    if kind == "sym":
        return bool(objective(m, x) != objective(m, 1 - x))
    return bool((violations(m, x).sum() == 0) != (violations(y, x).sum() == 0))
